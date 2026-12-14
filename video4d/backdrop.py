"""Generated backdrop: fills what the video never observed, consistently.

Rendering a trained model from far outside the captured path leaves empty
(transparent) pixels. Per-frame inpainting of those would flicker, so the fill
is generated ONCE, in world space, and every view samples the same content:

  * ground: the dominant scene plane (e.g. a table top) carries one texture,
    made by outpainting a top-down render of the observed surface. It is real
    3D geometry, so it moves with correct parallax.
  * panorama: an equirectangular image on a large sphere around the capture,
    made by outpainting a 360-degree render from the mean camera position,
    with the ground texture already composited in. Used for every ray that
    misses the ground.

At render time each pixel is  C = C_gaussians + (1 - alpha) * C_backdrop,
where alpha (accumulated opacity) comes from a second pass with white colours.
Everything here is static and plausible, not measured.
"""
import copy
import json
import math
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix

GROUND_NEG = ("object, objects, bowl, plate, disc, food, hands, people, cutlery, text, watermark, "
              "shadow, perspective, horizon, wall, blurry")
PANO_NEG = "people, person, hands, text, watermark, frame, border, distorted, blurry"


# ---------------------------------------------------------------- geometry

def camera(c2w, width, height, fovx, fovy, time=0.5, znear=0.01, zfar=100.0):
    """MiniCam from an OpenCV-convention camera-to-world matrix."""
    wv = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32).t().cuda()
    proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fovx, fovY=fovy).t().cuda()
    return MiniCam(width, height, fovy, fovx, znear, zfar, wv, wv @ proj, time)


def camera_rays(cam):
    """Per-pixel world-space ray origins (3,) and unit directions (H, W, 3)."""
    c2w = torch.inverse(cam.world_view_transform.t())
    W, H = cam.image_width, cam.image_height
    fx, fy = W / (2 * math.tan(cam.FoVx / 2)), H / (2 * math.tan(cam.FoVy / 2))
    j, i = torch.meshgrid(torch.arange(W, device="cuda") + 0.5,
                          torch.arange(H, device="cuda") + 0.5, indexing="xy")
    d = torch.stack([(j - W / 2) / fx, (i - H / 2) / fy, torch.ones_like(j)], -1)
    d = d @ c2w[:3, :3].t()
    return c2w[:3, 3], F.normalize(d, dim=-1)


def fit_plane(points, toward, iters=2000, thresh=None, seed=0):
    """RANSAC plane n.x = delta, refined by SVD on inliers; n faces `toward`."""
    rng = np.random.default_rng(seed)
    ext = np.percentile(np.linalg.norm(points - np.median(points, 0), axis=1), 90)
    thresh = thresh or 0.02 * ext
    best = None
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(points @ n - a @ n) < thresh
        if best is None or inl.sum() > best.sum():
            best = inl
    P = points[best]
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    if n @ (toward - c) < 0:
        n = -n
    return n, float(n @ c), best, thresh


def plane_frame(n, right_hint):
    """Orthonormal in-plane axes; eu follows the projected camera right vector."""
    eu = right_hint - (right_hint @ n) * n
    eu /= np.linalg.norm(eu)
    ev = np.cross(n, eu)
    return eu, ev


# ---------------------------------------------------------------- rendering helpers

def gaussian_subset(g, mask):
    """Shallow copy of a GaussianModel restricted to `mask`, deformation off."""
    s = copy.copy(g)
    for k in ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"):
        setattr(s, k, getattr(g, k)[mask])
    s.deform_active = False
    return s


@torch.no_grad()
def render_rgba(render, cam, g, pipe):
    """Premultiplied colour (3,H,W) and accumulated opacity (1,H,W)."""
    z = torch.zeros(3, device="cuda")
    rgb = render(cam, g, pipe, z)["render"]
    ones = torch.ones((g.get_xyz.shape[0], 3), device="cuda")
    alpha = render(cam, g, pipe, z, override_color=ones)["render"][:1]
    return rgb, alpha.clamp(0, 1)


# ---------------------------------------------------------------- the backdrop

class Backdrop:
    def __init__(self, folder):
        with open(os.path.join(folder, "backdrop.json")) as f:
            self.meta = m = json.load(f)
        t = lambda k: torch.tensor(m[k], dtype=torch.float32, device="cuda")
        self.n, self.delta, self.p0, self.eu, self.ev = t("n"), m["delta"], t("p0"), t("eu"), t("ev")
        self.L, self.fade = m["L"], m["fade"]
        self.c, self.R = t("pano_center"), m["pano_radius"]
        self.hu = t("pano_eu")
        self.hv = torch.cross(self.n, self.hu, dim=0)
        load = lambda p: torch.from_numpy(cv2.cvtColor(cv2.imread(os.path.join(folder, p)), cv2.COLOR_BGR2RGB)) \
            .permute(2, 0, 1)[None].float().cuda() / 255
        self.ground, self.pano = load("ground.png"), load("pano.png")
        # mip pyramid of the ground texture: at grazing angles one pixel covers many texels,
        # and point-sampling the texture there aliases into streaks
        self.mips = [self.ground]
        while self.mips[-1].shape[-1] > 8:
            self.mips.append(F.avg_pool2d(self.mips[-1], 2))
        self.texel = 2 * self.L / self.ground.shape[-1]

    def _sample_ground(self, grid, footprint):
        """Trilinear (mip-mapped) lookup; footprint = world size of one screen pixel on the plane."""
        lvl = torch.log2((footprint / self.texel).clamp(min=1)).clamp(max=len(self.mips) - 1)
        lo = lvl.floor().long()
        frac = (lvl - lo)[..., None]
        out = torch.zeros(*grid.shape[1:3], 3, device="cuda")
        for k, tex in enumerate(self.mips):
            m = (lo == k) | (lo + 1 == k)
            if not m.any():
                continue
            s = F.grid_sample(tex, grid, mode="bilinear", padding_mode="reflection",
                              align_corners=False)[0].permute(1, 2, 0)
            wk = torch.where((lo == k)[..., None], 1 - frac, torch.zeros_like(frac)) \
                + torch.where((lo + 1 == k)[..., None], frac, torch.zeros_like(frac))
            out = out + wk * s
        return out

    def shade_rays(self, o, d, focal=1000.0):
        """Backdrop colour (H,W,3) for rays o + s*d."""
        # panorama: intersect a sphere of radius R around c (o is inside it)
        oc = o - self.c
        b = d @ oc
        s = -b + torch.sqrt((b * b - (oc @ oc - self.R ** 2)).clamp(min=0))
        q = F.normalize(o + s[..., None] * d - self.c, dim=-1)
        el = torch.asin((q @ self.n).clamp(-1, 1))
        az = torch.atan2(q @ self.hv, q @ self.hu)
        grid = torch.stack([az / math.pi, -el / (math.pi / 2)], -1)[None]
        col = F.grid_sample(self.pano, grid, mode="bilinear", padding_mode="border",
                            align_corners=False)[0].permute(1, 2, 0)
        # ground plane: n.x = delta, seen from above
        dn = d @ self.n
        sg = (self.delta - o @ self.n) / torch.where(dn.abs() < 1e-8, torch.full_like(dn, -1e-8), dn)
        hit = o + sg[..., None] * d - self.p0
        u, v = hit @ self.eu / self.L, hit @ self.ev / self.L
        # finite ground (an infinite one fills everything below the horizon, e.g. the space
        # behind the operator), faded into the panorama over its outer `fade` fraction
        r = torch.maximum(u.abs(), v.abs())
        w = ((sg > 0) & (o @ self.n > self.delta)).float() * ((1 - r) / self.fade).clamp(0, 1)
        # isotropic footprint: distance / focal, stretched by 1/cos(incidence) at grazing angles
        footprint = sg.abs() / focal / dn.abs().clamp(min=0.05)
        g = self._sample_ground(torch.stack([u, -v], -1)[None], footprint)
        return w[..., None] * g + (1 - w[..., None]) * col

    def shade(self, cam):
        o, d = camera_rays(cam)
        focal = cam.image_width / (2 * math.tan(cam.FoVx / 2))
        return self.shade_rays(o, d, focal).permute(2, 0, 1)

    @torch.no_grad()
    def composite(self, render, cam, g, pipe):
        rgb, alpha = render_rgba(render, cam, g, pipe)
        return rgb + (1 - alpha) * self.shade(cam)


# ---------------------------------------------------------------- generation

def _inpaint(pipe, img, known, prompt, negative, seed, steps=30):
    """SDXL inpainting of ~known pixels; known pixels are kept (feathered)."""
    h, w = img.shape[:2]
    hole = (~known).astype(np.uint8) * 255
    hole = cv2.dilate(hole, np.ones((9, 9), np.uint8))
    from PIL import Image
    if known.any():
        init, strength = cv2.inpaint(img, hole, 5, cv2.INPAINT_TELEA), 0.99  # colour-continuous start
    else:  # pure text-to-image: a black start gives flat, featureless output
        init = (np.random.default_rng(seed).random(img.shape) * 255).astype(np.uint8)
        strength = 1.0
    out = pipe(prompt=prompt, negative_prompt=negative, image=Image.fromarray(init),
               mask_image=Image.fromarray(hole), height=h, width=w, strength=strength,
               num_inference_steps=steps, guidance_scale=7.0,
               generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    gen = np.asarray(out.resize((w, h), Image.LANCZOS))
    feather = cv2.GaussianBlur(hole.astype(np.float32) / 255, (0, 0), 4)[..., None]
    return (feather * gen + (1 - feather) * img).round().astype(np.uint8)


def _match_colour(gen, ref_pixels):
    """Reinhard colour transfer in Lab: generated texture takes the mean/std of the observed surface."""
    lab = cv2.cvtColor(gen, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = cv2.cvtColor(ref_pixels[None], cv2.COLOR_RGB2LAB).astype(np.float32)[0]
    mu, sd = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-3
    rmu, rsd = ref.mean(0), ref.std(0)
    lab = (lab - mu) * (0.5 + 0.5 * rsd / sd) + rmu  # full mean match, half-way std match
    return cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


@torch.no_grad()
def generate(g, render, pipe_cfg, cams, sfm_points, out_dir, ground_prompt, pano_prompt,
             target_paths, ground_res=1024, pano_size=(1536, 768), pano_blur=1.5, seed=0,
             max_ground=3.0, match_colour=True,
             log=print):
    """Build ground.png, pano.png and backdrop.json in out_dir.

    target_paths: world->camera poses the backdrop must cover (sets the ground size).
    """
    os.makedirs(out_dir, exist_ok=True)
    c2ws = np.stack([np.linalg.inv(np.array(c.world_view_transform.t().cpu(), dtype=np.float64))
                     for c in cams])
    cam_c = c2ws[:, :3, 3].mean(0)
    ref = cams[len(cams) // 2]

    # 1. dominant plane, oriented toward the cameras
    n, delta, inl, thr = fit_plane(sfm_points, cam_c)
    eu, ev = plane_frame(n, c2ws[:, :3, 0].mean(0))
    P = sfm_points[inl]
    p0 = P.mean(0) - ((P.mean(0) @ n) - delta) * n
    r_obs = float(np.percentile(np.maximum(np.abs((P - p0) @ eu), np.abs((P - p0) @ ev)), 95))
    log(f"[backdrop] plane: {inl.mean() * 100:.0f}% of SfM points, observed half-size {r_obs:.3f}")

    # 2. how far must the ground reach? empty pixels of the target views that hit the plane
    hits = []
    for w2c in target_paths:
        cam = camera(np.linalg.inv(w2c), ref.image_width // 4, ref.image_height // 4, ref.FoVx, ref.FoVy)
        _, a = render_rgba(render, cam, g, pipe_cfg)
        o, d = camera_rays(cam)
        o, d, empty = o.cpu().numpy(), d.cpu().numpy(), (a[0] < 0.5).cpu().numpy()
        dn = d @ n
        s = (delta - o @ n) / np.where(np.abs(dn) < 1e-8, -1e-8, dn)
        h = o + s[..., None] * d - p0
        r = np.maximum(np.abs(h @ eu), np.abs(h @ ev))
        hits.append(r[empty & (s > 0)])
    hits = np.concatenate(hits) if hits else np.zeros(0)
    # beyond max_ground x the observed size the ground fades into the panorama: a far-away
    # surface needs no parallax, and a larger texture would be almost entirely invented
    L = float(np.clip(np.percentile(hits, 90) if len(hits) > 100 else max_ground * r_obs,
                      1.5 * r_obs, max_ground * r_obs))
    log(f"[backdrop] ground half-size L = {L:.3f} ({L / r_obs:.1f}x observed)")

    # panorama sphere: encloses every camera and a good stretch of ground beyond the texture
    R = float(max(3 * L, 1.5 * np.linalg.norm(c2ws[:, :3, 3] - cam_c, axis=1).max()))
    meta = dict(n=n.tolist(), delta=delta, p0=p0.tolist(), eu=eu.tolist(), ev=ev.tolist(),
                L=L, fade=0.3, ground_prompt=ground_prompt, pano_prompt=pano_prompt, seed=seed,
                pano_center=cam_c.tolist(), pano_radius=R, pano_eu=eu.tolist())

    # 3. top-down render of the surface (Gaussians near the plane only), near-orthographic
    near = torch.from_numpy(np.abs(g.get_xyz.cpu().numpy() @ n - delta) < 3 * thr).cuda()
    D = 20 * L
    top = np.eye(4)
    top[:3, :3] = np.stack([eu, np.cross(-n, eu), -n], 1)
    top[:3, 3] = p0 + D * n
    fov = 2 * math.atan(L / D)
    tcam = camera(top, ground_res, ground_res, fov, fov, znear=D * 0.5, zfar=D * 2)
    rgb, a = render_rgba(render, tcam, gaussian_subset(g, near), pipe_cfg)
    a = a[0].cpu().numpy()
    # un-premultiply the colour
    tex = (rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() / np.clip(a, 1e-3, 1)[..., None]).clip(0, 1)
    tex = (tex * 255).astype(np.uint8)
    known = a > 0.5
    # top-down camera axes: image x = eu, image y = -ev (right-handed, looking along -n),
    # so texture column ~ u and texture row ~ -v
    log(f"[backdrop] ground: {known.mean() * 100:.0f}% observed, outpainting the rest")

    # panorama known content: Gaussians seen from the mean camera position
    pw, ph = pano_size
    j, i = np.meshgrid(np.arange(pw) + 0.5, np.arange(ph) + 0.5)
    az, el = (j / pw * 2 - 1) * math.pi, (0.5 - i / ph) * math.pi
    hv = np.cross(n, eu)
    dirs = (np.cos(el)[..., None] * (np.cos(az)[..., None] * eu + np.sin(az)[..., None] * hv)
            + np.sin(el)[..., None] * n)
    pano = np.zeros((ph, pw, 3), np.float32)
    pa = np.zeros((ph, pw), np.float32)
    face = 1024
    for fwd in (eu, -eu, hv, -hv, n, -n):
        up = n if abs(fwd @ n) < 0.9 else eu
        x = np.cross(fwd, up); x /= np.linalg.norm(x)
        y = np.cross(fwd, x)
        c2w = np.eye(4); c2w[:3, :3] = np.stack([x, y, fwd], 1); c2w[:3, 3] = cam_c
        fv = math.radians(100)
        cam = camera(c2w, face, face, fv, fv)
        rgb, al = render_rgba(render, cam, g, pipe_cfg)
        rgb = rgb.permute(1, 2, 0).cpu().numpy(); al = al[0].cpu().numpy()
        dc = dirs @ c2w[:3, :3]  # world -> camera coords (rotation only)
        f = face / (2 * math.tan(fv / 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            mx, my = f * dc[..., 0] / dc[..., 2] + face / 2 - 0.5, f * dc[..., 1] / dc[..., 2] + face / 2 - 0.5
        ok = (dc[..., 2] > 0) & (mx >= 0) & (mx < face - 1) & (my >= 0) & (my < face - 1)
        mx, my = np.where(ok, mx, -10).astype(np.float32), np.where(ok, my, -10).astype(np.float32)
        s_rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderValue=0)
        s_a = cv2.remap(al, mx, my, cv2.INTER_LINEAR, borderValue=0)
        take = s_a > pa
        pano[take], pa[take] = s_rgb[take], s_a[take]
    pano = (pano / np.clip(pa, 1e-3, 1)[..., None]).clip(0, 1)

    del near, rgb
    torch.cuda.empty_cache()

    # 4. generate (Gaussians are no longer needed on the GPU after this point)
    from diffusers import StableDiffusionXLInpaintPipeline
    sd = StableDiffusionXLInpaintPipeline.from_pretrained(
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1", torch_dtype=torch.float16, variant="fp16").to("cuda")
    sd.set_progress_bar_config(disable=True)

    # The ground texture is generated from the prompt alone: with the observed surface as
    # context, SDXL continues whatever lies on it (peel -> vegetables, towel -> white void).
    # It is colour-matched to the observed surface and blended into it at the boundary;
    # inside the boundary the Gaussians cover the texture anyway.
    blank = np.zeros_like(tex)
    gen = _inpaint(sd, blank, np.zeros(known.shape, bool), ground_prompt, GROUND_NEG, seed)
    b = 16  # the VAE leaves coloured fringes on the outer border: replace it by reflection
    gen = cv2.copyMakeBorder(gen[b:-b, b:-b], b, b, b, b, cv2.BORDER_REFLECT)
    if match_colour and known.sum() > 100:
        gen = _match_colour(gen, tex[known])
    w = cv2.GaussianBlur(known.astype(np.float32), (0, 0), 12)[..., None]
    ground = (w * tex + (1 - w) * gen).round().astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "ground.png"), ground[..., ::-1])
    cv2.imwrite(os.path.join(out_dir, "ground_observed.png"),
                np.where(known[..., None], tex, 0)[..., ::-1])

    # panorama: the 360-degree render above is kept only as a preview (pano_observed.png)
    # Text-only. Neither the rendered Gaussians nor the ground are given to SDXL: it continues
    # foreground content (it painted a whole person from the operator's arms), and a ground
    # projected from the sphere centre smears into radial streaks when seen from elsewhere.
    # Rays that hit the ground or the Gaussians never reach these pixels anyway.
    pano8 = np.zeros((ph, pw, 3), np.uint8)
    pknown = np.zeros((ph, pw), bool)
    log(f"[backdrop] panorama: {pknown.mean() * 100:.0f}% known, outpainting the rest")
    out = _inpaint(sd, pano8, pknown, pano_prompt, PANO_NEG, seed + 1)
    # close the left/right wrap seam: roll by half, regenerate a band around the seam
    band = np.ones((ph, pw), bool)
    band[:, pw // 2 - 48: pw // 2 + 48] = False
    out = np.roll(_inpaint(sd, np.roll(out, pw // 2, 1), band, pano_prompt, PANO_NEG, seed + 2), -pw // 2, 1)
    if pano_blur > 0:  # out-of-focus background look; hides generation artefacts
        out = cv2.GaussianBlur(out, (0, 0), pano_blur)
    cv2.imwrite(os.path.join(out_dir, "pano.png"), out[..., ::-1])
    cv2.imwrite(os.path.join(out_dir, "pano_observed.png"), (pano * 255).astype(np.uint8)[..., ::-1])

    with open(os.path.join(out_dir, "backdrop.json"), "w") as f:
        json.dump(meta, f, indent=1)
    del sd
    torch.cuda.empty_cache()
    log(f"[backdrop] wrote {out_dir}")
    return meta
