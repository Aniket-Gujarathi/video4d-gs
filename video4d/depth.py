"""Monocular depth priors for the 3DGS depth loss (train.py, `-d depths`).

    python -m video4d.depth --scene data/scenes/clip

1. estimate(): Depth-Anything-V2 predicts relative inverse depth for every
   undistorted frame -> scene/depths/<frame>.png (uint16, normalised per frame).
2. align(): the prediction is only defined up to scale and offset, so each
   frame gets a robust scale/offset that matches it to the inverse depth of
   the COLMAP points seen in that frame -> scene/sparse/0/depth_params.json.
   COLMAP keeps only points that are consistent across views, i.e. mostly the
   static part of the scene, so moving objects do not bias the fit.

The loader (utils/camera_utils.py, scene/cameras.py) applies the scale/offset
and drops frames whose scale is far from the median.
"""
import json
import os
from argparse import ArgumentParser

import cv2
import numpy as np
import pycolmap
import torch

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
U16 = 2 ** 16 - 1


@torch.no_grad()
def estimate(scene, model_id=DEFAULT_MODEL, out="depths", batch=8, device="cuda"):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    img_dir, out_dir = os.path.join(scene, "images"), os.path.join(scene, out)
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(img_dir))
    proc = AutoImageProcessor.from_pretrained(model_id)
    net = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

    for i in range(0, len(names), batch):
        chunk = names[i:i + batch]
        imgs = [Image.open(os.path.join(img_dir, n)).convert("RGB") for n in chunk]
        x = proc(images=imgs, return_tensors="pt").to(device)
        pred = net(**x).predicted_depth  # (B, h, w) relative inverse depth
        for n, img, d in zip(chunk, imgs, pred):
            d = torch.nn.functional.interpolate(d[None, None], size=img.size[::-1],
                                                mode="bicubic", align_corners=False)[0, 0]
            d = d.clamp(min=0)
            d = (d / d.max().clamp(min=1e-8) * U16).round().cpu().numpy().astype(np.uint16)
            cv2.imwrite(os.path.join(out_dir, os.path.splitext(n)[0] + ".png"), d)
    del net
    torch.cuda.empty_cache()
    return out_dir


def align(scene, depths="depths", min_points=20):
    """Per-frame scale/offset s.t. scale * mono + offset ~= 1 / z_colmap."""
    rec = pycolmap.Reconstruction(os.path.join(scene, "sparse", "0"))
    params, fits = {}, []
    for im in rec.images.values():
        stem = os.path.splitext(im.name)[0]
        mono = cv2.imread(os.path.join(scene, depths, stem + ".png"), cv2.IMREAD_UNCHANGED)
        if mono is None:
            continue
        mono = mono.astype(np.float32) / 2 ** 16  # same decoding as camera_utils.loadCam
        obs = [(p.xy, rec.points3D[p.point3D_id].xyz) for p in im.points2D if p.has_point3D()]
        scale = offset = 0.0
        if len(obs) >= min_points:
            xy = np.array([o[0] for o in obs], np.float32) - 0.5  # COLMAP pixel centres are at +0.5
            xyz = np.array([o[1] for o in obs])
            z = (im.cam_from_world() * xyz)[:, 2]
            h, w = mono.shape
            ok = (z > 1e-6) & (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] <= w - 1) & (xy[:, 1] <= h - 1)
            if ok.sum() >= min_points:
                inv_sfm = 1.0 / z[ok]
                inv_mono = cv2.remap(mono, xy[ok, 0:1], xy[ok, 1:2], cv2.INTER_LINEAR)[:, 0]
                # median / mean-absolute-deviation matching (as in utils/make_depth_scale.py):
                # robust to outliers, unlike a least-squares fit
                t_s, t_m = np.median(inv_sfm), np.median(inv_mono)
                d_s, d_m = np.abs(inv_sfm - t_s).mean(), np.abs(inv_mono - t_m).mean()
                if d_m > 1e-8 and d_s > 1e-8:
                    scale = float(d_s / d_m)
                    offset = float(t_s - t_m * scale)
                    rel = np.abs(scale * inv_mono + offset - inv_sfm) / inv_sfm
                    fits.append((np.median(rel), np.corrcoef(inv_mono, inv_sfm)[0, 1]))
        params[stem] = {"scale": scale, "offset": offset}

    with open(os.path.join(scene, "sparse", "0", "depth_params.json"), "w") as f:
        json.dump(params, f, indent=1)
    fits = np.array(fits) if fits else np.zeros((0, 2))
    return {"frames": len(params), "fitted": len(fits),
            "median_rel_err": float(np.median(fits[:, 0])) if len(fits) else float("nan"),
            "median_corr": float(np.median(fits[:, 1])) if len(fits) else float("nan")}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--skip_estimate", action="store_true", help="only redo the alignment")
    a = p.parse_args()
    if not a.skip_estimate:
        print("depth maps ->", estimate(a.scene, a.model))
    stats = align(a.scene)
    print("alignment:", ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                  for k, v in stats.items()))
