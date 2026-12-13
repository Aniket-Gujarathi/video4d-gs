"""Camera paths for rendering a video scene.

Conventions match the COLMAP loader: a pose is a 4x4 world->camera (W2C)
matrix, camera looks down +z, image y points down.
"""
import numpy as np
import torch

from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix, getWorld2View2


def w2c_of(cam):
    return getWorld2View2(cam.R, cam.T).astype(np.float64)


def minicam(w2c, ref, time, znear=0.01, zfar=100.0):
    """Render camera with `ref`'s intrinsics at pose `w2c` and time `time`."""
    wv = torch.tensor(w2c, dtype=torch.float32).t().cuda()
    proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=ref.FoVx, fovY=ref.FoVy).t().cuda()
    full = (wv.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
    return MiniCam(ref.image_width, ref.image_height, ref.FoVy, ref.FoVx, znear, zfar, wv, full, time)


def _orthonormalize(R):
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R


def smooth_poses(w2cs, window=9):
    """Moving-average smoothing of a trajectory (removes hand shake).
    Rotations are averaged as matrices and projected back onto SO(3)."""
    c2ws = np.stack([np.linalg.inv(m) for m in w2cs])
    out, h = [], window // 2
    for i in range(len(c2ws)):
        win = c2ws[max(0, i - h): i + h + 1]
        c2w = np.eye(4)
        c2w[:3, :3] = _orthonormalize(win[:, :3, :3].mean(0))
        c2w[:3, 3] = win[:, :3, 3].mean(0)
        out.append(np.linalg.inv(c2w))
    return out


def look_at(eye, target, up):
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)  # right-handed with y down: x = y cross z = z cross up
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, y, z], 1)
    c2w[:3, 3] = eye
    return np.linalg.inv(c2w)


def mean_pose(w2cs):
    c2ws = np.stack([np.linalg.inv(m) for m in w2cs])
    c2w = np.eye(4)
    c2w[:3, :3] = _orthonormalize(c2ws[:, :3, :3].mean(0))
    c2w[:3, 3] = c2ws[:, :3, 3].mean(0)
    return c2w


def focus_distance(c2w, points):
    """Median depth of scene points in front of the mean camera."""
    w2c = np.linalg.inv(c2w)
    z = (points @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
    z = z[z > 0]
    return float(np.median(z)) if len(z) else 1.0


def spiral(w2cs, points, n, rots=2, scale=1.0):
    """LLFF-style spiral around the mean capture pose, looking at the median
    scene depth. Radii come from the spread of the captured camera centres,
    so the path stays inside the region the video actually observed."""
    c2w = mean_pose(w2cs)
    centers = np.stack([np.linalg.inv(m)[:3, 3] for m in w2cs]) - c2w[:3, 3]
    right, down, fwd = c2w[:3, 0], c2w[:3, 1], c2w[:3, 2]
    rx = np.percentile(np.abs(centers @ right), 90) * scale
    ry = np.percentile(np.abs(centers @ down), 90) * scale
    rz = np.percentile(np.abs(centers @ fwd), 90) * scale * 0.5
    focus = c2w[:3, 3] + fwd * focus_distance(c2w, points)
    out = []
    for th in np.linspace(0, 2 * np.pi * rots, n, endpoint=False):
        eye = c2w[:3, 3] + rx * np.cos(th) * right + ry * np.sin(th) * down \
            + rz * np.sin(0.5 * th) * fwd
        out.append(look_at(eye, focus, -down))
    return out
