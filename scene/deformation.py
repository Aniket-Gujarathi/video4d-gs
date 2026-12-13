"""Time-conditioned deformation of canonical Gaussians.

Design follows 4D Gaussian Splatting (Wu et al., CVPR 2024): a HexPlane
(K-Planes) factorisation of a 4D (x, y, z, t) feature volume feeds a small MLP
whose heads predict per-Gaussian offsets of position, rotation (quaternion)
and log-scale. Colour (SH) and opacity stay canonical, which keeps appearance
consistent across time and lets the static warm-up stage be reused directly.
"""
import torch
import torch.nn.functional as F
from torch import nn

from utils.general_utils import get_expon_lr_func

# Plane axes as (width-axis, height-axis); axis 3 is time.
PLANES = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))
SPACE_PLANES = (0, 1, 2)
TIME_PLANES = (3, 4, 5)


class HexPlane(nn.Module):
    def __init__(self, dim, res_xyz, res_t, multires):
        super().__init__()
        self.scales = nn.ModuleList()
        for m in multires:
            res = [res_xyz * m] * 3 + [res_t]
            planes = nn.ParameterList()
            for a, b in PLANES:
                p = torch.empty(1, dim, res[b], res[a])
                if b == 3:
                    nn.init.ones_(p)  # time planes start as identity: static scene
                else:
                    nn.init.uniform_(p, 0.1, 0.5)
                planes.append(nn.Parameter(p))
            self.scales.append(planes)

    def forward(self, xyzt):
        """xyzt: [N, 4] in [-1, 1] -> features [N, dim * len(multires)]."""
        feats = []
        for planes in self.scales:
            f = 1.0
            for p, (a, b) in zip(planes, PLANES):
                grid = xyzt[:, (a, b)].view(1, -1, 1, 2)
                s = F.grid_sample(p, grid, mode="bilinear", padding_mode="border",
                                  align_corners=True)
                f = f * s.view(p.shape[1], -1).t()
            feats.append(f)
        return torch.cat(feats, dim=-1)

    def regularizers(self):
        """(spatial TV, temporal 2nd-order smoothness, L1 of time planes from 1)."""
        tv = smooth = l1 = 0.0
        for planes in self.scales:
            for i in SPACE_PLANES:
                p = planes[i]
                tv = tv + (p[..., 1:, :] - p[..., :-1, :]).square().mean() \
                        + (p[..., :, 1:] - p[..., :, :-1]).square().mean()
            for i in TIME_PLANES:
                p = planes[i]
                d1 = p[..., 1:, :] - p[..., :-1, :]           # along time (height)
                smooth = smooth + (d1[..., 1:, :] - d1[..., :-1, :]).square().mean()
                l1 = l1 + (1.0 - p).abs().mean()
        return tv, smooth, l1


class DeformationField(nn.Module):
    def __init__(self, aabb, n_frames, dim=16, res_xyz=64, multires=(1, 2, 4), width=128):
        super().__init__()
        res_t = int(min(max(n_frames // 2, 8), 150))
        self.config = dict(n_frames=n_frames, dim=dim, res_xyz=res_xyz,
                           multires=tuple(multires), width=width)
        self.register_buffer("aabb", aabb.float().clone())  # [2, 3]
        self.grid = HexPlane(dim, res_xyz, res_t, multires)
        self.trunk = nn.Sequential(nn.Linear(dim * len(multires), width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU())
        self.d_xyz = nn.Linear(width, 3)
        self.d_rot = nn.Linear(width, 4)
        self.d_scale = nn.Linear(width, 3)
        for head in (self.d_xyz, self.d_rot, self.d_scale):
            nn.init.zeros_(head.weight)  # identity deformation at start of fine stage
            nn.init.zeros_(head.bias)

    def forward(self, xyz, t):
        lo, hi = self.aabb[0], self.aabb[1]
        x = (xyz - lo) / (hi - lo) * 2.0 - 1.0
        tt = torch.full_like(x[:, :1], 2.0 * float(t) - 1.0)
        h = self.trunk(self.grid(torch.cat([x, tt], dim=-1)))
        return self.d_xyz(h), self.d_rot(h), self.d_scale(h)

    # --- optimisation -----------------------------------------------------
    def training_setup(self, opt, spatial_lr_scale, start_iter):
        s = spatial_lr_scale
        self.optimizer = torch.optim.Adam([
            {"params": list(self.grid.parameters()), "lr": opt.grid_lr_init * s, "name": "grid"},
            {"params": [p for n, p in self.named_parameters() if not n.startswith("grid.")],
             "lr": opt.deform_lr_init * s, "name": "mlp"},
        ], lr=0.0, eps=1e-15)
        steps = max(opt.iterations - start_iter, 1)
        self.schedulers = {
            "grid": get_expon_lr_func(opt.grid_lr_init * s, opt.grid_lr_final * s, max_steps=steps),
            "mlp": get_expon_lr_func(opt.deform_lr_init * s, opt.deform_lr_final * s, max_steps=steps),
        }
        self.start_iter = start_iter

    def update_learning_rate(self, iteration):
        for g in self.optimizer.param_groups:
            g["lr"] = self.schedulers[g["name"]](iteration - self.start_iter)

    # --- persistence ------------------------------------------------------
    def save(self, path):
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cuda")
        field = cls(ckpt["state_dict"]["aabb"], **ckpt["config"]).cuda()
        field.load_state_dict(ckpt["state_dict"])
        return field


def scene_aabb(points, lo_pct=1.0, hi_pct=99.0, margin=0.1):
    """Robust bounds of the SfM cloud: percentiles reject stray points, the
    margin leaves room for motion. Points outside clamp to the border."""
    p = torch.as_tensor(points, dtype=torch.float32)
    lo = torch.quantile(p, lo_pct / 100, dim=0)
    hi = torch.quantile(p, hi_pct / 100, dim=0)
    pad = (hi - lo) * margin
    return torch.stack([lo - pad, hi + pad])
