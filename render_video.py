"""Render a trained video scene as mp4s and optional per-time PLYs.

Modes (comma separated with --modes):
  replay   captured trajectory (smoothed), time follows the video   - sanity check
  fixed    camera frozen at the mean pose, time 0 -> 1             - stabilized novel view
  bullet   time frozen at --freeze_t, camera moves along a spiral  - "bullet time"
  spiral   camera spirals while time advances                      - full 4D novel view

    python render_video.py -m output/clip --modes replay,fixed,bullet,spiral [--depth_video]
"""
import os
from argparse import ArgumentParser

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from video4d import paths
from video4d.backdrop import Backdrop


def write_mp4(path, frames, fps):
    h, w = frames[0].shape[:2]
    w2, h2 = w - w % 2, h - h % 2  # yuv420p needs even dimensions
    gen = imageio_ffmpeg.write_frames(path, (w2, h2), fps=fps, quality=8, macro_block_size=1)
    gen.send(None)
    for f in frames:
        gen.send(np.ascontiguousarray(f[:h2, :w2]))
    gen.close()


@torch.no_grad()
def main(dataset, pipe, args):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    cams = sorted(scene.getTrainCameras() + scene.getTestCameras(), key=lambda c: c.time)
    ref = cams[len(cams) // 2]
    bg = torch.tensor([1., 1., 1.] if dataset.white_background else [0., 0., 0.], device="cuda")
    out_dir = os.path.join(dataset.model_path, "videos", f"iter_{scene.loaded_iter}")
    os.makedirs(out_dir, exist_ok=True)

    bd = None
    if args.backdrop:
        bd = Backdrop(os.path.join(dataset.model_path, "backdrop"))
        bg = torch.zeros(3, device="cuda")  # premultiplied colour for compositing
    w2cs = [paths.w2c_of(c) for c in cams]
    points = gaussians.get_xyz.cpu().numpy()
    n = args.n_frames or len(cams)
    times = np.linspace(0.0, 1.0, n)

    plans = {}
    if "replay" in args.modes:
        plans["replay"] = list(zip(paths.smooth_poses(w2cs), [c.time for c in cams]))
    if "fixed" in args.modes:
        center = np.linalg.inv(paths.mean_pose(w2cs))
        plans["fixed"] = [(center, t) for t in times]
    if "bullet" in args.modes:
        plans["bullet"] = [(p, args.freeze_t) for p in paths.spiral(w2cs, points, n, 1, args.radius)]
    if "spiral" in args.modes:
        plans["spiral"] = list(zip(paths.spiral(w2cs, points, n, 2, args.radius), times))

    for name, plan in plans.items():
        frames, depths = [], []
        for w2c, t in tqdm(plan, desc=name):
            cam = paths.minicam(w2c, ref, t)
            pkg = render(cam, gaussians, pipe, bg)
            img = bd.composite(render, cam, gaussians, pipe) if bd else pkg["render"]
            frames.append((img.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy())
            if args.depth_video:
                depths.append(pkg["depth"][0].cpu().numpy())
        path = os.path.join(out_dir, f"{name}{'_backdrop' if bd else ''}.mp4")
        write_mp4(path, frames, args.fps)
        print(f"[render] {path}")
        if depths:
            # one colour range per video (inverse depth, near = red) so flicker stays visible
            lo, hi = np.percentile(np.stack(depths), [1, 99])
            cmap = [cv2.applyColorMap(np.uint8(np.clip((d - lo) / (hi - lo + 1e-8), 0, 1) * 255),
                                      cv2.COLORMAP_TURBO)[..., ::-1] for d in depths]
            write_mp4(os.path.join(out_dir, f"{name}_depth.mp4"), cmap, args.fps)
            print(f"[render] {name}_depth.mp4")

    if args.export_ply:
        ply_dir = os.path.join(dataset.model_path, "ply_sequence")
        for i, t in enumerate(tqdm(np.linspace(0, 1, args.export_ply), desc="ply")):
            gaussians.save_ply(os.path.join(ply_dir, f"t_{i:04d}.ply"), t=float(t))
        print(f"[export] {args.export_ply} PLYs -> {ply_dir}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--modes", default="replay,fixed,bullet,spiral")
    parser.add_argument("--n_frames", type=int, default=0, help="frames per video (0: #cameras)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--freeze_t", type=float, default=0.5)
    parser.add_argument("--radius", type=float, default=1.0, help="spiral radius multiplier")
    parser.add_argument("--export_ply", type=int, default=0, help="number of PLYs over time")
    parser.add_argument("--depth_video", action="store_true", help="also write <mode>_depth.mp4")
    parser.add_argument("--backdrop", action="store_true",
                        help="composite the generated backdrop (make_backdrop.py) -> <mode>_backdrop.mp4")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    args.modes = args.modes.split(",")
    safe_state(args.quiet)
    main(model.extract(args), pipeline.extract(args), args)
