"""Generate a static, world-anchored backdrop for a trained scene.

    python make_backdrop.py -m output/clip --ground_prompt "..." --pano_prompt "..."

Writes output/clip/backdrop/{ground.png, pano.png, backdrop.json}. Then:

    python render_video.py -m output/clip --backdrop

Needs `diffusers` and about 9 GB of free GPU memory (SDXL inpainting, fp16).
"""
import os
from argparse import ArgumentParser

import numpy as np
import pycolmap
import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from video4d import backdrop, paths

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--ground_prompt",
                        default="seamless texture of a plain table top, top view, flat even lighting, high detail")
    parser.add_argument("--pano_prompt",
                        default="photo of a bright indoor room, natural light, realistic, wide angle")
    parser.add_argument("--radius", type=float, default=3.0,
                        help="cover spiral paths up to this multiple of the captured spread")
    parser.add_argument("--pano_blur", type=float, default=1.5, help="pixels; 0 keeps it sharp")
    parser.add_argument("--max_ground", type=float, default=3.0,
                        help="ground half-size cap, as a multiple of the observed surface")
    parser.add_argument("--no_colour_match", action="store_true",
                        help="keep the generated ground colours (when the surroundings differ from the observed surface)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    safe_state(args.quiet)
    ds, pp = model.extract(args), pipeline.extract(args)

    with torch.no_grad():
        g = GaussianModel(ds.sh_degree)
        scene = Scene(ds, g, load_iteration=args.iteration, shuffle=False)
        cams = sorted(scene.getTrainCameras() + scene.getTestCameras(), key=lambda c: c.time)
        w2cs = [paths.w2c_of(c) for c in cams]
        pts = g.get_xyz.cpu().numpy()
        targets = [p for r in (1.0, 2.0, args.radius) for p in paths.spiral(w2cs, pts, 16, 1, r)]
        rec = pycolmap.Reconstruction(os.path.join(ds.source_path, "sparse", "0"))
        sfm = np.array([p.xyz for p in rec.points3D.values()])
        backdrop.generate(g, render, pp, cams, sfm, os.path.join(ds.model_path, "backdrop"),
                          args.ground_prompt, args.pano_prompt, targets,
                          pano_blur=args.pano_blur, seed=args.seed,
                          max_ground=args.max_ground, match_colour=not args.no_colour_match)
