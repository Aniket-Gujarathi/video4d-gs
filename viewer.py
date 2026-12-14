"""Interactive web viewer for a trained video scene (open the printed URL).

    python viewer.py -m output/clip [--port 8080]

Orbit with the mouse; scrub or play time with the GUI. Rendering happens on
this machine's GPU and frames stream to the browser, so it also works over
SSH port forwarding (ssh -L 8080:localhost:8080 host).
"""
import os
import time
from argparse import ArgumentParser

import numpy as np
import torch
import viser
import viser.transforms as vtf

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.graphics_utils import focal2fov, fov2focal
from video4d import paths
from video4d.backdrop import Backdrop


class _Intrinsics:
    """Minimal stand-in for paths.minicam's `ref` camera."""

    def __init__(self, width, height, fovy):
        self.image_width, self.image_height = width, height
        self.FoVy = fovy
        self.FoVx = focal2fov(fov2focal(fovy, height), width)


@torch.no_grad()
def main(dataset, pipe, args):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    cams = sorted(scene.getTrainCameras() + scene.getTestCameras(), key=lambda c: c.time)
    w2cs = [paths.w2c_of(c) for c in cams]
    c2w0 = paths.mean_pose(w2cs)
    focus = c2w0[:3, 3] + c2w0[:3, 2] * paths.focus_distance(c2w0, gaussians.get_xyz.cpu().numpy())
    bg = torch.tensor([1., 1., 1.] if dataset.white_background else [0., 0., 0.], device="cuda")

    server = viser.ViserServer(host=args.host, port=args.port)
    t_slider = server.gui.add_slider("time", 0.0, 1.0, 0.001, 0.0)
    playing = server.gui.add_checkbox("play", scene.is_dynamic)
    speed = server.gui.add_slider("loop seconds", 1.0, 30.0, 0.5, 5.0)
    max_res = server.gui.add_slider("max resolution", 256, 2048, 64, 1024)
    bd_dir = os.path.join(dataset.model_path, "backdrop")
    bd = Backdrop(bd_dir) if os.path.exists(os.path.join(bd_dir, "backdrop.json")) else None
    show_bd = server.gui.add_checkbox("generated backdrop", bd is not None, disabled=bd is None)
    stats = server.gui.add_markdown("")

    @server.on_client_connect
    def _(client):
        # Start at the average capture viewpoint, orbiting the scene centre.
        client.camera.up_direction = -c2w0[:3, 1]
        client.camera.position = c2w0[:3, 3]
        client.camera.wxyz = vtf.SO3.from_matrix(c2w0[:3, :3]).wxyz
        client.camera.look_at = focus

    last = time.time()
    while True:
        now = time.time()
        if playing.value and scene.is_dynamic:
            t_slider.value = (t_slider.value + (now - last) / speed.value) % 1.0
        last = now
        for client in list(server.get_clients().values()):
            cam = client.camera
            # viser cameras use the OpenCV convention (+z forward, +y down), like COLMAP.
            c2w = np.eye(4)
            c2w[:3, :3] = vtf.SO3(np.asarray(cam.wxyz)).as_matrix()
            c2w[:3, 3] = cam.position
            h = int(max_res.value)
            w = int(h * cam.aspect)
            if w > max_res.value:
                w, h = int(max_res.value), int(max_res.value / cam.aspect)
            tic = time.time()
            mc = paths.minicam(np.linalg.inv(c2w), _Intrinsics(w, h, cam.fov), t_slider.value)
            if bd is not None and show_bd.value:
                img = bd.composite(render, mc, gaussians, pipe)
            else:
                img = render(mc, gaussians, pipe, bg)["render"]
            img = (img.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
            client.scene.set_background_image(img, format="jpeg", jpeg_quality=90)
            stats.content = f"{w}x{h} &nbsp; {1000 * (time.time() - tic):.0f} ms/frame &nbsp; " \
                            f"{gaussians.get_xyz.shape[0]:,} Gaussians"
        time.sleep(1 / 60)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = get_combined_args(parser)
    main(model.extract(args), pipeline.extract(args), args)
