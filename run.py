"""One command: phone video -> trained 4D Gaussian scene -> rendered videos.

    python run.py --video clip.mp4 --name clip
    python viewer.py -m output/clip        # then explore interactively

Each stage runs as its own process (GPU memory is fully released in between)
and is skipped when its output already exists, so a failed run can be resumed.
"""
import os
import subprocess
import sys
from argparse import ArgumentParser


def stage(name, cmd):
    print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
    subprocess.run([sys.executable] + cmd, check=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--name", help="defaults to the video file name")
    p.add_argument("--data_root", default="data/scenes")
    p.add_argument("--out_root", default="output")
    p.add_argument("--fps", type=float, default=10.0, help="frame sampling rate")
    p.add_argument("--max_frames", type=int, default=300)
    p.add_argument("--iterations", type=int, default=20_000)
    p.add_argument("--resolution", "-r", type=int, default=-1,
                   help="training downscale (1,2,4,8) or target width; -1: cap at 1600px")
    p.add_argument("--eval", action="store_true", help="hold out every 8th frame and report PSNR")
    p.add_argument("--static", action="store_true", help="fit a static 3DGS instead (baseline)")
    p.add_argument("--depth", action="store_true",
                   help="add a monocular depth prior (Depth-Anything-V2) to the training loss")
    p.add_argument("--backdrop", action="store_true",
                   help="generate a backdrop for unobserved space (SDXL; ~9 GB GPU). Prompts: make_backdrop.py")
    p.add_argument("--data_device", default="cuda", help="'cpu' saves VRAM for long clips")
    p.add_argument("--force", action="store_true", help="redo stages whose output exists")
    a = p.parse_args()

    name = a.name or os.path.splitext(os.path.basename(a.video))[0]
    scene = os.path.join(a.data_root, name)
    model = os.path.join(a.out_root, name)

    if a.force or not os.path.exists(os.path.join(scene, "sparse", "0")):
        stage("prepare", ["prepare_video.py", "--video", a.video, "--scene", scene,
                          "--fps", str(a.fps), "--max_frames", str(a.max_frames)])

    if a.depth and (a.force or not os.path.exists(os.path.join(scene, "sparse", "0", "depth_params.json"))):
        stage("depth", ["-m", "video4d.depth", "--scene", scene])

    it = a.iterations
    if a.force or not os.path.exists(os.path.join(model, "point_cloud", f"iteration_{it}")):
        cmd = ["train.py", "-s", scene, "-m", model, "-r", str(a.resolution),
               "--data_device", a.data_device, "--iterations", str(it),
               "--position_lr_max_steps", str(it),
               "--densify_until_iter", str(it // 2),
               "--test_iterations", str(it), "--save_iterations", str(it)]
        cmd += ["--eval"] if a.eval else []
        cmd += ["--static"] if a.static else []
        cmd += ["-d", "depths"] if a.depth else []
        stage("train", cmd)

    if a.backdrop and (a.force or not os.path.exists(os.path.join(model, "backdrop", "backdrop.json"))):
        stage("backdrop", ["make_backdrop.py", "-m", model])

    stage("render", ["render_video.py", "-m", model, "--export_ply", "0"] + (["--backdrop"] if a.backdrop else []))
    print(f"\nDone. Videos: {model}/videos/   Viewer: python viewer.py -m {model}")
