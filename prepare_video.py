"""Phone video -> COLMAP scene with per-frame timestamps.

    python prepare_video.py --video clip.mp4 --scene data/scenes/clip
"""
import os
from argparse import ArgumentParser

from video4d.ingest import extract_frames
from video4d.sfm import run_sfm

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--scene", required=True, help="output scene directory")
    p.add_argument("--fps", type=float, default=10.0, help="target sampling rate")
    p.add_argument("--max_frames", type=int, default=300)
    p.add_argument("--max_size", type=int, default=1600, help="long-side pixel cap")
    p.add_argument("--camera_model", default="OPENCV",
                   help="COLMAP model before undistortion (OPENCV, SIMPLE_RADIAL, ...)")
    p.add_argument("--overlap", type=int, default=20, help="sequential matching window")
    p.add_argument("--skip_ingest", action="store_true", help="reuse existing input/")
    a = p.parse_args()

    os.makedirs(a.scene, exist_ok=True)
    if not a.skip_ingest:
        extract_frames(a.video, a.scene, a.fps, a.max_frames, a.max_size)
    run_sfm(a.scene, a.camera_model, a.overlap, a.max_size)
    print(f"[done] scene ready at {a.scene}")
