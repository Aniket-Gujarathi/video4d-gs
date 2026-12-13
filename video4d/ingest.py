"""Turn a phone video into a timestamped, blur-filtered set of frames.

Output layout (inside `scene_dir`):
    input/00000.jpg ...      selected frames (rotation metadata applied by ffmpeg)
    frames.json              [{"name", "time_sec", "t"}], t normalized to [0, 1]
"""
import json
import os
import shutil
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np


def probe(video_path):
    """Return (fps, duration_sec, (w, h)) using ffmpeg's metadata header."""
    gen = imageio_ffmpeg.read_frames(video_path)
    meta = next(gen)
    gen.close()
    return float(meta["fps"]), float(meta["duration"]), tuple(meta["size"])


def sharpness(path):
    """Variance of the Laplacian: a cheap, standard motion-blur proxy."""
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_frames(video_path, scene_dir, target_fps=10.0, max_frames=300,
                   max_size=1600, oversample=3, jpeg_quality=2):
    """Sample frames at ~`target_fps`, keeping the sharpest of every
    `oversample` consecutive candidates.

    `max_frames` lowers the effective rate for long clips so training memory
    stays bounded (every frame is held on the GPU during training).
    """
    src_fps, duration, _ = probe(video_path)
    fps = min(target_fps, src_fps, max_frames / max(duration, 1e-6))
    cand_fps = min(fps * oversample, src_fps)
    oversample = max(1, int(round(cand_fps / fps)))

    # Long side capped at max_size; -2 keeps dimensions even for codecs.
    scale = (f"scale='if(gt(iw,ih),min(iw,{max_size}),-2)'"
             f":'if(gt(iw,ih),-2,min(ih,{max_size}))'")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    input_dir = os.path.join(scene_dir, "input")
    if os.path.isdir(input_dir):
        shutil.rmtree(input_dir)
    os.makedirs(input_dir)

    with tempfile.TemporaryDirectory(dir=scene_dir) as tmp:
        subprocess.run([ffmpeg, "-loglevel", "error", "-i", video_path,
                        "-vf", f"fps={cand_fps},{scale}", "-q:v", str(jpeg_quality),
                        os.path.join(tmp, "%06d.jpg")], check=True)
        cands = sorted(os.listdir(tmp))
        if not cands:
            raise RuntimeError(f"ffmpeg produced no frames from {video_path}")

        frames = []
        for start in range(0, len(cands), oversample):
            window = cands[start:start + oversample]
            scores = [sharpness(os.path.join(tmp, c)) for c in window]
            best = int(np.argmax(scores))
            name = f"{len(frames):05d}.jpg"
            shutil.move(os.path.join(tmp, window[best]), os.path.join(input_dir, name))
            # ffmpeg's fps filter emits candidate i at time i / cand_fps.
            frames.append({"name": name, "time_sec": (start + best) / cand_fps,
                           "sharpness": scores[best]})

    t_max = max(f["time_sec"] for f in frames) or 1.0
    for f in frames:
        f["t"] = f["time_sec"] / t_max
    with open(os.path.join(scene_dir, "frames.json"), "w") as fh:
        json.dump({"video": os.path.abspath(video_path), "src_fps": src_fps,
                   "sample_fps": fps, "frames": frames}, fh, indent=1)
    print(f"[ingest] {len(frames)} frames @ {fps:.2f} fps from {duration:.1f}s video "
          f"(best of {oversample} by sharpness)")
    return frames
