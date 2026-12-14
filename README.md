# Phone Video → 4D Gaussian Scene

Turn a handheld phone video of a scene with motion into a photorealistic,
time-varying (4D) Gaussian Splatting model that you can re-render from new
viewpoints at any moment in time.

![Demo: input video, fixed novel camera, bullet time, full 4D](docs/demo.gif)

*Left to right: the input phone video, then renders from the trained 4D model.
A fixed new camera while time plays, bullet time (time frozen, camera moves),
and camera and time moving together. Scene: HyperNeRF `slice-banana`, 165
frames, 20k iterations, about 31 min of training on an RTX 5060 Ti.
[Higher-quality mp4](docs/demo.mp4).*

Built on the official [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
code (rasterizer, densification, depth and exposure handling). It adds a
video ingest stage, COLMAP poses through pycolmap, and a 4DGS-style HexPlane
deformation field. For the upstream options (e.g. depth regularisation,
exposure compensation) see the
[original README](https://github.com/graphdeco-inria/gaussian-splatting#readme).

```
phone.mp4
 ├─ prepare_video.py  ffmpeg frames (rotation-aware, sharpest-of-N) → frames.json timestamps
 │                    → pycolmap SIFT + sequential matching → mapping → undistort (PINHOLE)
 ├─ train.py          static 3DGS warm-up (3k its) → + deformation field D(x, y, z, t)
 │                    → Δposition, Δrotation, Δscale per Gaussian
 ├─ render_video.py   replay / fixed-view / bullet-time / spiral mp4s, per-time PLYs
 └─ viewer.py         browser viewer with time slider (viser)
```

## Install

Tested on Ubuntu with an RTX 5060 Ti (sm_120), driver 595, nvcc 13.2,
torch 2.14.1+cu130, and Python 3.10.

```bash
git clone --recursive <this repo> && cd <repo>
conda env create -f environment.yml && conda activate video4d
# Build the CUDA extensions against the installed torch:
export TORCH_CUDA_ARCH_LIST="12.0"   # your GPU's compute capability
pip install --no-build-isolation ./submodules/simple-knn ./submodules/fused-ssim \
    ./submodules/diff-gaussian-rasterization
```

COLMAP comes from the `pycolmap` wheel and ffmpeg from `imageio-ffmpeg`, so
neither needs a system install.

## Quickstart

```bash
python run.py --video my_clip.mp4                 # prepare → train → render
python viewer.py -m output/my_clip                # open http://127.0.0.1:8080
```

Useful flags for `run.py`:
- `--fps 10`: frame sampling rate.
- `--max_frames 300`
- `--iterations 20000`
- `-r 2`: train at half resolution.
- `--data_device cpu`: keeps images in host RAM. Use it for long clips or a small GPU.
- `--eval`: holds out every 8th frame and reports PSNR on them.
- `--static`: fits a static 3DGS instead, as a baseline.
- `--depth`: adds a monocular depth prior (Depth-Anything-V2-Small, about 100 MB of
  weights downloaded on first use). It gives cleaner geometry at no cost in image
  quality; see Results.
- `--backdrop`: fills space the video never saw with a generated, static backdrop
  (SDXL inpainting, about 7 GB of weights on first use, about 9 GB of GPU memory). See
  "Generated backdrop" below.

The prepare and train stages are skipped if their output already exists. Pass `--force` to redo them.

The stages can also be run on their own:

```bash
python prepare_video.py --video clip.mp4 --scene data/scenes/clip --fps 10
python -m video4d.depth --scene data/scenes/clip            # optional depth prior
python train.py -s data/scenes/clip -m output/clip --iterations 20000 [-d depths]
python make_backdrop.py -m output/clip --ground_prompt "..." --pano_prompt "..."  # optional
python render_video.py -m output/clip --modes replay,fixed,bullet,spiral --export_ply 30 [--depth_video] [--backdrop]
```

Outputs, under `output/<name>/`:
- `point_cloud/iteration_N/`: `point_cloud.ply` holds the canonical Gaussians, and `deformation.pth` the deformation field.
- `videos/iter_N/*.mp4`
- `ply_sequence/t_XXXX.ply`: the Gaussians baked at each time step. These open in any static 3DGS viewer.

## Capturing a good video

Reconstructing a moving scene from a single moving camera is underdetermined.
The capture decides most of the quality.

- **Move the camera**, sideways around the subject rather than rotating on the spot. Poses and depth come from parallax.
- **Keep most of the frame static.** COLMAP estimates poses from the background, so a large moving object can break registration.
- **Use 10–30 s at 30/60 fps with slow, smooth motion.** Fast pans blur frames, and the sharpest-frame filter can only reject so many.
- **Lock exposure and focus** (long-press on iOS and Android). Auto-exposure flicker otherwise gets baked into the scene. If you can't lock it, add `--train_test_exp`.
- **Avoid** mirrors, glass, screens, and textureless walls.

Expect photorealistic results near the path you filmed. Moving parts degrade
as the viewpoint moves away from that path, because each moment in time was
seen from only one viewpoint.

## Results

These are measured on HyperNeRF `interp_slice-banana`: a handheld phone
capture of 330 frames at 536×960, re-encoded to an mp4 and run through this
pipeline from the raw video. The dataset's own poses are not used.

| stage | result |
|---|---|
| prepare (165 frames @ 15 fps) | 165/165 registered, 0.88 px reprojection error, 1m47s (CPU SIFT) |
| static 3DGS, 10k its, `-r 2` | **22.9 dB** PSNR on 21 held-out frames, 2m |
| 4D (this repo), 10k its, `-r 2` | **31.6 dB** PSNR on the same frames, 6m45s |
| `run.py --iterations 10000 -r 2 --eval`, then `render.py` + `metrics.py` | 31.7 dB PSNR · 0.913 SSIM · 0.092 LPIPS |
| static 3DGS, full res (521×941), 20k its | 23.3 dB PSNR · 0.792 SSIM · 0.290 LPIPS, 8m |
| `run.py --eval` (defaults: full res, 20k its) | **30.4 dB** PSNR · 0.851 SSIM · 0.159 LPIPS, 27m end to end, 4.7 GB peak VRAM |

These numbers come from our own SfM poses and train/test split, so they are
not comparable with the HyperNeRF or 4DGS papers.
Rows at different resolutions are not comparable with each other either:
full-resolution scores include fine detail that downsampling removes.

**Sharper undistortion (Lanczos instead of COLMAP's bilinear).** These are
full resolution, with the same poses and 21 held-out frames. All models are
scored against the same Lanczos frames. Sharpness is the variance of the
Laplacian; the target frames score 326.

| model | PSNR | SSIM | LPIPS ↓ | sharpness | Gaussians | train |
|---|---|---|---|---|---|---|
| bilinear frames, 20k its | 29.62 | 0.818 | 0.185 | 93 | 396k | 27m |
| Lanczos frames, 20k its (default) | 29.33 | 0.808 | 0.177 | 168 | 519k | 31m |
| Lanczos frames, 30k its | 29.27 | 0.809 | 0.169 | 181 | 580k | 54m |

Renders are about 1.8× sharper and perceptually better (lower LPIPS).
PSNR and SSIM drop slightly, the usual perception–distortion trade-off:
when detail is slightly misaligned (residual pose error), pixel metrics
favour blur. 30k iterations add little for 1.7× the training time.

**Monocular depth prior (`--depth`).** Depth-Anything-V2-Small predicts relative
inverse depth for each frame (19 s for 165 frames). A robust per-frame scale and offset
maps it onto COLMAP's points (correlation 0.93, median error 2.5%), and the
existing 3DGS depth loss uses it. Same scene and settings as the Lanczos 20k row:

| model | PSNR | SSIM | LPIPS ↓ | depth error, held-out frames ↓ | depth flicker, fixed camera ↓ | train |
|---|---|---|---|---|---|---|
| without depth | 29.33 | 0.808 | 0.177 | 1.46% | 2.60% | 31m |
| with `--depth` | 29.27 | 0.809 | 0.178 | **1.30%** | **1.97%** | 32m |

Depth error is the median relative inverse-depth error at COLMAP points in held-out
frames. Flicker is the median temporal variation of rendered depth seen from a
fixed camera. Image metrics are unchanged within noise. Geometry improves: textured
surfaces such as the cutting board no longer carry speckled depth from the wood grain
(compare `bullet_depth.mp4` from `render_video.py --depth_video`). Only static points
can be checked against COLMAP, so the effect on the moving slicer is not measured.

## Generated backdrop

Views far from the captured path see space the video never observed, which
renders as black: 0.6% of pixels on the default spiral, 6.6% at 2× its radius
and 17% at 3× on the sample clip. `make_backdrop.py` fills it with content that
is plausible rather than measured, and consistent between views and over time:

- **Ground.** RANSAC finds the dominant plane, here the cutting board. It gets
  one texture, generated by SDXL from `--ground_prompt` and blended into a
  top-down render of the observed surface. Being real geometry, it moves with
  correct parallax. It is mip-mapped, so it does not alias at grazing angles,
  and it ends at 3× the observed size (`--max_ground`), fading out.
- **Panorama.** Everything else comes from one equirectangular image from
  `--pano_prompt` on a sphere around the capture, slightly blurred like an
  out-of-focus background.
- **Compositing.** `C = C_gaussians + (1 - alpha) * C_backdrop`, with alpha from a
  second render pass. Rendering is about 2× slower (23 → 45 ms/frame at 521×941).

Everything is generated once and is static, so it cannot flicker. Lessons from
building it: when SDXL sees the busy foreground as context, it continues it. It
painted a whole person from the operator's arms, and turned the banana peel
into plums. So both images are generated from the prompt alone, and
`--no_colour_match` exists for when the surroundings should not take the
observed surface's colours. Prompts matter: long wooden planks seen at shallow
angles read as streaks, and a matte stone counter looks right.

```bash
python make_backdrop.py -m output/clip --no_colour_match \
  --ground_prompt "top view photo of a dark grey stone kitchen countertop, matte, fine texture" \
  --pano_prompt "photo of a bright home kitchen, white walls, natural light, realistic"
python render_video.py -m output/clip --backdrop     # -> videos/iter_N/<mode>_backdrop.mp4
```

The viewer shows the backdrop when one exists, with a checkbox to turn it off.
The generated content is not real: do not use it for measurement.

## Repository layout

| path | role |
|---|---|
| `video4d/ingest.py` | frame extraction, blur rejection, timestamps |
| `video4d/sfm.py` | pycolmap mapping and undistortion |
| `video4d/paths.py` | camera paths (smoothing, spiral, look-at) |
| `video4d/depth.py` | monocular depth maps and their alignment to COLMAP |
| `video4d/backdrop.py`, `make_backdrop.py` | generated ground plane and panorama for unobserved space |
| `scene/deformation.py` | HexPlane deformation field and regularisers |
| `scene/`, `gaussian_renderer/`, `utils/` | 3DGS core, extended with time |
| `prepare_video.py`, `train.py`, `render_video.py`, `viewer.py`, `run.py` | CLIs |

## Known limitations

- **Moving objects can corrupt camera poses.** There's no masking of moving objects before SfM yet. A planned fix is to mask them with a segmentation or optical-flow model.
- **Feature matching runs on the CPU.** The pycolmap wheel doesn't include CUDA, so expect about 2 minutes per 150 frames.
- **Every training frame is loaded up front.** Use `--data_device cpu` and/or `--max_frames` for long clips.
- **The depth prior is predicted frame by frame.** It is not temporally consistent; a video depth model could reduce flicker further.

## License and credits

The code is derived from Inria's 3D Gaussian Splatting and remains under its
[license](LICENSE.md): **non-commercial research and evaluation use only**.

- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
- Wu et al., *4D Gaussian Splatting for Real-Time Dynamic Scene Rendering*, CVPR 2024. Our deformation design follows this paper; the code is our own implementation.
- Fridovich-Keil et al., *K-Planes*, CVPR 2023.
- Schönberger & Frahm, *COLMAP*, CVPR 2016.
- Yang et al., *Depth Anything V2*, NeurIPS 2024 (Small model, Apache-2.0).
- Podell et al., *SDXL*, 2023; inpainting weights `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (CreativeML Open RAIL++-M).
- Test data: Park et al., *HyperNeRF*, SIGGRAPH Asia 2021.
