"""Camera poses for a video via COLMAP (pycolmap), written in the layout the
3DGS COLMAP loader expects:

    scene_dir/images/       undistorted frames
    scene_dir/sparse/0/     PINHOLE cameras, poses, sparse points
"""
import os
import shutil

import cv2
import numpy as np
import pycolmap


def resample_lanczos(dist_cameras, undist_sparse, input_dir, images_dir):
    """Re-do the undistortion warp with Lanczos-4 instead of COLMAP's bilinear.

    Bilinear resampling at sub-pixel offsets is a low-pass filter: on phone
    footage it removed ~55% of the high-frequency energy (Laplacian variance
    361 -> 167), which the model then learns as blur. Lanczos keeps ~88%.
    Geometry is unchanged: same distorted -> undistorted camera mapping, so the
    COLMAP model written by undistort_images stays valid.
    """
    undist = pycolmap.Reconstruction(undist_sparse)
    maps = {}
    for img in undist.images.values():
        cu, cd = undist.cameras[img.camera_id], dist_cameras[img.camera_id]
        if img.camera_id not in maps:
            # COLMAP pixel centres sit at +0.5; cv2.remap uses integer centres.
            u, v = np.meshgrid(np.arange(cu.width) + 0.5, np.arange(cu.height) + 0.5)
            rays = cu.cam_from_img(np.stack([u.ravel(), v.ravel()], 1))
            src = cd.img_from_cam(np.concatenate([rays, np.ones((len(rays), 1))], 1)) - 0.5
            src = src.reshape(cu.height, cu.width, 2).astype(np.float32)
            maps[img.camera_id] = (src[..., 0], src[..., 1])
        mx, my = maps[img.camera_id]
        out = cv2.remap(cv2.imread(os.path.join(input_dir, img.name)), mx, my,
                        cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        # 4:4:4 chroma, q100: keep the re-encode from undoing the gain.
        cv2.imwrite(os.path.join(images_dir, img.name), out,
                    [cv2.IMWRITE_JPEG_QUALITY, 100,
                     cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])


def run_sfm(scene_dir, camera_model="OPENCV", overlap=20, max_image_size=1600):
    input_dir = os.path.join(scene_dir, "input")
    work = os.path.join(scene_dir, "distorted")
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    db = os.path.join(work, "database.db")

    # One phone camera with fixed zoom: share intrinsics across all frames.
    pycolmap.extract_features(
        db, input_dir,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=pycolmap.ImageReaderOptions(camera_model=camera_model),
        extraction_options=pycolmap.FeatureExtractionOptions(max_image_size=max_image_size))

    # Video frames are ordered: match each frame to its temporal neighbours
    # (plus quadratically spaced ones for longer baselines) instead of O(N^2).
    pycolmap.match_sequential(
        db, pairing_options=pycolmap.SequentialPairingOptions(
            overlap=overlap, quadratic_overlap=True, loop_detection=False))

    sparse = os.path.join(work, "sparse")
    os.makedirs(sparse)
    recs = pycolmap.incremental_mapping(db, input_dir, sparse)
    if not recs:
        raise RuntimeError("COLMAP failed to register any images. Typical causes: "
                           "too little camera translation, motion blur, or the moving "
                           "object dominating the frame.")
    best_id, rec = max(recs.items(), key=lambda kv: kv[1].num_reg_images())
    n_in = len(os.listdir(input_dir))
    print(f"[sfm] model {best_id}: {rec.num_reg_images()}/{n_in} frames registered, "
          f"{rec.num_points3D()} points, reproj err {rec.compute_mean_reprojection_error():.3f}px")
    if len(recs) > 1:
        print(f"[sfm] warning: {len(recs)} disconnected models; using the largest")

    # Undistort to PINHOLE (the rasterizer assumes an ideal pinhole camera).
    for d in ("images", "sparse", "stereo"):
        shutil.rmtree(os.path.join(scene_dir, d), ignore_errors=True)
    pycolmap.undistort_images(scene_dir, os.path.join(sparse, str(best_id)), input_dir)
    resample_lanczos(rec.cameras, os.path.join(scene_dir, "sparse"), input_dir,
                     os.path.join(scene_dir, "images"))
    sp = os.path.join(scene_dir, "sparse")
    os.makedirs(os.path.join(sp, "0"))
    for f in os.listdir(sp):
        if f != "0":
            shutil.move(os.path.join(sp, f), os.path.join(sp, "0", f))
    shutil.rmtree(os.path.join(scene_dir, "stereo"), ignore_errors=True)
    for f in os.listdir(scene_dir):
        if f.startswith("run-colmap"):
            os.remove(os.path.join(scene_dir, f))
    return rec.num_reg_images(), n_in
