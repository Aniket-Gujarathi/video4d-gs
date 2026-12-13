"""Camera poses for a video via COLMAP (pycolmap), written in the layout the
3DGS COLMAP loader expects:

    scene_dir/images/       undistorted frames
    scene_dir/sparse/0/     PINHOLE cameras, poses, sparse points
"""
import os
import shutil

import pycolmap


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
