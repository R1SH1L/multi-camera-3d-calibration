"""
pose2d.py - Stage 1: 2D body keypoints (RTMPose, HALPE_26) for every camera video of one subject.

ROLE
    Reads subjects/<id>/<videos_dir>/<cam>.mp4 for each camera in config.toml and writes, in
    subjects/<id>/output/1_pose2d/:
        <cam>_json/<cam>_000000.json ...   one OpenPose-format file per frame (Pose2Sim reads these in stage 3)
        <cam>_2d.mp4                       the video with the skeleton drawn (to check the quality by eye)
    One person per frame: if several are detected, the one with the largest skeleton is kept. An empty
    file is written when nobody is found, so frame numbers always match the video.
    The first run downloads the RTMPose models (internet needed once).

HOW TO CALL (from posture/)
    python pipeline/pose2d.py s01
    python pipeline/pose2d.py s01 --videos raw      (use another folder inside subjects/s01/)
"""
import argparse
import json
import time

import cv2
import numpy as np
from rtmlib import BodyWithFeet, PoseTracker

from common import CAMERAS, CFG, HALPE26_EDGES, paths


def make_tracker():
    """RTMPose HALPE_26 model; settings from config.toml [pose2sim] and [pose2d]."""
    p = CFG["pose2sim"]
    if p["pose_model"] != "HALPE_26":
        raise SystemExit("pose2d.py supports pose_model = HALPE_26 only")
    return PoseTracker(BodyWithFeet, det_frequency=CFG["pose2d"]["det_frequency"], mode=p["mode"],
                       to_openpose=False, backend="onnxruntime", device=p["device"].lower(), tracking=False)


def main_person(kpts, scores):
    """Index of the person with the largest skeleton (box of confident keypoints), or None."""
    best, best_area = None, 0.0
    for i, (k, s) in enumerate(zip(kpts, scores)):
        ok = k[s > 0.3]
        if len(ok) < 5:
            continue
        area = float(np.ptp(ok[:, 0]) * np.ptp(ok[:, 1]))
        if area > best_area:
            best, best_area = i, area
    return best


def write_json(path, kpt=None, score=None):
    """OpenPose-format frame file (x, y, confidence per keypoint); empty 'people' if nobody was found."""
    people = []
    if kpt is not None:
        flat = np.column_stack([kpt, score]).ravel().round(3).tolist()
        people = [{"person_id": [-1], "pose_keypoints_2d": flat, "face_keypoints_2d": [],
                   "hand_left_keypoints_2d": [], "hand_right_keypoints_2d": []}]
    path.write_text(json.dumps({"version": 1.3, "people": people}))


def draw(img, kpt, score, thr):
    """Draw the skeleton (lines + points) on img, in place."""
    for a, b in HALPE26_EDGES:
        if score[a] > thr and score[b] > thr:
            cv2.line(img, (int(kpt[a][0]), int(kpt[a][1])), (int(kpt[b][0]), int(kpt[b][1])), (0, 255, 0), 3)
    for p, s in zip(kpt, score):
        if s > thr:
            cv2.circle(img, (int(p[0]), int(p[1])), 5, (0, 0, 255), -1)


def run_camera(cam, video, out, tracker, cfg):
    """2D pose for one video -> JSON per frame (+ skeleton video). Returns (frames, frames with a person, mean confidence)."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    jdir = out / f"{cam}_json"
    jdir.mkdir(parents=True, exist_ok=True)
    sc, writer = cfg["video_scale"], None
    if cfg["save_video"]:
        writer = cv2.VideoWriter(str(out / f"{cam}_2d.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 CFG["project"]["fps"], (int(w * sc), int(h * sc)))
    found, conf, i, t0 = 0, [], 0, time.time()
    while True:
        ok, img = cap.read()
        if not ok:
            break
        kpts, scores = tracker(img)
        k = main_person(kpts, scores)
        if k is None:
            write_json(jdir / f"{cam}_{i:06d}.json")
        else:
            write_json(jdir / f"{cam}_{i:06d}.json", kpts[k], scores[k])
            found += 1
            conf.append(float(scores[k].mean()))
            if writer:
                draw(img, kpts[k], scores[k], cfg["draw_min_conf"])
        if writer:
            writer.write(cv2.resize(img, None, fx=sc, fy=sc))
        i += 1
        if i % 500 == 0:
            print(f"  {cam}: {i}/{total} frames, {i / (time.time() - t0):.1f} fps")
    cap.release()
    if writer:
        writer.release()
    return i, found, float(np.mean(conf)) if conf else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject", help="subject id = folder name in subjects/")
    ap.add_argument("--videos", default=None, help="video folder inside subjects/<id>/ (default: config videos_dir)")
    a = ap.parse_args()

    p = paths(a.subject)
    vdir = p["subject"] / a.videos if a.videos else p["videos"]
    p["pose2d"].mkdir(parents=True, exist_ok=True)
    for cam in CAMERAS:
        video = vdir / f"{cam}.mp4"
        if not video.exists():
            raise SystemExit(f"Missing {video}")
        print(f"{cam}: {video}")
        n, found, conf = run_camera(cam, video, p["pose2d"], make_tracker(), CFG["pose2d"])
        print(f"{cam}: {n} frames, person found in {found} ({100 * found / max(n, 1):.1f} %), "
              f"mean keypoint confidence {conf:.2f}")


if __name__ == "__main__":
    main()