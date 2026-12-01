"""
extrinsic.py - camera poses (R, t) from a ChArUco board + merge into Pose2Sim Calib_scene.toml.

ROLE
    Stage 1b. Run AFTER intrinsic.py has produced intrinsics/<cam>.json for every camera.
    This is the only place that writes Calib_scene.toml; the pipeline just reads it.
    Board size, dictionary and detection settings come from calib_config.toml (via intrinsic.py).

INPUT LAYOUT  (read in place, nothing is copied)
    <data_dir>/
        pixel/extrinsic/   1/ (image)   2/ (image)   3/ ...      <- numbered folders OR 1.jpg 2.jpg 3.jpg
        iphone/extrinsic/  1/ (image)   2/ (image)   3/ ...
        elp/extrinsic/     1/ (image)   2/ (image)   3/ ...
    data_dir is configured in calib_config.toml [paths]; --data can override it.
    Entries with the SAME NUMBER in the cameras = one board position (board STILL while the photos
    of one number are taken). The board must be visible to ALL used cameras in at least one number.

WHAT IT DOES
    1. Detects the ChArUco board in every photo, solvePnP -> board->camera pose + reprojection error.
       Poses with RMS > --max-rms are rejected.
    2. World frame = board frame of the best set (lowest error, all cameras detected).
    3. Other sets only contribute the fixed RELATIVE pose between cameras (board may have moved).
       The worst set is dropped while it disagrees by more than --max-deg / --max-cm (keeps >= 3
       sets if available), then the rest are averaged.
    4. Accuracy check: for every position seen by a camera and the anchor, the board corners are
       triangulated with the final calibration and their distances are compared with the real
       board geometry (scale should be ~1.000, distance error a few mm).
    5. Writes extrinsics/extrinsics.json (everything needed to judge the result), extrinsics/debug/*.jpg
       and Calib_scene.toml (cameras in ALPHABETICAL order = the order Pose2Sim expects).

HOW TO CALL (from posture/calibration)
    python extrinsic.py                       (all cameras in calib_config.toml)
    python extrinsic.py --cams iphone pixel   (2 cameras only, ignore elp)
    Optional: --ref pixel --max-rms 1.5 --max-deg 2 --max-cm 3 --data <folder> --intr <folder> --out <file>

OUTPUT CHECKS (all in extrinsics/extrinsics.json)
    * mean_board_reproj_px ~< 1
    * pairs_used / pairs_dropped / pairs_missing per camera; rot_spread_deg < ~1, trans_spread_m < ~0.02
    * triangulation_check: scale 0.99-1.01, dist_err_mm_mean < ~2
    * position_m: plausible camera positions in metres
"""
import argparse
import glob
import json
import os
import re

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from intrinsic import BoardDetector, load_config, load_intrinsics


def to_T(rvec, tvec):
    """rvec/tvec -> 4x4 transform (board/world -> camera)."""
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def centre(T):
    """Camera centre in world coordinates."""
    return -T[:3, :3].T @ T[:3, 3]


def collect_photos(folder):
    """{number: image path} for one camera's extrinsic folder. Each entry is a numbered
    sub-folder (first image inside is used) or an image file named by its number (1.jpg)."""
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        if os.path.isdir(p):
            imgs = sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(exts))
            path = imgs[0] if imgs else None
        else:
            path = p if p.lower().endswith(exts) else None
        m = re.search(r"\d+", os.path.splitext(os.path.basename(p))[0])
        if path and m:
            out[str(int(m.group()))] = path
    return out


def pose_from_photo(path, cam, K, dist, det, max_rms, dbg_dir, tag):
    """Detect the board in one photo -> (T 4x4, rms px, n corners, {corner id: (x, y)}) or None."""
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, info = det.detect(gray)
    if ids is None or len(ids) < 6:
        print(f"  [X] {tag}/{cam}: board not found ({info})")
        return None
    obj = det.xyz[ids.ravel()].astype(np.float64)
    c2d = corners.reshape(-1, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, c2d, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - c2d) ** 2, axis=1))))
    T = to_T(rvec, tvec)
    # debug overlay: detected corners + board axes
    for p in c2d:
        cv2.circle(img, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
    cv2.drawFrameAxes(img, K, dist, rvec, tvec, 0.1, 4)
    os.makedirs(dbg_dir, exist_ok=True)
    cv2.imwrite(os.path.join(dbg_dir, f"{tag}_{cam}.jpg"), img)
    print(f"  {tag}/{cam}: {len(ids):2d} corners, RMS {rms:.2f} px, "
          f"distance to board {np.linalg.norm(centre(T)):.2f} m")
    if rms > max_rms:
        print(f"  [X] {tag}/{cam}: RMS above {max_rms} px, pose rejected")
        return None
    return T, rms, len(ids), {int(i): p for i, p in zip(ids.ravel(), c2d)}


def average_camera(c, poses, ref, T_ref, max_deg, max_cm):
    """Camera c's pose in the world frame, averaged over board positions.
    Drops the worst position while it disagrees by more than max_deg / max_cm (keeps >= 3).
    Returns (4x4 T, tags used, tags dropped, max rot error deg, max trans error cm)."""
    tags = [s for s, P in poses.items() if c in P and ref in P]
    est = [poses[s][c][0] @ np.linalg.inv(poses[s][ref][0]) @ T_ref for s in tags]
    dropped = []
    while True:
        R = Rot.from_matrix([e[:3, :3] for e in est])
        Rm = R.mean()
        t = np.array([e[:3, 3] for e in est])
        dr = np.degrees((R * Rm.inv()).magnitude())              # rotation error per set (deg)
        dt = np.linalg.norm(t - t.mean(axis=0), axis=1) * 100    # translation error per set (cm)
        print(f"  {c}: " + ", ".join(f"{s} {a:.1f} deg/{d:.1f} cm" for s, a, d in zip(tags, dr, dt)))
        bad = int(np.argmax(dr / max_deg + dt / max_cm))         # worst set
        if len(est) < 3 or (dr[bad] <= max_deg and dt[bad] <= max_cm):
            break
        print(f"  {c}: dropping {tags[bad]}")
        dropped.append(tags[bad])
        del est[bad], tags[bad]
    T = np.eye(4)
    T[:3, :3] = Rm.as_matrix()
    T[:3, 3] = t.mean(axis=0)
    print(f"  {c}: kept {len(est)} set(s), spread rot {dr.max():.2f} deg, trans {dt.max():.1f} cm")
    return T, list(tags), dropped, float(dr.max()), float(dt.max())


def triangulation_check(c, ref, poses, T_cam, intr, det):
    """Accuracy check of camera c vs the anchor: per board position seen by both, triangulate the
    corners with the FINAL calibration and compare all corner-to-corner distances with the real
    board geometry. Returns {position number: {corners, reproj_px, scale, dist_err_mm_mean/max}}."""
    out = {}
    cal = {k: (intr[k]["K"], intr[k]["dist"], cv2.Rodrigues(T_cam[k][:3, :3])[0], T_cam[k][:3, 3]) for k in (ref, c)}
    for s, P in poses.items():
        if c not in P or ref not in P:
            continue
        a, b = P[ref][3], P[c][3]
        ids = sorted(set(a) & set(b))
        if len(ids) < 10:
            continue
        x = {ref: np.array([a[i] for i in ids]), c: np.array([b[i] for i in ids])}
        n = {k: cv2.undistortPoints(x[k].reshape(-1, 1, 2), cal[k][0], cal[k][1]).reshape(-1, 2) for k in (ref, c)}
        X = cv2.triangulatePoints(T_cam[ref][:3], T_cam[c][:3], n[ref].T, n[c].T)
        X = (X[:3] / X[3]).T                                                     # N x 3, metres
        rep = np.mean([np.sqrt(np.mean(np.sum(
            (cv2.projectPoints(X, cal[k][2], cal[k][3], cal[k][0], cal[k][1])[0].reshape(-1, 2) - x[k]) ** 2,
            axis=1))) for k in (ref, c)])
        i, j = np.triu_indices(len(ids), 1)                                      # all corner pairs
        true = np.linalg.norm(det.xyz[ids][i] - det.xyz[ids][j], axis=1)
        meas = np.linalg.norm(X[i] - X[j], axis=1)
        err = np.abs(meas - true) * 1000
        out[int(s.split("_")[1])] = dict(corners=len(ids), reproj_px=round(float(rep), 3),
                                         scale=round(float(np.median(meas / true)), 4),
                                         dist_err_mm_mean=round(float(err.mean()), 2),
                                         dist_err_mm_max=round(float(err.max()), 2))
        print(f"  check {c} pos_{s.split('_')[1]}: reproj {rep:.2f} px, scale {np.median(meas / true):.4f}, "
              f"dist error mean {err.mean():.1f} mm, max {err.max():.1f} mm")
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cams", nargs="+", default=None,
                    help="camera names (default: all [[cameras]] names in calib_config.toml)")
    ap.add_argument("--ref", default="pixel", help="reference/anchor camera (defines the world frame)")
    ap.add_argument("--max-rms", type=float, default=1.5, help="reject board poses with RMS above this (px)")
    ap.add_argument("--max-deg", type=float, default=2.0, help="drop a set whose rotation disagrees more (deg)")
    ap.add_argument("--max-cm", type=float, default=3.0, help="drop a set whose translation disagrees more (cm)")
    ap.add_argument("--data", default=None, help="override paths.data_dir from calib_config.toml")
    ap.add_argument("--outdir", default=os.path.join(here, "extrinsics"), help="debug images + extrinsics.json")
    ap.add_argument("--intr", default=os.path.join(here, "intrinsics"))
    ap.add_argument("--out", default=os.path.join(here, "Calib_scene.toml"))
    a = ap.parse_args()

    cfg = load_config()
    data_dir = a.data or os.path.join(here, cfg["paths"]["data_dir"])
    det = BoardDetector(cfg)
    names = a.cams or [c["name"] for c in cfg["cameras"]]
    cams = sorted(names)                        # Pose2Sim pairs cameras with videos in alphabetical order
    b = cfg["board"]
    print(f"Board {b['squares_x']}x{b['squares_y']}, square {b['square_length_m']*1000:.1f} mm, "
          f"marker {b['marker_length_m']*1000:.1f} mm (this sets the metric scale of everything)")

    # --- photos: {number: {cam: path}}, matched by folder / file number across cameras
    photos = {}
    for c in cams:
        for key, path in collect_photos(os.path.join(data_dir, c, "extrinsic")).items():
            photos.setdefault(key, {})[c] = path
    if not photos:
        raise FileNotFoundError(f"No extrinsic photos found in {data_dir}/<cam>/extrinsic")
    os.makedirs(a.outdir, exist_ok=True)

    # --- intrinsics (size taken from the first photo of each camera)
    intr = {}
    for c in cams:
        photo = next(P[c] for P in photos.values() if c in P)
        h, w = cv2.imread(photo).shape[:2]
        K, dist = load_intrinsics(os.path.join(a.intr, f"{c}.json"), w, h)
        intr[c] = dict(K=K, dist=dist, size=[w, h])

    # --- board pose per set and camera
    dbg = os.path.join(a.outdir, "debug")
    poses = {}                                  # set name -> {cam: (T, rms, n, corner points)}
    for key in sorted(photos, key=lambda k: (len(k), k)):
        tag = f"pos_{key}"
        print(f"\n{tag}  (cameras: {', '.join(sorted(photos[key]))})")
        poses[tag] = {}
        for c in cams:
            r = pose_from_photo(photos[key][c], c, intr[c]["K"], intr[c]["dist"], det,
                                a.max_rms, dbg, tag) if c in photos[key] else None
            if r:
                poses[tag][c] = r

    # --- world frame = board in the best set seen by every camera
    full = [s for s in poses if all(c in poses[s] for c in cams)]
    if not full:
        raise RuntimeError("No board position where ALL cameras see the board (with RMS below the limit). "
                           "Retake with the board visible to all cameras.")
    world = min(full, key=lambda s: max(poses[s][c][1] for c in cams))
    ref = a.ref if a.ref in cams else cams[0]
    print(f"\nWorld frame = board of '{world}' (reference camera {ref})")
    T_ref = poses[world][ref][0]

    # --- every set gives an estimate of each camera pose; drop outlier sets, average the rest
    T_cam, info = {}, {}
    for c in cams:
        T, used, dropped, ang, tr = average_camera(c, poses, ref, T_ref, a.max_deg, a.max_cm)
        T_cam[c] = T
        info[c] = dict(used=used, dropped=dropped, ang=ang, tr=tr)

    ctr = {c: centre(T_cam[c]) for c in cams}
    for i, c1 in enumerate(cams):
        for c2 in cams[i + 1:]:
            print(f"  distance {c1}-{c2}: {np.linalg.norm(ctr[c1] - ctr[c2]):.2f} m")

    # --- accuracy check (triangulated board geometry) for every non-anchor camera
    print("\nAccuracy check (triangulated board vs real board size):")
    for c in cams:
        if c != ref:
            info[c]["check"] = triangulation_check(c, ref, poses, T_cam, intr, det)

    # --- write Calib_scene.toml (Pose2Sim format)
    fl = lambda v: "[" + ", ".join(repr(float(x)) for x in np.ravel(v)) + "]"
    lines = []
    for c in cams:
        rvec = cv2.Rodrigues(T_cam[c][:3, :3])[0].ravel()
        K = intr[c]["K"]
        lines += [f"[{c}]", f'name = "{c}"',
                  f"size = [ {float(intr[c]['size'][0])}, {float(intr[c]['size'][1])},]",
                  "matrix = [ " + ", ".join(fl(r) for r in K) + ",]",
                  "distortions = " + fl(intr[c]["dist"]),
                  "rotation = " + fl(rvec), "translation = " + fl(T_cam[c][:3, 3]),
                  "fisheye = false", ""]
    lines += ["[metadata]", "adjusted = false", "error = 0.0", ""]
    with open(a.out, "w") as f:
        f.write("\n".join(lines))

    # --- extrinsics.json: everything needed to judge the calibration
    num = lambda s: int(s.split("_")[1])
    used_pairs = {(s, k) for c in cams if c != ref for s in info[c]["used"] for k in (c, ref)}
    summary = {"anchor": ref, "reference_frame": num(world), "cameras": {}}
    for c in cams:
        if c == ref:
            summary["cameras"][c] = {"position_m": ctr[c].tolist()}
            continue
        both = [s for s, P in poses.items() if c in P and ref in P]
        summary["cameras"][c] = {
            "pairs_used": [num(s) for s in info[c]["used"]],
            "pairs_dropped": [num(s) for s in info[c]["dropped"]],
            "pairs_missing": [num(s) for s in poses if s not in both],   # board not found / RMS too high
            "rot_spread_deg": round(info[c]["ang"], 3),
            "trans_spread_m": round(info[c]["tr"] / 100, 4),
            "position_m": ctr[c].tolist(),
            "triangulation_check": info[c]["check"]}
    summary["mean_board_reproj_px"] = round(float(np.mean([poses[s][k][1] for s, k in used_pairs])), 3) \
        if used_pairs else None
    with open(os.path.join(a.outdir, "extrinsics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {a.out}\nWrote {os.path.join(a.outdir, 'extrinsics.json')}")


if __name__ == "__main__":
    main()