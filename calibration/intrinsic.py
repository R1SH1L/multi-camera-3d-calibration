"""
intrinsic.py - per-camera intrinsic calibration (camera matrix K + distortion).

ROLE
    Stage 1a. Reads calib_config.toml, calibrates every camera listed there from the images in
    data/<cam>/intrinsic/, writes intrinsics/<cam>.json.
    Also exports (reused by extrinsic.py, no duplicated code):
        load_config(), BoardDetector (ChArUco detection with cleaning), load_intrinsics()

WHAT IT DOES (per camera)
    1. Detects the target (ChArUco or checkerboard) in each image. ChArUco detection upsamples,
       drops foreign / duplicate marker IDs, refines corners on the original image and removes
       corners that do not fit one planar board (homography RANSAC).
    2. Rejects images with a tiny corner hull or (optionally) blur.
    3. cv2.calibrateCamera, then drops outlier views and recalibrates.
    4. Saves K, distortion, per-view errors to JSON.

HOW TO CALL (from posture/calibration)
    python intrinsic.py                 # all cameras in calib_config.toml
    python intrinsic.py --cam pixel     # one camera
    python intrinsic.py --config other.toml
"""
import argparse
import glob
import json
import os
from collections import Counter

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(path=None):
    """Read calib_config.toml -> dict (uses tomllib on Python >= 3.11, else the 'toml' package)."""
    path = path or os.path.join(HERE, "calib_config.toml")
    try:
        import tomllib
        with open(path, "rb") as f:
            return tomllib.load(f)
    except ImportError:
        import toml
        return toml.load(path)


def rel(cfg, key):
    """Absolute path of a [paths] entry."""
    return os.path.join(HERE, cfg["paths"][key])


# ------------------------------------------------------------------ ChArUco detection
class BoardDetector:
    """Builds the ChArUco board from [board] and detects it with the [detection] settings.
    Use:  det = BoardDetector(cfg);  corners, ids, info = det.detect(gray)
          det.xyz[ids.ravel()] = 3D board coordinates (metres) of the detected corners."""

    def __init__(self, cfg):
        b, self.d = cfg["board"], cfg["detection"]
        dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b["dictionary"]))
        self.board = cv2.aruco.CharucoBoard((b["squares_x"], b["squares_y"]),
                                            b["square_length_m"], b["marker_length_m"], dic)
        if b.get("legacy_pattern") and hasattr(self.board, "setLegacyPattern"):
            self.board.setLegacyPattern(True)
        self.xyz = self.board.getChessboardCorners()
        self.valid_ids = set(int(i) for i in self.board.getIds().ravel())
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 23, 4
        p.minMarkerPerimeterRate = 0.015                  # default 0.03 would miss small markers
        cp = cv2.aruco.CharucoParameters()
        cp.minMarkers = self.d["charuco_min_markers"]
        self.markers = cv2.aruco.ArucoDetector(dic, p)
        self.charuco = cv2.aruco.CharucoDetector(self.board, charucoParams=cp, detectorParams=p)

    def _clean(self, corners, ids):
        """Keep IDs of this board only; for duplicated IDs keep the largest marker."""
        flat = ids.ravel().astype(int)
        n_foreign = int(sum(i not in self.valid_ids for i in flat))
        best = {}
        for c, i in zip(corners, flat):
            if i not in self.valid_ids:
                continue
            per = cv2.arcLength(c.reshape(-1, 1, 2).astype(np.float32), True)
            if i not in best or (self.d["dedupe_marker_ids"] and per > best[i][0]):
                best[i] = (per, c)
        n_dup = int(sum(c - 1 for c in Counter(i for i in flat if i in self.valid_ids).values() if c > 1))
        keys = sorted(best)
        return tuple(best[k][1] for k in keys), np.array(keys, np.int32).reshape(-1, 1), n_foreign, n_dup

    def detect(self, gray):
        """-> (corners Nx1x2 float32 in ORIGINAL pixels, ids Nx1, info str) or (None, None, reason)."""
        d, s = self.d, self.d["scale"]
        big = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s != 1 else gray
        rc, rid, _ = self.markers.detectMarkers(big)
        if rid is None or len(rid) == 0:
            return None, None, "no markers"
        mc, mid, n_for, n_dup = self._clean(rc, rid)
        info = f"markers {len(mid)}/{len(self.valid_ids)} (foreign {n_for}, dup {n_dup})"
        if len(mid) < 2:
            return None, None, info + ", too few markers"
        try:
            c, ids, _, _ = self.charuco.detectBoard(big, markerCorners=mc, markerIds=mid)
        except Exception:
            c, ids, _, _ = self.charuco.detectBoard(big)
        if ids is None or len(ids) == 0:
            return None, None, info + ", no corners"
        c = (c.astype(np.float32) + 0.5) / s - 0.5                      # back to original pixels
        # sub-pixel refinement on the ORIGINAL image; undo where it drifted
        ref = c.copy()
        cv2.cornerSubPix(gray, ref, (d["subpix_win"],) * 2, (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
        bad = np.linalg.norm((ref - c).reshape(-1, 2), axis=1) > d["max_subpix_shift_px"]
        ref[bad] = c[bad]
        # planarity: all corners must fit ONE board->image homography
        if d["use_homography_filter"] and len(ids) >= 6:
            H, m = cv2.findHomography(self.xyz[ids.ravel(), :2].astype(np.float32), ref.reshape(-1, 2),
                                      cv2.RANSAC, d["homography_thresh_px"])
            if H is not None and m is not None:
                keep = m.ravel().astype(bool)
                info += f", homography removed {int((~keep).sum())}"
                ref, ids = ref[keep], ids[keep]
        if len(ids) < d["min_corners"]:
            return None, None, info + f", only {len(ids)} corners (need {d['min_corners']})"
        return ref, ids, info + f", {len(ids)} corners"


def detect_checkerboard(gray, cols, rows):
    """Inner corners of a plain checkerboard -> Nx1x2 float32 or None."""
    ok, c = cv2.findChessboardCornersSB(gray, (cols, rows), cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        ok, c = cv2.findChessboardCorners(gray, (cols, rows))
        if not ok:
            return None
        c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
    return c.astype(np.float32)


# ------------------------------------------------------------------ calibration helpers
def _calibrate(obj, img, size, cal):
    """One calibrateCamera run with the [calibration] flags."""
    K0 = np.array([[size[0], 0, size[0] / 2], [0, size[0], size[1] / 2], [0, 0, 1]], np.float64)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    if cal["distortion_model"] == "rational":
        flags |= cv2.CALIB_RATIONAL_MODEL
    elif cal["fix_k3"]:
        flags |= cv2.CALIB_FIX_K3
    if cal["fix_tangent"]:
        flags |= cv2.CALIB_ZERO_TANGENT_DIST
    if cal.get("fix_aspect_ratio", False):               # square pixels: fx == fy (stabilises small-board calibrations)
        flags |= cv2.CALIB_FIX_ASPECT_RATIO
    return cv2.calibrateCamera(obj, img, size, K0, None, flags=flags)


def _view_errors(obj, img, rv, tv, K, D):
    """RMS reprojection error (px) per view."""
    out = []
    for o, i, r, t in zip(obj, img, rv, tv):
        p, _ = cv2.projectPoints(o, r, t, K, D)
        out.append(float(np.sqrt(np.mean(np.sum((i.reshape(-1, 2) - p.reshape(-1, 2)) ** 2, axis=1)))))
    return np.array(out)


def load_intrinsics(json_path, img_w, img_h):
    """intrinsics JSON -> (K 3x3, dist [k1,k2,p1,p2]); K rescaled if the image size differs."""
    d = json.load(open(json_path))
    K = np.array(d["camera_matrix"], np.float64).reshape(3, 3)
    dist = np.array(d["dist_coefficients"], np.float64).ravel()
    jw, jh = d["image_resolution"]["width"], d["image_resolution"]["height"]
    if (jw, jh) != (img_w, img_h):
        print(f"  WARNING: {json_path} is for {jw}x{jh}, image is {img_w}x{img_h}: rescaling K")
        K[0, :] *= img_w / jw
        K[1, :] *= img_h / jh
    if np.any(np.abs(dist[4:]) > 1e-9):
        print(f"  WARNING: {json_path} has non-zero distortion terms beyond k1,k2,p1,p2; Pose2Sim drops them. "
              f"Use distortion_model='standard' with fix_k3=true.")
    return K, dist[:4]


def calibrate_camera(cam, cfg, det):
    """Full intrinsic calibration of one camera entry of [[cameras]]; writes intrinsics/<name>.json."""
    name, size = cam["name"], tuple(cam["resolution"])
    d, cal, tgt = cfg["detection"], cfg["calibration"], cfg["intrinsic_target"]
    folder = os.path.join(HERE, cfg["paths"]["data_dir"], name, "intrinsic")
    dbg = os.path.join(rel(cfg, "debug_dir"), f"intrinsic_{name}")
    if d["save_debug_images"]:
        os.makedirs(dbg, exist_ok=True)
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
    files = sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(exts))
    if not files:
        found = sorted(os.listdir(folder))[:10] if os.path.isdir(folder) else "folder does not exist"
        raise FileNotFoundError(f"No images ({', '.join(exts)}) directly inside {folder}\n"
                                f"  folder contents: {found}\n"
                                f"  Put the images straight in this folder (no sub-folders); convert .heic/.dng to .jpg first.")
    print(f"\n=== {name} ({cam.get('label', '')}): {len(files)} images, expecting {size[0]}x{size[1]} ===")

    if tgt["pattern"] == "checkerboard":
        cols, rows = tgt["checkerboard_inner_corners"]
        grid = np.zeros((cols * rows, 3), np.float32)
        grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * tgt["checkerboard_square_m"]

    obj, img, names, why, sizes = [], [], [], Counter(), Counter()
    for f in files:
        base = os.path.basename(f)
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            why["unreadable"] += 1
            continue
        h, w = gray.shape
        if (w, h) != size:
            why["size mismatch"] += 1
            sizes[(w, h)] += 1
            continue
        if tgt["pattern"] == "charuco":
            c, ids, info = det.detect(gray)
            if ids is None:
                print(f"[X] {base}: {info}")
                why["detection"] += 1
                continue
            o, ip = det.board.matchImagePoints(c, ids)
        else:
            c = detect_checkerboard(gray, cols, rows)
            if c is None:
                print(f"[X] {base}: checkerboard not found")
                why["detection"] += 1
                continue
            o, ip, info = grid, c, f"{len(c)} corners"
        pts = ip.reshape(-1, 2)
        # coverage + sharpness checks
        frac = cv2.contourArea(cv2.convexHull(pts)) / float(w * h)
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        crop = gray[max(y0, 0):y1, max(x0, 0):x1]
        sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var()) if crop.size else 0.0
        if frac < d["min_hull_area_frac"]:
            print(f"[X] {base}: corner hull only {frac*100:.2f}% of image")
            why["hull too small"] += 1
            continue
        if d["min_sharpness"] > 0 and sharp < d["min_sharpness"]:
            print(f"[X] {base}: blurry ({sharp:.0f})")
            why["blurry"] += 1
            continue
        obj.append(np.asarray(o, np.float32).reshape(-1, 1, 3))
        img.append(np.asarray(ip, np.float32).reshape(-1, 1, 2))
        names.append(base)
        print(f"[OK] {base}: {info}, hull {frac*100:.1f}%, sharp {sharp:.0f}")
        if d["save_debug_images"]:
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for p in pts:
                cv2.circle(vis, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
            cv2.imwrite(os.path.join(dbg, base), vis)

    if why:
        print("Rejected:", dict(why))
    if sizes:
        (bw, bh), n = sizes.most_common(1)[0]
        print(f"  {sum(sizes.values())} image(s) skipped for size. Most common image size: {bw}x{bh} ({n} images), "
              f"but calib_config.toml says {size[0]}x{size[1]}.\n"
              f"  -> if the POSTURE VIDEOS of this camera are {bw}x{bh}, set resolution = [{bw}, {bh}] for '{name}' "
              f"in calib_config.toml (portrait phone video = 1080x1920).")
    if len(obj) < cal["min_valid_frames"]:
        raise ValueError(f"{name}: only {len(obj)} valid views (need {cal['min_valid_frames']}). "
                         f"Check the debug overlays in {dbg}")

    rms, K, D, rv, tv = _calibrate(obj, img, size, cal)
    errs = _view_errors(obj, img, rv, tv, K, D)
    print(f"Initial RMS {rms:.3f} px over {len(obj)} views")
    for _ in range(cal["max_outlier_passes"]):             # drop views much worse than the rest
        keep = errs <= max(errs.mean() + cal["outlier_sigma"] * errs.std(), cal["outlier_min_factor"] * np.median(errs))
        if keep.all() or keep.sum() < cal["min_valid_frames"]:
            break
        for i in np.where(~keep)[0]:
            print(f"  dropping {names[i]} (err {errs[i]:.2f} px)")
        obj = [x for x, k in zip(obj, keep) if k]
        img = [x for x, k in zip(img, keep) if k]
        names = [x for x, k in zip(names, keep) if k]
        rms, K, D, rv, tv = _calibrate(obj, img, size, cal)
        errs = _view_errors(obj, img, rv, tv, K, D)

    print(f"FINAL RMS {rms:.3f} px, {len(obj)} views, worst view {errs.max():.2f} px")
    print(f"fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f} dist={D.ravel()[:5].round(4).tolist()}")
    if abs(K[0, 2] - size[0] / 2) / size[0] > 0.05 or abs(K[1, 2] - size[1] / 2) / size[1] > 0.05:
        print("  [!] principal point >5% from the centre: add views with the target near the edges / tilted")
    if abs(K[0, 0] - K[1, 1]) / K[0, 0] > 0.02:
        print("  [!] fx and fy differ by >2%")
    if rms > 1.0:
        print("  [!] RMS > 1 px: check target dimensions, sharpness, flatness")

    out = os.path.join(rel(cfg, "intrinsics_dir"), f"{name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"image_resolution": {"width": size[0], "height": size[1]},
               "reprojection_error_rms": float(rms),
               "per_view_errors_px": {n: float(e) for n, e in zip(names, errs)},
               "camera_matrix": K.tolist(), "dist_coefficients": D.ravel().tolist(),
               "distortion_model": cal["distortion_model"], "valid_frames_used": len(names),
               "target": tgt["pattern"]}, open(out, "w"), indent=4)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="default: calib_config.toml")
    ap.add_argument("--cam", help="only this camera name")
    a = ap.parse_args()
    cfg = load_config(a.config)
    det = BoardDetector(cfg) if cfg["intrinsic_target"]["pattern"] == "charuco" else None
    for cam in cfg["cameras"]:
        if a.cam in (None, cam["name"]):
            calibrate_camera(cam, cfg, det)


if __name__ == "__main__":
    main()
