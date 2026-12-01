"""
smooth2d.py - Stage 1b: clean and smooth the 2D keypoints of every camera (before synchronisation).

ROLE
    RTMPose detects every frame on its own, so keypoints jitter by a few pixels, jump for a frame
    (spikes) or drop out when unsure. This script cleans that per camera, BEFORE sync2d.py and
    triangulation, so both work on stable tracks. The filter is zero-phase (no time shift), so it
    does not change the synchronisation between cameras.

WHAT IT DOES (per camera, per keypoint, x and y separately)
    1. Keypoints with confidence < min_conf (or no person in the frame) are treated as missing.
    2. Short gaps (<= max_gap_frames) are filled by linear interpolation; longer gaps stay missing
       (written with confidence 0, so triangulation ignores them).
    3. Every uninterrupted run of valid frames: median filter (removes 1-2 frame spikes), then a
       zero-phase Butterworth low-pass (cutoff_hz, order). Runs shorter than 5 frames are left raw.
    4. Writes subjects/<id>/output/1b_smooth2d/:
           <cam>_json/<cam>_000000.json ...   same OpenPose format and frame numbers as 1_pose2d
           <cam>_smooth.mp4                   the ORIGINAL video with the SMOOTHED skeleton drawn on it
           smooth_check.png                   raw vs smoothed curves (LOOK AT THIS)
    Stage 2 (sync2d.py) reads this folder by default (`--raw` there reads 1_pose2d instead).

HOW TO CALL (from posture/)
    python pipeline/smooth2d.py s01
    python pipeline/smooth2d.py s01 --no-video          # skip the overlay videos (faster)
    python pipeline/smooth2d.py s01 --videos raw        # videos live in another folder inside subjects/s01/

OPTIONAL config.toml block (defaults are used when it is missing):
    [smooth2d]
    min_conf        = 0.3     # keypoints below this are missing
    max_gap_frames  = 6       # fill gaps up to this long (6 = 0.1 s at 60 fps)
    median_window   = 5       # spike removal (odd)
    cutoff_hz       = 6.0     # low-pass cutoff; lower = smoother (holds are static), higher keeps fast moves
    order           = 4
    plot_keypoints  = ["RWrist", "LAnkle"]
"""
import argparse
import json
import shutil

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt

from common import CAMERAS, CFG, paths

# HALPE_26 indices (shared with sync2d.py)
KP = {"LShoulder": 5, "RShoulder": 6, "LWrist": 9, "RWrist": 10, "LHip": 11, "RHip": 12,
      "LAnkle": 15, "RAnkle": 16}
DEFAULTS = dict(min_conf=0.3, max_gap_frames=6, median_window=5, cutoff_hz=6.0, order=4,
                plot_keypoints=["RWrist", "LAnkle"])


def load_keypoints(jdir):
    """All frame files of one camera -> (array (n, 26, 3) of x, y, confidence; NaN if nobody found, sorted file list)."""
    files = sorted(jdir.glob("*.json"))
    arr = np.full((len(files), 26, 3), np.nan)
    for i, f in enumerate(files):
        people = json.loads(f.read_text()).get("people", [])
        if people:
            arr[i] = np.array(people[0]["pose_keypoints_2d"], float).reshape(-1, 3)[:26]
    return arr, files


def runs(valid):
    """(start, end) index pairs (end exclusive) of every uninterrupted True run."""
    b = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    return list(zip(b[::2], b[1::2]))


def smooth_track(xy, conf, fs, S):
    """One keypoint over time: xy (n,2), conf (n,) -> (smoothed xy with NaN where missing, conf, stats)."""
    xy, c = xy.copy(), conf.copy()
    ok = np.isfinite(xy).all(1) & np.isfinite(c) & (c >= S["min_conf"]) & ~(xy == 0).all(1)
    n_masked = int((~ok).sum())
    xy[~ok], c[~ok] = np.nan, np.nan
    idx = np.flatnonzero(ok)
    filled = 0
    for g0, g1 in zip(idx[:-1], idx[1:]):                       # fill short gaps between valid frames
        gap = g1 - g0 - 1
        if 0 < gap <= S["max_gap_frames"]:
            t = np.arange(g0 + 1, g1)
            for d in range(2):
                xy[t, d] = np.interp(t, [g0, g1], [xy[g0, d], xy[g1, d]])
            c[t] = 0.5 * (c[g0] + c[g1])
            filled += gap
    use_lp = 0 < S["cutoff_hz"] < fs / 2
    if use_lp:
        b, a = butter(S["order"], S["cutoff_hz"] / (fs / 2))
        padlen = 3 * max(len(a), len(b))
    for r0, r1 in runs(np.isfinite(xy[:, 0])):
        if r1 - r0 < 5:                                          # too short to filter: keep raw
            continue
        for d in range(2):
            seg = median_filter(xy[r0:r1, d], size=S["median_window"], mode="nearest")
            if use_lp and len(seg) > padlen:
                seg = filtfilt(b, a, seg)
            xy[r0:r1, d] = seg
    return xy, c, (n_masked, filled)


def smooth_camera(arr, fs, S):
    """(n, 26, 3) raw -> (n, 26, 3) smoothed (NaN where missing) + totals (masked, filled, still missing)."""
    out = np.full_like(arr, np.nan)
    masked = filled = 0
    for k in range(arr.shape[1]):
        xy, c, (m, f) = smooth_track(arr[:, k, :2], arr[:, k, 2], fs, S)
        out[:, k, :2], out[:, k, 2] = xy, c
        masked, filled = masked + m, filled + f
    return out, masked, filled, int(np.isnan(out[:, :, 0]).sum())


def overlay_video(video, sm, out_path, fps, scale, thr, draw):
    """Draw the smoothed skeleton (sm: (n,26,3), frame i = video frame i) on the original video."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (int(w * scale), int(h * scale)))
    for i in range(len(sm)):
        ok, img = cap.read()
        if not ok:
            break
        draw(img, np.nan_to_num(sm[i, :, :2]), np.nan_to_num(sm[i, :, 2]), thr)
        cv2.putText(img, f"frame {i}  {i / fps:.2f} s", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        writer.write(cv2.resize(img, None, fx=scale, fy=scale))
    cap.release()
    writer.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject", help="subject id = folder name in subjects/")
    ap.add_argument("--no-video", action="store_true", help="do not write the overlay videos")
    ap.add_argument("--videos", default=None, help="video folder inside subjects/<id>/ (default: as in pose2d.py)")
    a = ap.parse_args()

    from pose2d import draw, write_json                         # same writer / skeleton drawing as stage 1 (heavy module: imported here)
    S = {**DEFAULTS, **CFG.get("smooth2d", {})}
    fs = CFG["project"]["fps"]
    p = paths(a.subject)
    src = p["pose2d"]
    out = p.get("smooth", src.parent / "1b_smooth2d")
    out.mkdir(parents=True, exist_ok=True)
    vdir = p["subject"] / a.videos if a.videos else p["videos"]
    P2D = CFG["pose2d"]

    fig, axes = plt.subplots(len(CAMERAS), len(S["plot_keypoints"]), figsize=(12, 3 * len(CAMERAS)), squeeze=False)
    for r, cam in enumerate(CAMERAS):
        if not (src / f"{cam}_json").is_dir():
            raise SystemExit(f"Missing {src / (cam + '_json')}: run pose2d.py first")
        raw, files = load_keypoints(src / f"{cam}_json")
        sm, masked, filled, missing = smooth_camera(raw, fs, S)

        d = out / f"{cam}_json"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        for i, f in enumerate(files):                           # same frame numbers as stage 1
            kpt, sc = np.nan_to_num(sm[i, :, :2]), np.nan_to_num(sm[i, :, 2])
            write_json(d / f.name, kpt if sc.any() else None, sc)

        if not a.no_video:
            video = vdir / f"{cam}.mp4"
            if not video.exists():
                raise SystemExit(f"Missing {video} (use --videos <folder> or --no-video)")
            overlay_video(video, sm, out / f"{cam}_smooth.mp4", fs, P2D.get("video_scale", 0.5),
                          P2D.get("draw_min_conf", 0.3), draw)

        tot = raw.shape[0] * raw.shape[1]
        jit_k = [KP[n] for n in S["plot_keypoints"]]
        jitter = lambda x: float(np.nanmedian(np.abs(np.diff(x[:, jit_k, :2], 2, axis=0))))   # median 2nd difference (px), plotted keypoints
        print(f"{cam}: {len(files)} frames | low-conf/missing {100 * masked / tot:.1f} % | gaps filled {filled} | "
              f"still missing {100 * missing / tot:.1f} % | frame-to-frame jitter {jitter(raw):.2f} -> {jitter(sm):.2f} px")
        for c_, name in enumerate(S["plot_keypoints"]):
            t = np.arange(min(len(files), int(20 * fs))) / fs
            n = len(t)
            axes[r, c_].plot(t, raw[:n, KP[name], 1], color="0.7", label="raw")
            axes[r, c_].plot(t, sm[:n, KP[name], 1], color="C3", lw=1, label="smoothed")
            axes[r, c_].set_title(f"{cam}: {name} y (px)")
            axes[r, c_].invert_yaxis()
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(out / "smooth_check.png", dpi=100)
    print(f"Wrote {out}  (<cam>_json/, " + ("" if a.no_video else "<cam>_smooth.mp4, ") + "smooth_check.png)")


if __name__ == "__main__":
    main()