"""
sync2d.py - Stage 2: frame-exact synchronisation of the cameras from their 2D keypoints.

ROLE
    Your videos are already started together, but not always to the exact frame. The start cue
    (clap / hand raise) makes the wrists move in every camera at the same real instant, so the
    wrist-speed curves of the cameras should line up. This script measures the remaining offset
    (in whole frames) and writes frame-aligned copies of the 2D keypoints for stage 3.

WHAT IT DOES
    1. Loads 1_pose2d/<cam>_json/*.json (stage 1 output).
    2. Cue signal per camera = speed of the wrist keypoints (smoothed, divided by the torso length
       so cameras with different zoom are comparable), looking only at the first `cue_window_s`.
    3. Cross-correlates every camera against the reference camera -> integer lag in frames
       (lag > 0: the event happens LATER in that camera than in the reference). Warns when the cue
       is weak, the correlation is low or two lags are almost equally good.
    4. Start frame per camera = lag - min(lag) (>= 0); every camera is cut to the same length
       n_frames = min(frames - start). Frame j of every camera is then the same instant.
    5. Re-measures the lag on the aligned signals as a check (must be 0).
    6. Writes into subjects/<id>/output/2_sync/:
          <cam>_json/<cam>_000000.json ...   keypoints re-numbered from the common start (stage 3 input)
          sync.json                          lags, start frames, n_frames, fps, confidence (stage 5 uses
                                             start_frame to cut the original videos the same way)
          sync_check.png                     cue signals before / after alignment (LOOK AT THIS)

HOW TO CALL (from posture/)
    python pipeline/sync2d.py s01                      # measure + write 2_sync/
    python pipeline/sync2d.py s01 --check              # measure + plot only, no keypoint files written
    python pipeline/sync2d.py s01 --set iphone=3 elp=-1   # override the lag of a camera by hand (frames)

OPTIONAL config.toml block (defaults are used when it is missing):
    [sync2d]
    reference    = "pixel"      # camera the others are aligned to (default: first camera)
    cue_window_s = 12.0         # search the cue in the first N seconds
    max_lag_s    = 1.0          # largest offset searched (+/-)
    keypoints    = ["LWrist", "RWrist"]
    min_conf     = 0.3          # keypoint confidence needed
    min_corr     = 0.5          # warn if the best correlation is below this
"""
import argparse
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

from common import CAMERAS, CFG, paths

# HALPE_26 indices used here
KP = {"LShoulder": 5, "RShoulder": 6, "LWrist": 9, "RWrist": 10, "LHip": 11, "RHip": 12,
      "LAnkle": 15, "RAnkle": 16}
DEFAULTS = dict(reference=None, cue_window_s=12.0, max_lag_s=1.0, keypoints=["LWrist", "RWrist"],
                min_conf=0.3, min_corr=0.5)


def load_keypoints(jdir):
    """All frame files of one camera -> (array (n, 26, 3) of x, y, confidence; NaN if nobody found, sorted file list)."""
    files = sorted(jdir.glob("*.json"))
    arr = np.full((len(files), 26, 3), np.nan)
    for i, f in enumerate(files):
        people = json.loads(f.read_text()).get("people", [])
        if people:
            arr[i] = np.array(people[0]["pose_keypoints_2d"], float).reshape(-1, 3)[:26]
    return arr, files


def fill(xy):
    """Linear interpolation over NaN gaps (columns independent); all-NaN -> zeros (no motion)."""
    xy = xy.copy()
    t = np.arange(len(xy))
    for c in range(xy.shape[1]):
        ok = np.isfinite(xy[:, c])
        xy[:, c] = np.interp(t, t[ok], xy[ok, c]) if ok.sum() >= 2 else 0.0
    return xy


def torso_length(arr, thr):
    """Median shoulder-mid to hip-mid distance in pixels (scale of this camera); 1 if unusable."""
    s = 0.5 * (arr[:, KP["LShoulder"], :2] + arr[:, KP["RShoulder"], :2])
    h = 0.5 * (arr[:, KP["LHip"], :2] + arr[:, KP["RHip"], :2])
    d = np.linalg.norm(s - h, axis=1)
    return float(np.nanmedian(d)) if np.isfinite(d).any() else 1.0


def cue_signal(arr, names, thr):
    """Motion of the cue keypoints per frame: summed smoothed speed / torso length (unitless)."""
    sig = np.zeros(len(arr))
    for n in names:
        xy = arr[:, KP[n], :2].copy()
        xy[arr[:, KP[n], 2] < thr] = np.nan
        xy = fill(xy)
        if len(xy) >= 9:
            xy = savgol_filter(xy, 7, 2, axis=0)
        sig += np.hypot(*np.gradient(xy, axis=0).T)
    return sig / torso_length(arr, thr)


def pearson(a, b):
    """Correlation of two equal-length vectors (0 if one is constant)."""
    if len(a) < 5 or a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def best_lag(ref, sig, max_lag):
    """Lag L (frames) maximising corr(ref[i], sig[i+L]). Returns (L, best corr, runner-up corr away from the best)."""
    n = min(len(ref), len(sig))
    lags = np.arange(-max_lag, max_lag + 1)
    corr = np.array([pearson(ref[:n - L], sig[L:n]) if L >= 0 else pearson(ref[-L:n], sig[:n + L]) for L in lags])
    k = int(np.argmax(corr))
    rest = corr[np.abs(lags - lags[k]) > 3]
    return int(lags[k]), float(corr[k]), float(rest.max()) if len(rest) else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject", help="subject id = folder name in subjects/")
    ap.add_argument("--check", action="store_true", help="only measure + plot, do not write keypoint files")
    ap.add_argument("--set", nargs="*", default=[], metavar="CAM=LAG", help="manual lag in frames, e.g. iphone=3")
    a = ap.parse_args()

    S = {**DEFAULTS, **CFG.get("sync2d", {})}
    fps = CFG["project"]["fps"]
    p = paths(a.subject)
    src = p["pose2d"]
    out = p.get("sync", src.parent / "2_sync")
    ref = S["reference"] or CAMERAS[0]
    manual = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.set}
    win, max_lag = int(S["cue_window_s"] * fps), int(S["max_lag_s"] * fps)

    # --- 1. keypoints + cue signal per camera
    kp, files, sig = {}, {}, {}
    for cam in CAMERAS:
        if not (src / f"{cam}_json").is_dir():
            raise SystemExit(f"Missing {src / (cam + '_json')}: run pose2d.py first")
        kp[cam], files[cam] = load_keypoints(src / f"{cam}_json")
        sig[cam] = cue_signal(kp[cam], S["keypoints"], S["min_conf"])
        print(f"{cam}: {len(files[cam])} frames, person found in {100 * np.isfinite(kp[cam][:, 0, 0]).mean():.1f} %")

    # --- 2. lag of every camera vs the reference
    lag, rows = {ref: 0}, []
    for cam in CAMERAS:
        if cam == ref:
            continue
        L, c1, c2 = best_lag(sig[ref][:win], sig[cam][:win], max_lag)
        warn = []
        if c1 < S["min_corr"]:
            warn.append(f"low correlation {c1:.2f}")
        if c2 > 0.9 * c1:
            warn.append(f"ambiguous: second-best {c2:.2f}")
        if cam in manual:
            L, warn = manual[cam], ["manual override"]
        lag[cam] = L
        rows.append((cam, L, c1, "; ".join(warn)))
    for cam in CAMERAS:                                   # is the cue visible at all?
        s = sig[cam][:win]
        amp = s.max() / (np.median(s) + 1e-6)
        if amp < 5:
            print(f"  WARNING {cam}: no clear cue in the first {S['cue_window_s']:.0f} s (peak/median = {amp:.1f})")

    # --- 3. start frames and common length
    m = min(lag.values())
    start = {c: lag[c] - m for c in CAMERAS}
    n = min(len(files[c]) - start[c] for c in CAMERAS)
    print(f"\nreference = {ref}")
    for cam, L, c1, w in rows:
        print(f"  {cam:8s} lag {L:+3d} frames ({1000 * L / fps:+.0f} ms)  corr {c1:.2f}  {w}")
    print(f"start frames {start}  ->  {n} common frames ({n / fps:.1f} s)")

    # --- 4. outputs: plot, sync.json, aligned keypoint files
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    w = min(win, n)
    for cam in CAMERAS:
        ax[0].plot(np.arange(win) / fps, sig[cam][:win], label=f"{cam} (lag {lag[cam]:+d})")
        ax[1].plot(np.arange(w) / fps, sig[cam][start[cam]:start[cam] + w], label=cam)
    ax[0].set_title("cue signal BEFORE alignment (wrist speed / torso length)")
    ax[1].set_title("AFTER alignment: the cue peaks must coincide")
    ax[1].set_xlabel("time (s)")
    for x in ax:
        x.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "sync_check.png", dpi=110)
    plt.close(fig)
    # check: re-measure the lag on the ALIGNED signals; must be 0 (a non-zero value means the alignment failed)
    resid = {c: best_lag(sig[ref][start[ref]:start[ref] + w], sig[c][start[c]:start[c] + w], 5)[0]
             for c in CAMERAS if c != ref}
    print(f"residual lag after alignment (frames): {resid}  (must be 0)")

    (out / "sync.json").write_text(json.dumps({
        "reference": ref, "fps": fps, "n_frames": n, "lag_frames": lag, "start_frame": start,
        "correlation": {c: cc for c, _, cc, _ in rows}, "residual_lag_after": resid,
        "manual": manual}, indent=2))

    if a.check:
        print(f"--check: no keypoint files written. Plot: {out / 'sync_check.png'}")
        return
    for cam in CAMERAS:
        d = out / f"{cam}_json"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        for j in range(n):
            shutil.copy(files[cam][start[cam] + j], d / f"{cam}_{j:06d}.json")
    print(f"Wrote {out}  (sync.json, sync_check.png, <cam>_json/ with {n} frames each)")


if __name__ == "__main__":
    main()