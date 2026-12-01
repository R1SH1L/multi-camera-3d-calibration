"""
extrinsic.py - CHAIN extrinsic calibration (ChArUco) -> Pose2Sim Calib_scene.toml

IDEA
    The board does NOT have to be visible to all cameras at once. Any two cameras that see the
    board in the same numbered position are linked by a fixed relative pose. Those links form a
    graph (the "chain"); the world frame is propagated from the anchor camera along the most
    reliable path to every other camera.

        pixel --(pos 1,2,3)--> iphone --(pos 6,7)--> elp

FOLDER STRUCTURE (minimal)
    posture/calibration/
        calib_config.toml        board, cameras, paths.data_dir
        intrinsic.py             stage 1a (BoardDetector, load_config, load_intrinsics)
        extrinsic.py             stage 1b (this file)
        intrinsics/<cam>.json    written by intrinsic.py
        extrinsics/              written here: extrinsics.json + debug/*.jpg
        Calib_scene.toml         written here (read by the pipeline)
        data/
            <cam>/extrinsic/1/img.jpg  2/img.jpg ...   (or 1.jpg 2.jpg ...)

    Same NUMBER in two cameras = same board position (board STILL while both photos are taken).
    A number may be photographed by only 2 cameras; it only needs to link neighbours in the chain.

RUN
    python chain_extrinsic.py
    python chain_extrinsic.py --cams iphone pixel --ref pixel
    Options: --max-rms 1.5 --max-deg 2 --max-cm 3 --data <dir> --intr <dir> --out <file> --outdir <dir>

CHECK (extrinsics/extrinsics.json)
    * mean_board_reproj_px ~< 1
    * per camera: chain_path, pairs_used/dropped, rot_spread_deg < ~1, trans_spread_m < ~0.02
    * triangulation_check per link: scale 0.99-1.01, dist_err_mm_mean < ~2
    * loops: only if the graph has cycles; chained vs direct pose should agree (a few cm / deg)
    * Error ACCUMULATES along the chain: the longer the path, the less accurate the far camera.
"""
import argparse
import glob
import heapq
import json
import os
import re
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from intrinsic import BoardDetector, load_config, load_intrinsics


# ----------------------------------------------------------------------------- geometry helpers
def to_T(rvec, tvec):
    """rvec/tvec -> 4x4 transform (source frame -> camera)."""
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def inv(T):
    return np.linalg.inv(T)


def centre(T):
    """Camera centre in world coordinates."""
    return -T[:3, :3].T @ T[:3, 3]


def pose_diff(A, B):
    """(rotation deg, translation cm) between two 4x4 transforms."""
    D = A @ inv(B)
    return float(np.degrees(Rot.from_matrix(D[:3, :3]).magnitude())), float(np.linalg.norm(D[:3, 3]) * 100)


# ----------------------------------------------------------------------------- photos -> board poses
def collect_photos(folder):
    """{number: image path}. Entries are numbered sub-folders (first image used) or files like 1.jpg."""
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
    """Detect board -> (T board->camera, rms px, n corners, {corner id: (x, y)}) or None."""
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
    for p in c2d:
        cv2.circle(img, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
    cv2.drawFrameAxes(img, K, dist, rvec, tvec, 0.1, 4)
    os.makedirs(dbg_dir, exist_ok=True)
    cv2.imwrite(os.path.join(dbg_dir, f"{tag}_{cam}.jpg"), img)
    print(f"  {tag}/{cam}: {len(ids):2d} corners, RMS {rms:.2f} px")
    if rms > max_rms:
        print(f"  [X] {tag}/{cam}: RMS above {max_rms} px, pose rejected")
        return None
    return T, rms, len(ids), {int(i): p for i, p in zip(ids.ravel(), c2d)}


# ----------------------------------------------------------------------------- chain: links
def average_link(a, b, poses, max_deg, max_cm):
    """Relative pose T_ab (camera a frame -> camera b frame) averaged over shared board positions.
    Each shared position s gives T_b(s) @ inv(T_a(s)) because the board is still within s.
    The worst position is dropped while it disagrees by more than max_deg / max_cm (keeps >= 3).
    Returns (T_ab, used tags, dropped tags, max rot spread deg, max trans spread cm) or None."""
    tags = [s for s, P in poses.items() if a in P and b in P]
    if not tags:
        return None
    est = [poses[s][b][0] @ inv(poses[s][a][0]) for s in tags]
    dropped = []
    while True:
        R = Rot.from_matrix([e[:3, :3] for e in est])
        Rm = R.mean()
        t = np.array([e[:3, 3] for e in est])
        dr = np.degrees((R * Rm.inv()).magnitude())
        dt = np.linalg.norm(t - t.mean(axis=0), axis=1) * 100
        print(f"  {a}->{b}: " + ", ".join(f"{s} {x:.1f} deg/{d:.1f} cm" for s, x, d in zip(tags, dr, dt)))
        bad = int(np.argmax(dr / max_deg + dt / max_cm))
        if len(est) < 3 or (dr[bad] <= max_deg and dt[bad] <= max_cm):
            break
        print(f"  {a}->{b}: dropping {tags[bad]}")
        dropped.append(tags[bad])
        del est[bad], tags[bad]
    T = np.eye(4)
    T[:3, :3] = Rm.as_matrix()
    T[:3, 3] = t.mean(axis=0)
    return T, list(tags), dropped, float(dr.max()), float(dt.max())


def best_paths(cams, links, ref, max_deg, max_cm):
    """Dijkstra from the anchor. Link cost is low when many positions agree well:
    cost = (1 + rot_spread/max_deg + trans_spread/max_cm) / n_positions_used.
    Returns {cam: parent} (anchor has parent None)."""
    cost = {}
    for (a, b), L in links.items():
        cost[(a, b)] = cost[(b, a)] = (1 + L["ang"] / max_deg + L["tr"] / max_cm) / len(L["used"])
    dist_, parent, heap = {ref: 0.0}, {ref: None}, [(0.0, ref)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist_.get(u, 1e18):
            continue
        for v in cams:
            if (u, v) in cost and d + cost[(u, v)] < dist_.get(v, 1e18):
                dist_[v], parent[v] = d + cost[(u, v)], u
                heapq.heappush(heap, (dist_[v], v))
    return parent


def path_to(c, parent):
    p = [c]
    while parent[p[-1]] is not None:
        p.append(parent[p[-1]])
    return p[::-1]


# ----------------------------------------------------------------------------- accuracy check
def triangulation_check(a, b, poses, T_cam, intr, det):
    """For one link: per shared position triangulate the board corners with the FINAL calibration
    and compare all corner-to-corner distances with the real board geometry."""
    out = {}
    cal = {k: (intr[k]["K"], intr[k]["dist"], cv2.Rodrigues(T_cam[k][:3, :3])[0], T_cam[k][:3, 3]) for k in (a, b)}
    for s, P in poses.items():
        if a not in P or b not in P:
            continue
        pa, pb = P[a][3], P[b][3]
        ids = sorted(set(pa) & set(pb))
        if len(ids) < 10:
            continue
        x = {a: np.array([pa[i] for i in ids]), b: np.array([pb[i] for i in ids])}
        n = {k: cv2.undistortPoints(x[k].reshape(-1, 1, 2), cal[k][0], cal[k][1]).reshape(-1, 2) for k in (a, b)}
        X = cv2.triangulatePoints(T_cam[a][:3], T_cam[b][:3], n[a].T, n[b].T)
        X = (X[:3] / X[3]).T
        rep = np.mean([np.sqrt(np.mean(np.sum(
            (cv2.projectPoints(X, cal[k][2], cal[k][3], cal[k][0], cal[k][1])[0].reshape(-1, 2) - x[k]) ** 2,
            axis=1))) for k in (a, b)])
        i, j = np.triu_indices(len(ids), 1)
        true = np.linalg.norm(det.xyz[ids][i] - det.xyz[ids][j], axis=1)
        meas = np.linalg.norm(X[i] - X[j], axis=1)
        err = np.abs(meas - true) * 1000
        out[int(s.split("_")[1])] = dict(corners=len(ids), reproj_px=round(float(rep), 3),
                                         scale=round(float(np.median(meas / true)), 4),
                                         dist_err_mm_mean=round(float(err.mean()), 2),
                                         dist_err_mm_max=round(float(err.max()), 2))
        print(f"  check {a}-{b} {s}: reproj {rep:.2f} px, scale {np.median(meas / true):.4f}, "
              f"dist error mean {err.mean():.1f} mm, max {err.max():.1f} mm")
    return out


# ----------------------------------------------------------------------------- output
def write_toml(path, cams, T_cam, intr):
    fl = lambda v: "[" + ", ".join(repr(float(x)) for x in np.ravel(v)) + "]"
    lines = []
    for c in cams:
        rvec = cv2.Rodrigues(T_cam[c][:3, :3])[0].ravel()
        lines += [f"[{c}]", f'name = "{c}"',
                  f"size = [ {float(intr[c]['size'][0])}, {float(intr[c]['size'][1])},]",
                  "matrix = [ " + ", ".join(fl(r) for r in intr[c]["K"]) + ",]",
                  "distortions = " + fl(intr[c]["dist"]),
                  "rotation = " + fl(rvec), "translation = " + fl(T_cam[c][:3, 3]),
                  "fisheye = false", ""]
    lines += ["[metadata]", "adjusted = false", "error = 0.0", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


# ----------------------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config()
    ex = cfg.get("extrinsics", {})               # defaults come from calib_config.toml [extrinsics]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cams", nargs="+", default=None, help="cameras to use (default: all in calib_config.toml)")
    ap.add_argument("--ref", default=ex.get("anchor_camera", "pixel"), help="anchor camera (world frame)")
    ap.add_argument("--world", default=str(ex.get("reference_frame", "auto")),
                    help='board position that defines the world: "auto" or a number')
    ap.add_argument("--max-rms", type=float, default=ex.get("max_reproj_px", 1.5), help="reject board poses above this RMS (px)")
    ap.add_argument("--max-deg", type=float, default=ex.get("outlier_rot_deg", 2.0), help="drop a position disagreeing more (deg)")
    ap.add_argument("--max-cm", type=float, default=ex.get("outlier_trans_m", 0.03) * 100, help="drop a position disagreeing more (cm)")
    ap.add_argument("--data", default=None, help="override paths.data_dir")
    ap.add_argument("--outdir", default=os.path.join(here, cfg["paths"].get("extrinsics_dir", "extrinsics")))
    ap.add_argument("--intr", default=os.path.join(here, cfg["paths"].get("intrinsics_dir", "intrinsics")))
    ap.add_argument("--out", default=os.path.join(here, cfg["paths"].get("output_file", "Calib_scene.toml")))
    a = ap.parse_args()

    data_dir = a.data or os.path.join(here, cfg["paths"]["data_dir"])
    det = BoardDetector(cfg)
    cams = sorted(a.cams or [c["name"] for c in cfg["cameras"]])   # Pose2Sim expects alphabetical order
    ref = a.ref if a.ref in cams else cams[0]
    b = cfg["board"]
    print(f"Board {b['squares_x']}x{b['squares_y']}, square {b['square_length_m']*1000:.1f} mm "
          f"(sets the metric scale). Anchor camera: {ref}")

    # 1) photos {number: {cam: path}}
    photos = {}
    for c in cams:
        for key, path in collect_photos(os.path.join(data_dir, c, "extrinsic")).items():
            photos.setdefault(key, {})[c] = path
    if not photos:
        raise FileNotFoundError(f"No extrinsic photos in {data_dir}/<cam>/extrinsic")
    os.makedirs(a.outdir, exist_ok=True)

    # 2) intrinsics
    intr = {}
    for c in cams:
        photo = next(P[c] for P in photos.values() if c in P)
        h, w = cv2.imread(photo).shape[:2]
        K, dist = load_intrinsics(os.path.join(a.intr, f"{c}.json"), w, h)
        intr[c] = dict(K=K, dist=dist, size=[w, h])

    # 3) board pose per position and camera
    dbg = os.path.join(a.outdir, "debug")
    poses = {}                                   # "pos_N" -> {cam: (T, rms, n, corners)}
    for key in sorted(photos, key=lambda k: (len(k), k)):
        tag = f"pos_{key}"
        print(f"\n{tag}  (cameras: {', '.join(sorted(photos[key]))})")
        poses[tag] = {}
        for c in sorted(photos[key]):
            r = pose_from_photo(photos[key][c], c, intr[c]["K"], intr[c]["dist"], det, a.max_rms, dbg, tag)
            if r:
                poses[tag][c] = r

    # 4) links between every camera pair that shares at least one position
    print("\nLinks (camera pairs sharing board positions):")
    links = {}
    for c1, c2 in combinations(cams, 2):
        res = average_link(c1, c2, poses, a.max_deg, a.max_cm)
        if res:
            T, used, dropped, ang, tr = res
            links[(c1, c2)] = dict(T=T, used=used, dropped=dropped, ang=ang, tr=tr)
            print(f"  {c1}<->{c2}: {len(used)} position(s), spread {ang:.2f} deg / {tr:.1f} cm")

    # 5) chain: best path from the anchor to every camera
    parent = best_paths(cams, links, ref, a.max_deg, a.max_cm)
    missing = [c for c in cams if c not in parent]
    if missing:
        print(f"\n[!] No chain from {ref} to {missing} (no shared board position). They are left out.")
    chain_cams = [c for c in cams if c in parent]
    if len(chain_cams) < 2:
        raise RuntimeError("Anchor is not linked to any other camera. Photograph the board in a position "
                           "seen by the anchor and at least one other camera.")

    # world frame = board of the anchor's best (lowest RMS) pose, preferring positions shared with a neighbour
    linked = {s for L in links.values() for s in L["used"]}
    cand = [s for s in poses if ref in poses[s] and s in linked] or [s for s in poses if ref in poses[s]]
    world = min(cand, key=lambda s: poses[s][ref][1])
    if a.world.isdigit() and f"pos_{int(a.world)}" in poses and ref in poses[f"pos_{int(a.world)}"]:
        world = f"pos_{int(a.world)}"
    elif a.world != "auto":
        print(f"[!] reference_frame {a.world} not usable (anchor does not see it) -> using auto")
    print(f"\nWorld frame = board of '{world}' as seen by {ref}")
    T_cam = {ref: poses[world][ref][0]}

    order = sorted((c for c in chain_cams if c != ref), key=lambda c: len(path_to(c, parent)))
    for c in order:                              # parents always come first (shorter path)
        p = parent[c]
        T_pc = links[(p, c)]["T"] if (p, c) in links else inv(links[(c, p)]["T"])
        T_cam[c] = T_pc @ T_cam[p]
        print(f"  chain: {' -> '.join(path_to(c, parent))}")

    # 6) loop check on links not used by the tree (only if the graph has cycles)
    tree = {frozenset((c, parent[c])) for c in order}
    loops = []
    for (c1, c2), L in links.items():
        if frozenset((c1, c2)) in tree or c1 not in T_cam or c2 not in T_cam:
            continue
        deg, cm = pose_diff(T_cam[c2] @ inv(T_cam[c1]), L["T"])
        loops.append(dict(link=[c1, c2], rot_deg=round(deg, 3), trans_cm=round(cm, 2)))
        print(f"  loop {c1}<->{c2}: chained vs direct differ by {deg:.2f} deg / {cm:.1f} cm")

    # 7) accuracy check on every tree link
    print("\nAccuracy check (triangulated board vs real board size):")
    check = {c: triangulation_check(parent[c], c, poses, T_cam, intr, det) for c in order}

    # 8) write outputs
    write_toml(a.out, chain_cams, T_cam, intr)
    num = lambda s: int(s.split("_")[1])
    ctr = {c: centre(T_cam[c]) for c in chain_cams}
    summary = {"anchor": ref, "reference_frame": num(world), "not_linked": missing, "loops": loops, "cameras": {}}
    used = set()
    for c in chain_cams:
        if c == ref:
            summary["cameras"][c] = {"position_m": ctr[c].tolist()}
            continue
        L = links.get((parent[c], c)) or links[(c, parent[c])]
        used |= {(s, k) for s in L["used"] for k in (parent[c], c)}
        summary["cameras"][c] = {
            "chain_path": path_to(c, parent),
            "pairs_used": [num(s) for s in L["used"]],
            "pairs_dropped": [num(s) for s in L["dropped"]],
            "rot_spread_deg": round(L["ang"], 3),
            "trans_spread_m": round(L["tr"] / 100, 4),
            "position_m": ctr[c].tolist(),
            "triangulation_check": check[c]}
    summary["mean_board_reproj_px"] = round(float(np.mean([poses[s][k][1] for s, k in used])), 3) if used else None
    with open(os.path.join(a.outdir, "extrinsics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {a.out}\nWrote {os.path.join(a.outdir, 'extrinsics.json')}")


if __name__ == "__main__":
    main()