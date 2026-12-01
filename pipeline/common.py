"""
common.py - shared helpers for the posture pipeline stages (config, subject folders, skeleton).

ROLE
    Imported by pose2d.py, sync2d.py, triangulate.py, metrics.py, render.py, run.py so that the
    config loading, folder names and HALPE_26 skeleton are defined in ONE place.

USE
    from common import CFG, CAMERAS, paths, HALPE26, HALPE26_EDGES
    p = paths("s01")   # p["videos"], p["pose2d"], p["sync"], p["pose3d"], p["metrics"], p["overlay"]
"""
import tomllib
from pathlib import Path
import os
import site


def add_gpu_dll_dirs():
    """Make pip-installed NVIDIA DLLs (CUDA runtime, cuDNN in site-packages/nvidia/**) visible to
    onnxruntime. Runs when common is imported, i.e. before any model is loaded. Returns the folders added."""
    dirs = sorted({str(p.parent) for root in site.getsitepackages()
                   for p in Path(root, "nvidia").glob("**/*.dll")})
    for d in dirs:
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
    return dirs


GPU_DLL_DIRS = add_gpu_dll_dirs()

ROOT = Path(__file__).resolve().parents[1]                                  # posture/
CFG = tomllib.loads((Path(__file__).parent / "config.toml").read_text(encoding="utf-8"))
CAMERAS = CFG["project"]["cameras"]                                         # alphabetical = Calib_scene.toml order

STAGES = {"pose2d": "1_pose2d", "sync": "2_sync", "pose3d": "3_pose3d",
          "metrics": "4_metrics", "overlay": "5_overlay"}

# HALPE_26 keypoint order (index = column in the keypoint arrays)
HALPE26 = ["Nose", "LEye", "REye", "LEar", "REar", "LShoulder", "RShoulder", "LElbow", "RElbow",
           "LWrist", "RWrist", "LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle", "Head", "Neck",
           "Hip", "LBigToe", "RBigToe", "LSmallToe", "RSmallToe", "LHeel", "RHeel"]
_EDGES = [("Nose", "LEye"), ("Nose", "REye"), ("LEye", "LEar"), ("REye", "REar"), ("Head", "Neck"),
          ("Neck", "LShoulder"), ("Neck", "RShoulder"), ("LShoulder", "LElbow"), ("LElbow", "LWrist"),
          ("RShoulder", "RElbow"), ("RElbow", "RWrist"), ("Neck", "Hip"), ("Hip", "LHip"), ("Hip", "RHip"),
          ("LHip", "LKnee"), ("LKnee", "LAnkle"), ("RHip", "RKnee"), ("RKnee", "RAnkle"),
          ("LAnkle", "LHeel"), ("LAnkle", "LBigToe"), ("LAnkle", "LSmallToe"),
          ("RAnkle", "RHeel"), ("RAnkle", "RBigToe"), ("RAnkle", "RSmallToe")]
HALPE26_EDGES = [(HALPE26.index(a), HALPE26.index(b)) for a, b in _EDGES]   # skeleton lines (index pairs)


def paths(subject):
    """Folders of one subject (subjects/<id>/...): videos, labels, and one output folder per stage."""
    s = ROOT / "subjects" / subject
    p = {"subject": s, "videos": s / CFG["pose2d"]["videos_dir"], "labels": s / "labels.csv"}
    for key, name in STAGES.items():
        p[key] = s / "output" / name
    return p