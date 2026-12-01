# Posture Capture and Camera Calibration

This project contains Python tools for calibrating multiple cameras and processing recorded
videos into 2D body keypoints. The current pipeline includes pose detection, optional 2D
keypoint smoothing, and keypoint-based camera synchronization.

> **Current scope:** 3D triangulation, posture metrics, and report/render stages are not
> implemented as runnable scripts in this repository yet. Although `pipeline/config.toml`
> contains settings reserved for some of those stages, the available pipeline scripts are
> `pose2d.py`, `smooth2d.py`, and `sync2d.py`.

## Features

- Intrinsic camera calibration from ChArUco or checkerboard images.
- Extrinsic camera calibration using either:
  - a board position visible to all cameras (`calibration/extrinsic.py`), or
  - linked camera pairs where the board does not need to be visible to every camera at once
    (`calibration/chain_extrinsic.py`).
- 2D body-keypoint detection using RTMPose with the HALPE_26 skeleton.
- Optional smoothing of detected keypoint tracks.
- Frame-offset estimation and keypoint alignment using a visible movement cue.
- Generated images, videos, and per-frame output data are excluded from Git; supply the
  necessary input data locally.

## Project layout

```text
posture/
├── calibration/
│   ├── intrinsic.py             # Estimate intrinsics for each configured camera
│   ├── extrinsic.py             # Extrinsics when all cameras share a board position
│   ├── chain_extrinsic.py       # Extrinsics through overlapping camera pairs
│   ├── calib_config.toml        # Board, camera, calibration, and path settings
│   ├── Calib_scene.toml         # Pose2Sim camera calibration output/input
│   ├── intrinsics/              # Per-camera intrinsic calibration JSON files
│   ├── extrinsics/              # Extrinsic summary and diagnostics
│   └── chain/                   # Local calibration images (not committed)
├── pipeline/
│   ├── config.toml              # Pipeline camera, video, model, and filter settings
│   ├── common.py                # Shared configuration, paths, and skeleton definition
│   ├── pose2d.py                # Detect 2D poses from each camera video
│   ├── smooth2d.py              # Smooth 2D keypoint tracks
│   ├── sync2d.py                # Estimate camera frame offsets and align keypoints
│   └── check_gpu.py             # GPU/ONNX diagnostic
├── subjects/
│   └── <subject-id>/
│       ├── videos/              # Local input videos, named for their cameras
│       └── output/               # Generated results (not committed)
└── requirements.txt
```

Git does not retain empty directories. Create the required local data folders and add your
own calibration photos and subject videos after cloning the repository.

## Requirements

- Windows, macOS, or Linux.
- Python **3.11 or 3.12** recommended. The pipeline imports Python's `tomllib`, which is
  included with Python 3.11 and later.
- FFmpeg installed separately and available on `PATH` for video tools that use it.
- For GPU pose detection: a supported NVIDIA GPU/driver and a compatible
  `onnxruntime-gpu` installation. GPU runtime compatibility depends on your platform and
  driver setup.

The project uses OpenCV's contrib modules for ChArUco detection, along with NumPy, SciPy,
Matplotlib, Pose2Sim, RTMLib, and ONNX Runtime. Install dependencies in a virtual
environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Do not install `opencv-python` alongside `opencv-contrib-python`; use one OpenCV
distribution in the environment. If you do not have a supported NVIDIA GPU, replace the
GPU ONNX Runtime package with the CPU package and set the device in
`pipeline/config.toml` to `"CPU"`:

```powershell
python -m pip uninstall -y onnxruntime-gpu
python -m pip install onnxruntime
```

## Camera calibration

Calibration commands below are run from the `calibration` directory. Calibration inputs
are local files and are not included in this repository.

### Configure the board and cameras

Edit `calib_config.toml` before calibrating:

- `paths.data_dir` selects the calibration image root. It currently defaults to `chain`.
- `[[cameras]]` defines each camera's name and expected displayed image resolution.
- The target board dimensions and ArUco dictionary must match the board you printed.
- Intrinsic and extrinsic photos must use the orientation and dimensions configured for the
  corresponding camera.

The expected intrinsic image layout is:

```text
calibration/
└── chain/
    ├── elp/
    │   └── intrinsic/
    │       ├── image_01.jpg
    │       └── image_02.jpg
    ├── iphone/
    │   └── intrinsic/
    └── pixel/
        └── intrinsic/
```

Put image files directly in each camera's `intrinsic` folder. ChArUco calibration requires
at least the configured minimum number of valid views (currently 10). Images with a
resolution that does not match the configured camera resolution are skipped.

### Calculate intrinsics

```powershell
cd calibration
python intrinsic.py
```

This processes every camera in `calib_config.toml` and writes
`intrinsics/<camera>.json`. To process one camera or use a different config:

```powershell
python intrinsic.py --cam pixel
python intrinsic.py --config other.toml
```

### Calculate extrinsics

Choose **one** of the following approaches. Both use the intrinsics produced above and
write a Pose2Sim-compatible `Calib_scene.toml`.

#### All cameras see a shared board position

Use `extrinsic.py` when at least one numbered board position is visible to every camera.
The same position number must refer to the same stationary board pose across cameras.

```powershell
python extrinsic.py
```

Extrinsic images belong under `chain/<camera>/extrinsic/`. Each position can be either a
numbered image such as `1.jpg` or a numbered directory containing an image, such as
`1/image.jpg`.

#### Cameras are linked by overlapping pairs

Use `chain_extrinsic.py` when not all cameras can see the board at once, but overlapping pairs
can connect the cameras into one chain. A position number shared by two cameras means the
board was stationary while those photos were taken.

```powershell
python chain_extrinsic.py
python chain_extrinsic.py --cams iphone pixel --ref pixel
```

The camera-pair links must form a connected path from the reference camera to every camera
you want calibrated. Calibration error can accumulate along longer chains.

Both approaches write an extrinsic summary under `extrinsics/` and update
`Calib_scene.toml`. Review the printed reprojection/triangulation diagnostics and the
generated summary before using a calibration. The physical board dimensions set the
metric scale of the resulting camera geometry.

Return to the project root for pipeline commands:

```powershell
cd ..
```

## Processing subject videos

### Configure camera names and frame rate

Edit `pipeline/config.toml`:

- `project.cameras` must list the camera names to process. The checked-in default is
  `["elp"]`, so only ELP is processed until this list is changed.
- The names must match both the video filenames and the camera names in
  `calibration/Calib_scene.toml`.
- `project.fps` should match the recorded videos.
- `pose2d.videos_dir` selects the input video folder within each subject directory.
- `pose2sim.device` should be `"CUDA"` for the configured GPU runtime or `"CPU"` when
  using CPU ONNX Runtime.

The expected video layout is:

```text
subjects/
└── s01/
    └── videos/
        ├── elp.mp4
        ├── iphone.mp4
        └── pixel.mp4
```

Video names must be `<camera-name>.mp4`. The subject ID passed on the command line is the
folder name under `subjects/`.

### Step 1: detect 2D poses

```powershell
python pipeline/pose2d.py s01
```

The first run may download RTMPose model files and therefore needs internet access. This
stage writes:

```text
subjects/s01/output/1_pose2d/
├── <camera>_json/       # One OpenPose-format JSON file per video frame
└── <camera>_2d.mp4       # Video with the detected skeleton overlaid
```

If videos are stored in another folder inside `subjects/s01`, pass that folder name:

```powershell
python pipeline/pose2d.py s01 --videos raw
```

### Step 1b: optionally smooth 2D poses

```powershell
python pipeline/smooth2d.py s01
```

This stage masks low-confidence points, fills short gaps, removes short spikes with a
median filter, and applies a zero-phase Butterworth filter to sufficiently long valid
tracks. It writes results to `subjects/s01/output/1b_smooth2d/`, including per-frame JSON,
a `smooth_check.png` plot, and (unless disabled) skeleton overlay videos.

Useful options:

```powershell
python pipeline/smooth2d.py s01 --no-video
python pipeline/smooth2d.py s01 --videos raw
```

Filter defaults are defined in `smooth2d.py`. An optional `[smooth2d]` section in
`pipeline/config.toml` can override them.

### Step 2: estimate camera offsets

The videos should contain a clear, simultaneous movement cue near their starts, such as a
clap or hand raise. The synchronization script compares wrist-motion signals and estimates
integer frame offsets.

```powershell
python pipeline/sync2d.py s01
```

This writes aligned keypoint JSON files, `sync.json`, and `sync_check.png` under
`subjects/s01/output/2_sync/`. Check the synchronization plot and the reported residual
lag; the residual should be zero for aligned cameras.

Options:

```powershell
python pipeline/sync2d.py s01 --check
python pipeline/sync2d.py s01 --set iphone=3 elp=-1
```

`--check` measures and plots without writing aligned keypoint files. `--set` manually
overrides camera offsets in frames. At present, `sync2d.py` reads keypoints from
`1_pose2d` directly; it does not automatically use the smoothed files from `1b_smooth2d`.

## Configuration and generated files

- `calibration/calib_config.toml` controls calibration inputs and solving parameters.
- `pipeline/config.toml` controls cameras, frame rate, model settings, and output options.
- `calibration/Calib_scene.toml` contains camera parameters consumed by the Pose2Sim
  configuration.
- Pipeline results are written under `subjects/<subject-id>/output/`.
- The root `.gitignore` excludes virtual environments, Python caches, common image/video
  file types, and subject output folders. Input media and generated outputs therefore need
  to remain local or be shared separately.

## Troubleshooting

- **A video is missing:** confirm `subjects/<id>/<videos_dir>/<camera>.mp4` exists and that
  its name matches `project.cameras`.
- **A calibration image is skipped:** check the configured resolution, image orientation,
  board visibility, and board dimensions.
- **Not enough valid intrinsic views:** add clear, sharp images with the board at varied
  positions and orientations; ensure at least the configured number pass detection.
- **Extrinsic calibration cannot connect cameras:** for `extrinsic.py`, make the board
  visible to all cameras at a shared numbered position. For `chain_extrinsic.py`, ensure
  overlapping camera-pair positions form one connected chain.
- **Weak or ambiguous synchronization:** make the cue visible near the beginning of every
  camera video, inspect `sync_check.png`, and use `--set` only when the offset is known.
- **GPU execution fails:** verify the NVIDIA driver and ONNX Runtime GPU compatibility, or
  switch to the CPU runtime and set `device = "CPU"`.
- **Large videos or images are absent after cloning:** this is expected. Add the data
  locally in the folder layouts above; Git ignores these media files.
