# landmarks — face key points for Point-of-Gaze

Detects the face with MediaPipe, extracts the key points (iris centers, nose tip, four
eye corners), checks that the frame is usable, draws the points, and writes clean
per-frame data for the next pipeline stage. Gaze mapping and head pose (solvePnP) are
**not** done here.

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The FaceLandmarker model must be at `models/face_landmarker.task` (3.7 MB, from
`https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task`).

**API choice:** MediaPipe 1.2.3 no longer ships the legacy `mp.solutions.face_mesh`, so this
uses the **FaceLandmarker task** (478 points including the iris; no `refine_landmarks` flag needed).

## Commands (run from the repo root)

| What | Command |
|---|---|
| Unit tests | `.venv\Scripts\python -m pytest landmarks/tests -q` |
| Video file | `.venv\Scripts\python -m landmarks.process_video --input clip.mp4 --out-csv outputs/landmarks/clip.csv --out-video outputs/landmarks/clip_annotated.mp4` |
| Webcam | `.venv\Scripts\python -m landmarks.process_video --input 0 --show` |
| MPIIFaceGaze eval | `.venv\Scripts\python -m landmarks.eval_mpiifacegaze --data-root C:\path\to\MPIIFaceGaze --haar-dir C:\path\to\haarcascades` |

Add `--max-per-participant 200` to the eval for a quick run on a fixed random subset
(seed 0). OpenCV 5 no longer bundles the Haar XML files, so `--haar-dir` must point to a
folder containing `haarcascade_frontalface_default.xml` and `haarcascade_eye.xml`; omit
it to skip the Haar comparison.

## Conventions

- **Left/right are from the subject's point of view.** In an un-mirrored camera frame the
  subject's right eye is on the image's left. Do not flip (selfie-mirror) frames before
  processing, or left and right will swap.
- Pixel coordinates, origin top-left, x right, y down. A point is `(x, y)`; missing = `None`.
- Key-point indices (checked against MediaPipe's `FaceLandmarksConnections`, whose LEFT is
  the subject's left):

  | Point | Index |
  |---|---|
  | nose tip | 1 |
  | right iris center | 468 |
  | left iris center | 473 |
  | right eye outer / inner corner | 33 / 133 |
  | left eye inner / outer corner | 362 / 263 |

- **Tilt angle** (`tilt_angle`): degrees of the right-iris → left-iris line in image
  coordinates. 0 = level; **positive = the subject's left eye is lower in the image** (face
  looks rotated clockwise on screen). Range (-180, 180].
- **Face selection** (`select_face`): if a face was tracked in the previous frame, keep the
  face whose bounding box has the highest IoU with it (IoU must be > 0); otherwise (or if
  nothing overlaps) pick the face whose box center is closest to the image center.

## Validity (`check_validity`)

Checked in this order; the first failure becomes `reason`:

| reason | meaning |
|---|---|
| `no_face` | no face found |
| `missing:<point>` | a key point is None / NaN |
| `out_of_image:<point>` | a key point is outside the image |
| `iris_outside_corners:<side>` | the iris is not between its eye corners: along the corner-to-corner axis it must lie between the corners (± `IRIS_AXIS_MARGIN_FRAC` = 0 × eye width), and it may be at most `IRIS_PERP_MAX_FRAC` = 0.5 × eye width off that axis |
| `head_turned:eye_width` | the narrower eye (corner to corner) is less than `EYE_WIDTH_RATIO_MIN` = 0.6 × the wider one: head turned away (≈ 20–25° yaw) or one eye covered. 99.9 % of MPIIFaceGaze annotations are ≥ 0.71 |
| `head_turned:nose` | the nose tip, projected onto the eye line, is more than `NOSE_OFFSET_MAX_FRAC` = 0.3 × the eye-center distance from the midpoint of the inner corners (≈ 30° yaw; not calibrated on data) |
| `eye_covered:<side>` | only when the grayscale frame is passed (`gray=`, done by the live scripts): mean brightness of the iris disk / rest of the eye band > `EYE_CONTRAST_MAX` = 0.9, i.e. no dark iris visible (hand over the eye, or eye closed). On 3000 MPIIFaceGaze eyes: 3 % of open eyes exceed 0.9 (upper bound: iris assumed at the corner midpoint), 96.5 % of eyes covered with a cheek patch do. Eyes narrower than 12 px are not checked |
| `jump:<point>` | a point moved more than `JUMP_THRESHOLD_FRAC` = 0.25 × inter-iris distance since the previous frame |

Limitation: MediaPipe still places the iris between the corners when the eyes are
closed, so this check catches occlusion/mis-fits but **not reliably closed eyes**.
An eye-aspect-ratio check on the eyelid landmarks would be needed for that.

## Video processing (`process_video.py`)

MediaPipe detection runs on the first frame, then every `DETECT_EVERY_N` = 10 frames.
In between, the 7 key points are tracked with `cv2.calcOpticalFlowPyrLK` (21×21 window,
3 pyramid levels) and the face box is shifted by their median motion. Detection is re-run
immediately when LK reports a lost point (status flag), when the forward-backward error of
any point exceeds `LK_MAX_FB_ERROR_FRAC` = 0.05 × inter-iris distance (drift), when the
tracked points fail `check_validity`, or after any invalid frame.

CSV columns, one row per frame: `frame, timestamp_s, face_found, box_x0, box_y0, box_x1,
box_y1, right_iris_x, right_iris_y, left_iris_x, left_iris_y, nose_tip_x, nose_tip_y,
right_eye_outer_x/y, right_eye_inner_x/y, left_eye_inner_x/y, left_eye_outer_x/y,
tilt_deg, valid, reason, source` where `source` is `detect`, `track` or `none`.
`timestamp_s` is frame index / FPS for files and wall-clock seconds for a webcam.

## Live demos on Linux (`live_landmarks_vm.py`, `live_gaze_vm.py`)

Run from the repo root on a Linux desktop (e.g. the Ubuntu VMware VM with the webcam
connected via VM > Removable Devices). Both find the first `/dev/videoN` that delivers frames.

| What | Command |
|---|---|
| Key points + status bar | `python -m landmarks.live_landmarks_vm` (q quit, m mirror, d detect, s snapshot) |
| Point of gaze | `python -m landmarks.live_gaze_vm` (SPACE/c calibrate, v validate, p preview, q quit) |
| Reuse a calibration | `python -m landmarks.live_gaze_vm --calib outputs/landmarks/gaze_calibration.json` |
| Measured run | `python -m landmarks.live_gaze_vm --screen-cm 34.5 --distance-cm 60 --label baseline --log-frames` |
| Summary by condition | `python -m landmarks.gaze_report` → `gaze_summary.csv` |

**Gaze method** (`gaze.py`): per eye, the iris center is expressed relative to its two
corners: `h` = position along the corner-to-corner axis (0 = image-left corner, 1 =
image-right corner), `v` = signed offset from that axis / eye width (positive = lower);
both eyes are averaged. A 9-point calibration (3×3 grid at 10/50/90 % of the screen)
records the median (h, v) per dot over ~1.5 s of valid frames, and a **linear** map
`X, Y = a0 + a1·h + a2·v` is fitted by least squares (`--model-order 2` adds hv, h², v²;
with only 9 noisy points the quadratic overfits and extrapolates badly at the edges).
MediaPipe runs on every frame (`--detect-every 1`, no LK tracking of the iris). Live
estimates go through a 5-frame running median, then an EMA (α = 0.25), and are drawn as a big red dot (`--dot-color blue`, `--dot-radius`);
a grey ring means the current frame is not usable.

**Gaze metrics.** Validation (`v`) shows 9 dots not used in the fit (`VALID_GRID`) and
appends one row per dot to `gaze_validation.csv`, computed from the raw (unsmoothed)
estimates collected while the user looks at the dot:

| metric | definition |
|---|---|
| accuracy | distance from the median estimate to the dot (px, % of screen diagonal, degrees) |
| precision RMS | root-mean-square distance between successive estimates (jitter) |
| precision SD | sqrt(var x + var y) of the estimates |
| data loss | share of frames in the collection window without a usable estimate |

Degrees need `--screen-cm` (visible width of the full-screen window) and `--distance-cm`
(eye to screen): `deg = atan(px / px_per_cm / distance_cm)`. Use `--label` to name the test
condition (e.g. `baseline`, `lamp_off`, `glasses`, `far_80cm`, `head_moved`), then
`gaze_report.py` groups all runs by label. `--log-frames` writes `gaze_frames.csv` (fps,
validity and reason, h, v, gaze per frame); the report prints its fps, usable-frame share
and invalid reasons.
**Limitation:** h, v measure the eye-in-head angle only, so the head must stay where it
was during calibration; moving it shifts the estimate (recalibrate with `c`).

## MPIIFaceGaze evaluation (`eval_mpiifacegaze.py`)

Annotation file `pXX/pXX.txt`: 28 space-separated fields per image. Fields 4–15 are six
(x, y) landmarks; the readme does not give their order. The script assumes
right-eye outer, right-eye inner, left-eye inner, left-eye outer, right mouth, left mouth
(subject's view) and **verifies** it first: on 300 random images, each MediaPipe corner
must be nearest to its assumed slot in ≥ 95 % of images, else the script stops
(`order_check.csv`).

The annotated corners come from MPI's automatic landmark detector, not from human
labelling, so "error" is the disagreement between two detectors.

Sizes: native resolution, then each image downscaled (INTER_AREA) so its annotated eye
width (mean corner-to-corner distance of both eyes) is about 40, 30, 20 and 10 px. Images
whose native eye width is already below a target are not upscaled (`scale_capped`).

Outputs in `outputs/landmarks/`:

| File | Contents |
|---|---|
| `order_check.csv` | corner-order agreement |
| `per_image.csv` | one row per image × size: detected, valid, reason, per-corner error |
| `summary_by_size.csv` | detection / valid rates; corner error mean & median in original px, in the px of the image MediaPipe saw, and normalized by the annotated inter-eye distance; Haar rates |
| `per_participant.csv` | the same per participant and size |
| `invalid_reasons.csv` | count of each reason per size |
| `haar_comparison.csv` | Haar face and face + 2 eyes rates vs MediaPipe detection rate |
| `samples/*.jpg` | ~20 crops: MediaPipe points (green valid / red invalid, corners blue) and annotated corners (yellow crosses); downscaled cases are shown enlarged with nearest-neighbour |

"Detected" = a face was found and every key point lies inside the image.
