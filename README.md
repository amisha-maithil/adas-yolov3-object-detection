# Object Detection for ADAS using YOLOv3

Real-time road-object detection and risk scoring pipeline for an Advanced
Driver-Assistance System (ADAS) perception stack. Detects and classifies
**vehicles, pedestrians, and traffic signs/signals** using YOLOv3, then
feeds each detection through a criticality-scoring module that produces the
prioritized object list a downstream collision-warning / decision module
would consume.

Two parallel implementations are provided:

| | Purpose |
|---|---|
| **C++11** (`src/`, `include/`) | Deployable pipeline — statically-typed, no external deps beyond OpenCV, built with CMake. This is the target you'd cross-compile for an embedded/automotive target. |
| **Python** (`python/`) | Rapid-prototyping / tuning counterpart — same model, same math, used by the threshold-sweep and evaluation tooling in `scripts/`. |

Both share the same `config/adas_config.yaml` and produce identical
detection + risk-scoring behavior, so thresholds tuned in Python transfer
directly to the C++ build.

---

## Why this exists

A perception stack for ADAS doesn't stop at "here's a bounding box." The
useful output is: *which of these objects actually matters for the current
driving decision, right now.* This project covers that full slice:

1. **Detect** — YOLOv3 inference via OpenCV's DNN module, decoding raw
   Darknet output tensors and running non-max suppression.
2. **Filter** — restrict the 80 COCO classes down to the subset relevant to
   road-object perception (cars, trucks, buses, motorbikes, bicycles,
   pedestrians, traffic lights, stop signs).
3. **Assess risk** — assign each detection a lane zone (ego-lane / adjacent
   / peripheral), a proximity bucket (near / mid / far, using bounding-box
   height as a monocular distance proxy), and a combined 0–1 criticality
   score.
4. **Select** — surface the objects that cross the CRITICAL threshold as the
   short-list a downstream forward-collision-warning or braking-assist
   module would act on.
5. **Validate** — a threshold-tuning sweep (precision/recall/F1 vs.
   confidence & NMS thresholds) and a scenario-based regression check
   against labeled test images.

---

## Architecture

```
                    ┌─────────────────┐
   video/image  ───▶│  Detector        │  YOLOv3 forward pass (OpenCV DNN)
                    │  (Darknet model) │  + confidence filter + NMS
                    └────────┬─────────┘
                             │ List<Detection>
                             ▼
                    ┌─────────────────┐
                    │  RiskAssessor    │  zone + proximity + class-weighted
                    │                  │  criticality score
                    └────────┬─────────┘
                             │ List<RiskAssessedObject>
                 ┌───────────┼────────────┐
                 ▼           ▼            ▼
           annotated    CSV log      selectCritical()
             frame     (offline        → downstream object
                        analysis)        selection list
```

- `include/Detector.hpp` / `src/Detector.cpp` — Darknet model loading,
  blob preprocessing, output-tensor decoding, confidence filtering, NMS.
- `include/RiskAssessment.hpp` / `src/RiskAssessment.cpp` — pure, stateless
  scoring logic (no OpenCV DNN dependency, easy to unit test in isolation).
- `include/Utils.hpp` / `src/Utils.cpp` — a dependency-free flat-YAML reader
  (so the C++ build needs nothing beyond OpenCV + a C++11 compiler), drawing
  helpers, CSV logger.
- `src/main.cpp` — CLI pipeline: video/webcam/image in, annotated output +
  CSV log out.
- `python/` — line-for-line equivalent of the above in Python, used by the
  tuning/evaluation scripts.

---

## Repository layout

```
adas-yolov3-object-detection/
├── CMakeLists.txt
├── README.md
├── config/
│   ├── adas_config.yaml        # all tunable thresholds/weights
│   └── coco.names              # COCO class list (80 classes)
├── include/                    # C++ headers
│   ├── Detector.hpp
│   ├── RiskAssessment.hpp
│   └── Utils.hpp
├── src/                        # C++ implementation
│   ├── Detector.cpp
│   ├── RiskAssessment.cpp
│   ├── Utils.cpp
│   └── main.cpp
├── python/                     # Python implementation
│   ├── detector.py
│   ├── risk_assessment.py
│   ├── utils.py
│   ├── main.py
│   └── requirements.txt
├── scripts/
│   ├── download_model.sh       # fetches yolov3.cfg / yolov3.weights
│   ├── tune_thresholds.py      # confidence/NMS sweep -> precision/recall/F1
│   └── evaluate.py             # full-pipeline regression check
├── test/
│   ├── test_risk_assessment.cpp   # C++ unit tests (no external framework)
│   ├── test_risk_assessment.py    # Python unit tests (pytest-compatible)
│   └── test_scenarios/            # labeled ground-truth JSON scenarios
├── data/sample_images/         # sample scene images used by the scenarios
├── models/                     # yolov3.cfg + yolov3.weights go here (gitignored)
└── results/                    # CSV logs, annotated output, sweep plots
```

---

## Setup

### 1. Dependencies

**C++:** CMake ≥ 3.10, a C++11 compiler, OpenCV ≥ 4.2 (built with the `dnn`
module — the standard Ubuntu/Debian `libopencv-dev` package includes it).

```bash
sudo apt-get install libopencv-dev cmake g++
```

**Python:**

```bash
cd python
pip install -r requirements.txt
```

### 2. Get the model

The pretrained YOLOv3 weights (~237 MB) aren't committed to the repo. Fetch
them once:

```bash
./scripts/download_model.sh
```

This populates `models/yolov3.cfg` and `models/yolov3.weights`. The class
list at `config/coco.names` is already included and is what both the C++
and Python detectors load by default (`config/adas_config.yaml` points at
it).

### 3. Build the C++ pipeline

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

This produces two binaries: `adas_detector` (the pipeline) and `adas_tests`
(unit tests, run via `ctest` or directly).

---

## Usage

### C++

```bash
# Video file
./build/adas_detector --source data/sample_video/drive_clip.mp4

# Webcam
./build/adas_detector --source 0

# Headless, saving annotated output + overriding thresholds
./build/adas_detector --source clip.mp4 --no-display \
    --save-video results/annotated.mp4 --conf 0.5 --nms 0.35
```

### Python

```bash
python3 python/main.py --source data/sample_video/drive_clip.mp4
python3 python/main.py --source 0
python3 python/main.py --source data/sample_images/scene1_near_pedestrian.jpg --no-display
```

Both write a per-frame detection log to `results/detections_log.csv`
(class, confidence, zone, proximity, risk score/level, box) for offline
analysis, and both draw color-coded boxes on the output frame:
**red = CRITICAL, orange = MODERATE, green = LOW**.

---

## Threshold tuning & validation

This is the "tuned detection thresholds and validated outputs against test
scenarios" part of the pipeline, made concrete and runnable.

### Ground-truth scenario format

`test/test_scenarios/*.json` files pair an image with hand-labeled
bounding boxes and (optionally) the alert level the scene *should* produce:

```json
{
  "image": "data/sample_images/scene1_near_pedestrian.jpg",
  "objects": [
    {"class": "person", "box": [590, 300, 130, 380]},
    {"class": "car", "box": [950, 480, 220, 130]}
  ],
  "expected_alert": "CRITICAL"
}
```

Three such scenarios ship with the repo (`scene1_near_pedestrian`,
`scene2_far_traffic`, `scene3_adjacent_truck`), covering a near-ego-lane
pedestrian, a far/peripheral scene, and an adjacent-lane truck. Their
images in `data/sample_images/` are **synthetic placeholders** (flat-color
road/sky background with labeled rectangles standing in for the real
objects) — they exist so the tooling below is runnable end-to-end out of
the box. Swap in real dashcam frames (and re-label the boxes) before
trusting the precision/recall numbers for anything beyond a pipeline smoke
test; a COCO-trained YOLOv3 will not recognize colored rectangles as cars.

### Sweep confidence / NMS thresholds

```bash
python3 scripts/tune_thresholds.py \
    --scenarios test/test_scenarios \
    --conf-range 0.25 0.75 0.05 \
    --nms-range 0.30 0.60 0.10
```

This runs the detector at every (confidence, NMS) combination in the sweep,
matches detections to ground truth via IoU ≥ 0.5, and reports
precision/recall/F1 per combination to `results/threshold_sweep.csv` (plus
a plot at `results/threshold_sweep.png` if matplotlib is installed). The
defaults in `config/adas_config.yaml` (`confidence_threshold: 0.45`,
`nms_threshold: 0.40`) are the values this sweep methodology is meant to
select — rerun it whenever the camera, model, or target scenario mix
changes.

### Full-pipeline regression check

```bash
python3 scripts/evaluate.py --scenarios test/test_scenarios
```

Runs detection **and** risk-assessment end to end for each scenario and
compares the resulting alert level (`NONE` / `LOW` / `MODERATE` /
`CRITICAL`) against `expected_alert`, printing a pass/fail summary. This is
the check to run after any change to the model, thresholds, or scoring
weights before calling the pipeline "still correct."

### Unit tests

The risk-scoring logic (zone classification, proximity bucketing,
class/zone/distance-weighted scoring, critical-object selection) is unit
tested independently of the neural network in both languages:

```bash
# C++
cd build && ctest --output-on-failure
# or directly:
./adas_tests

# Python
python3 -m pytest test/test_risk_assessment.py -v
# or directly:
python3 test/test_risk_assessment.py
```

---

## Risk / criticality scoring methodology

Without stereo or LiDAR depth, distance is estimated monocularly: a
detection's **bounding-box height as a fraction of frame height** is used
as an inverse-distance proxy (closer objects occupy more vertical pixels),
bucketed into NEAR / MID / FAR. Horizontal position (**box center vs. frame
center**) buckets each detection into EGO_LANE / ADJACENT / PERIPHERAL
without requiring a full lane-detection stack.

The final score is a weighted product, scaled by detector confidence so a
low-confidence detection alone can't trigger a CRITICAL alert:

```
risk_score = class_weight × zone_weight × distance_weight × detection_confidence
```

| Factor | Rationale |
|---|---|
| `class_weight` | A pedestrian in the same position as a car is a materially higher-risk object (vulnerable road user weighting: person=1.0, cyclist/motorbike=0.85, vehicles=0.6–0.7, traffic control=0.2). |
| `zone_weight` | An object in the ego lane is directly relevant to path planning; peripheral objects less so. |
| `distance_weight` | Near objects demand a faster response than far ones. |

All weights live in `config/adas_config.yaml` under `risk_assessment:` and
`zones:` — nothing is hard-coded in a way that requires a rebuild to
retune (the C++ side does hard-code the per-class weight table in
`src/main.cpp` to keep the dependency-free YAML reader simple; see the
comment there if you need to change class weights for the C++ build).

---

## Known limitations / next steps

- **Monocular distance proxy**: box-height-based proximity is a coarse
  stand-in for real depth. A production system would fuse this with radar/
  LiDAR range or a stereo depth estimate.
- **No lane detection**: the ego-lane/adjacent/peripheral zones are a
  frame-geometry heuristic, not a real lane-boundary fit. Swapping in an
  actual lane-detection module would meaningfully improve zone accuracy on
  curves and hills.
- **YOLOv3, not YOLOv3-tiny**: full YOLOv3 is accurate but not real-time on
  CPU-only embedded targets; `models/` can be swapped for `yolov3-tiny.cfg`
  / `.weights` (same OpenCV DNN loading path) if inference latency matters
  more than accuracy.
- **Synthetic test images**: as noted above, the three shipped scenarios
  are placeholders for exercising the tuning/evaluation tooling. Replace
  with labeled real-world driving footage before drawing accuracy
  conclusions.
