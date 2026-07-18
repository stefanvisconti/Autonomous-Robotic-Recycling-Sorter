# Autonomous Robotic Recycling Sorter — Reference Implementation

This is a reference implementation of the pipeline proposed in *Autonomous
Robotic Recycling Sorter: A Monocular-Vision Approach to AI-Guided Waste
Sorting*. It mirrors the seven-stage pipeline in Figure 2 of the report:

```
classify → rank by accessibility → grasp-point estimation →
6D pose estimation → pixel-to-world mapping → motion planning →
bin placement → (repeat until the mixed bin is empty)
```

## Project layout

```
recycling_sorter/
├── config/
│   └── settings.py            Central configuration (arm geometry, camera,
│                               material classes, bin mapping, grip forces)
├── perception/
│   ├── classification.py      Stage 1 — YOLO-based object detection/classification
│   ├── accessibility.py       Stage 2 — MiDaS depth + accessibility ranking
│   ├── grasp_point.py         Stage 3 — keypoint (bottle/can/jar) + Canny edge
│   │                          (cardboard/paper) grasp-point estimation
│   ├── pose_estimation.py     Stage 4 — Gen6D-style 6-DoF pose estimation
│   └── coordinate_mapping.py  Stage 5 — ArUco + BLOB pixel-to-world mapping
├── planning/
│   ├── kinematics.py          Forward kinematics for the 3-link planar arm
│   ├── ik_numerical.py        Levenberg-Marquardt inverse kinematics
│   ├── ik_neural_net.py       Neural-network IK model (initial-guess generator)
│   └── motion_planner.py      Stage 6 — hybrid IK hierarchy (Figure 54-style)
├── placement/
│   └── bin_placement.py       Stage 7 — rule-based bin/slot assignment
├── pipeline/
│   └── sorter_pipeline.py     Top-level orchestrator wiring all 7 stages together
├── simulation/                 Simulated robot + world (see "Simulation" below) —
│   │                           lets the pipeline run end-to-end without physical hardware
│   ├── objects.py              Simulated recyclable objects + per-class appearance
│   ├── world.py                World state: sink region, objects, arm/gripper state
│   ├── renderer.py             Renders the world into a synthetic overhead camera frame
│   │                           (the flat top-down view the pipeline's perception stack sees)
│   ├── renderer_3d.py          Angled 3D visualization used only for GIF export — not
│   │                           seen by the pipeline itself
│   ├── sim_robot.py            RobotInterface implementation with pick/place physics
│   ├── scenario_generator.py   Randomized mixed-bin scenes (report Section 6.1-style)
│   ├── oracle_perception.py    Ground-truth perception stand-ins (no weights needed)
│   └── run_simulation.py       CLI: run the pipeline against the simulator
├── train/
│   ├── train_ik_model.py      Trains planning/ik_neural_net.py from scratch
│   └── train_classifier.py    Fine-tunes YOLO on the recyclables dataset
├── material_classifier/        Standalone image classification program (see
│                                "Standalone material classifier" below) —
│                                usable independently of everything above
└── tests/                     Unit tests (see "Running tests" below)
```

## Which modules run out-of-the-box vs. require model weights

This repository separates cleanly into two categories:

**Runs immediately, CPU-only, no external weights** (`numpy`, `scipy`,
`opencv-contrib-python` only):
- `planning/kinematics.py`, `planning/ik_numerical.py`, `planning/ik_neural_net.py`,
  `planning/motion_planner.py` — the entire motion-planning stack, including
  training the IK neural network from scratch via `train/train_ik_model.py`.
  The neural-network IK model is a small single-hidden-layer MLP implemented
  in plain NumPy (see the next section) — no scikit-learn, no PyTorch.
- `perception/coordinate_mapping.py` — ArUco marker + BLOB detection.
- `perception/grasp_point.py`'s edge-detection path (`detect_edges`,
  `select_edge_grasp_point`) — used for cardboard/paper.
- `placement/bin_placement.py` — the rule-based placement algorithm.

**Requires pretrained/fine-tuned model weights** (`torch`, `ultralytics`, `timm`,
plus a vendored Gen6D checkout):
- `perception/classification.py` — needs a YOLO checkpoint fine-tuned per
  `train/train_classifier.py` (see Section 5.1 of the report for the
  TACO + ZeroWaste + manually labeled dataset this should be trained on).
- `perception/accessibility.py` — needs `torch.hub.load("intel-isl/MiDaS", ...)`
  to succeed, which requires network access on first run to fetch weights.
- `perception/grasp_point.py`'s keypoint path (`KeypointGraspDetector`) — needs
  a second YOLO checkpoint fine-tuned on manually labeled grasp-keypoint boxes
  (bottle neck, can body, jar rim), mirroring the utensil-neck/mug-handle
  detector in the original dish-sorting system.
- `perception/pose_estimation.py` — needs the Gen6D reference implementation
  vendored under `third_party/gen6d/` (not included in this repository; see
  https://github.com/liuyuan-pal/Gen6D) plus a set of posed reference images
  per material class.

This split is intentional: it lets the mechanically/mathematically "solved"
parts of the system (kinematics, coordinate mapping, rule-based placement)
be fully tested without any GPU or trained weights, while clearly marking
the parts that require a labeled dataset and training run before they can
be evaluated on real objects.

`torch` and `ultralytics` (needed for classification, depth, and pose) are
imported lazily, inside the function or method that actually needs them,
rather than at module scope. This means `import pipeline.sorter_pipeline`
never fails just because one of those libraries is missing or broken in
your environment; the error only surfaces when the corresponding stage
actually runs, with a message pointing at the specific stage responsible.

## Why the IK neural network doesn't use scikit-learn

`planning/ik_neural_net.py` deliberately implements its small feedforward
network (3 inputs, one hidden layer, 3 outputs) in plain NumPy rather than
using `scikit-learn`'s `MLPRegressor`. Scikit-learn pulls in `pandas` as a
transitive dependency, and a `pandas`/`numpy` ABI mismatch is a common
source of environment breakage — particularly in conda environments that
have been partially upgraded — surfacing as:

```
ValueError: numpy.dtype size changed, may indicate binary incompatibility.
Expected 96 from C header, got 88 from PyObject
```

An earlier version of this project deferred the `sklearn` import to inside
`NeuralIKModel.__init__` to avoid crashing on `import`. That helped
`pytest`'s test *collection* step succeed, but any test that actually
*used* `NeuralIKModel` (e.g. anything depending on the `trained_nn_model`
fixture in `tests/test_motion_planner.py`) would still fail with that same
error in an environment where `sklearn` was genuinely broken — deferring an
import doesn't fix a broken dependency, it just postpones when you notice.
Since this network is tiny, removing the scikit-learn dependency entirely
(rather than working around it) was the more robust fix: it trains in well
under a second via a from-scratch Adam optimizer and has no dependency on
`pandas` at all, so this failure mode cannot happen for this project
regardless of the state of your `sklearn`/`pandas` installation.

If you hit the error above from some *other* dependency in your
environment (not from this project — nothing here imports `sklearn` or
`pandas` any more; see `tests/test_import_safety.py`), the standard fix is:

```bash
pip install --upgrade --force-reinstall numpy pandas scikit-learn
```

or, more reliably, use a clean virtual environment instead of a long-lived
conda base environment:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

For the CPU-only subset described above, you only need:
```bash
pip install numpy scipy opencv-contrib-python Pillow pytest
```

## Running tests

```bash
pytest tests/ -v
```

All tests under `tests/` exercise only the CPU-only subset of the codebase
(kinematics, motion planning, coordinate mapping, edge-based grasp points,
accessibility ranking, and bin placement) using synthetic data, so they run
in well under a minute with no GPU and no network access.

## Training the IK neural network

```bash
python train/train_ik_model.py --samples 20000 --hidden 100 --out weights/ik_neural_net.pkl
```

This regenerates the model used as an initial-guess generator in
`planning/motion_planner.py`, following the same "synthesize training data
via forward kinematics, then fit a network to invert it" approach as Duka
(2014) (see Section 5.7 of the report). Training takes well under a minute
on a laptop CPU.

## Fine-tuning the object classifier

Requires a YOLO-format dataset (see Section 5.1 of the report for the
recommended TACO + ZeroWaste + manually labeled combination):

```bash
python train/train_classifier.py --data data/recyclables.yaml --epochs 100
```

## Simulation

Since no physical robot is available for testing, `simulation/` provides a
full stand-in: a rendered overhead camera feed and a simulated 3-link arm
with simple pick/place physics, wired up behind the exact same
`RobotInterface` a physical robot driver would implement
(`capture_frame`, `move_to_joint_angles`, `close_gripper`, `open_gripper`).
Because the interface is identical, **the entire pipeline — including real
trained YOLO/MiDaS/Gen6D weights, once available — runs completely
unmodified against the simulator.** Swapping back to physical hardware
later means changing only which `RobotInterface` implementation gets
passed to `SortingPipeline`, nothing else.

```python
from simulation.world import SimWorld
from simulation.scenario_generator import generate_scenario
from simulation.sim_robot import SimulatedRobot
from pipeline.sorter_pipeline import SortingPipeline

world = generate_scenario(n_objects=5, difficulty=1, seed=0)
robot = SimulatedRobot(world, record_frames=True)

pipeline = SortingPipeline(robot=robot)   # real perception modules — needs trained weights

# Calibrate against an *empty* sink first (matching realistic deployment
# practice — see "A note on calibration" below).
calib_robot = SimulatedRobot(SimWorld(sink=world.sink))
pipeline.calibrate(calib_robot.capture_frame())

results = pipeline.run_until_empty()
robot.save_gif("out/sim_run.gif")   # animated summary of the whole run
```

### Quick CLI demo

```bash
python simulation/run_simulation.py --oracle --n-objects 5 --difficulty 2 --seed 1 --save-gif out/sim_run.gif
```

This produces a single animated GIF showing the arm moving through every
pick-and-place cycle, ending on a held frame of the final state (empty
mixed bin, objects visible in their sorted bins). Pass `--save-frames
out/sim_run` as well if you also want the individual flat top-down frames
(exactly what the pipeline's perception stack saw) as numbered PNGs for
closer inspection.

**The GIF is a 3D visualization, rendered from a separate angled
perspective** (`simulation/renderer_3d.py`, via `matplotlib`) purely for
human viewing — a SCARA-style arm reaching down from an elevated working
plane, open-topped trays for the sink and bins, and objects as extruded
3D shapes (boxes, cylinders). This is entirely independent of what the
pipeline's perception stack actually processes, which is always the flat
top-down camera frame from `simulation/renderer.py` (matching the report's
monocular-overhead-camera design) — nothing about calibration, detection,
or grasp-point estimation changes based on how the GIF looks. Adjust the
viewing angle with `--gif-elev`/`--gif-azim` if you want a different shot.

`--oracle` (the default) uses `simulation/oracle_perception.py`'s
ground-truth stand-ins for classification, depth estimation, and pose
estimation, so the simulator and pipeline orchestration can be exercised
and sanity-checked with **no trained weights required** — the only thing
being validated is the simulator and the classical (non-learned) stages
(coordinate mapping, motion planning, bin placement). The edge-detection
grasp path (cardboard/paper) still runs the real Canny-based
implementation even in oracle mode, since it has no weight dependency.

Once trained weights exist, use `--real` instead to exercise the actual
`RecyclableClassifier` / `DepthEstimator` / `PoseEstimator` /
`KeypointGraspDetector` against the simulator — this is the actual
intended use case referenced in this section's title.

`--difficulty` follows the same 1-4 progression as the report's Section
6.1 test scenarios (1 = well separated, 4 = heavily occluded with random
orientation).

### A note on calibration

Calibrate against a frame of the **empty** sink before objects are placed,
matching realistic deployment practice (see Section 5.6/6.5 of the
report). `perception/coordinate_mapping.py`'s BLOB detector constrains its
search to the expected physical dot size
(`CameraConfig.reference_blob_diameter_cm`) specifically so that a round
object waiting to be sorted (e.g. a glass jar, rendered as a circle)
can't be mistaken for the reference dot — but calibrating against a clean,
object-free frame first remains the correct and most robust practice,
exactly as it would be for a physical camera.

### Known limitation: grasp precision at the edge of the workspace

The simulated gripper only picks up an object if the commanded
end-effector position lands within that object's class-specific grasp
radius (`simulation/objects.py`). Combined with residual inverse-kinematics
error — which is real and expected, not a bug, and is discussed in Section
6.6 of the report — a small fraction of randomly generated object
positions (more common in the harder, more occluded difficulty 3-4
scenarios) will fail to grasp on the first attempt. When this happens, the
pipeline falls through to the next-ranked object in the same cycle
(mirroring the "second registered highest object" fallback described in
Section 6.3.2.1 of the report) rather than getting stuck; `run_until_empty`
also tolerates and continues past these per-object failures, stopping only
when the bin is genuinely empty or `max_cycles` is reached. In stress
testing across 32 randomized scenarios (5 objects each, all four
difficulty levels), 91% of objects were successfully sorted this way.

### RobotInterface contract

`my_robot_driver` (physical or simulated) must implement:

```python
def capture_frame(self) -> np.ndarray: ...
def move_to_joint_angles(self, theta1, theta2, theta3) -> None: ...
def close_gripper(self, max_force_n: float) -> bool:   # True iff an object was actually grasped
    ...
def open_gripper(self) -> None: ...
```

`close_gripper`'s return value matters: the pipeline treats `False` as a
failed pick (e.g. a finger-gap or force sensor reporting nothing was
grasped on physical hardware; proximity-to-object in
`simulation/sim_robot.py`) and falls through to the next candidate object
rather than continuing on with an empty gripper.

## Standalone material classifier

`material_classifier/` is a separate, standalone program: feed it an image
file and it identifies every object in the frame, classifying each as
plastic, metal, glass, or paper_cardboard with a confidence score — usable
completely independently of the rest of this project.

```bash
python material_classifier/classify_image_cli.py --image photo.jpg --output annotated.png
```

Unlike `perception/classification.py` (a YOLO wrapper that needs a
fine-tuned checkpoint that doesn't exist yet), this package's default
backend is a transparent color/texture/shape heuristic classifier that
runs today with no trained weights, no GPU, and no network access — while
still supporting a real YOLO backend via `--backend yolo` once trained
weights exist. See `material_classifier/README.md` for the full design,
the reasoning behind each classification rule, and known limitations.
