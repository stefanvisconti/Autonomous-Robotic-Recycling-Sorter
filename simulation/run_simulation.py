#!/usr/bin/env python3
"""
Run the sorting pipeline against the simulator instead of physical
hardware, and print a step-by-step log of what happened.

Two modes:

  --oracle (default, no trained weights required): uses
    simulation/oracle_perception.py's ground-truth stand-ins for
    classification, depth estimation, and pose estimation, so the full
    simulator + pipeline orchestration can be exercised and sanity-checked
    without needing YOLO/MiDaS/Gen6D weights. The edge-detection grasp path
    (cardboard/paper) still runs the real Canny-based implementation.

  --real (requires trained weights): uses the real, trained-weight-
    dependent perception modules (RecyclableClassifier, DepthEstimator,
    PoseEstimator, KeypointGraspDetector), pointed at whatever checkpoint
    paths are configured in config/settings.py. This is the actual
    intended use case once weights exist — testing real trained weights
    against a simulated robot instead of physical hardware.

Usage:
    python simulation/run_simulation.py --oracle --n-objects 5 --difficulty 2
    python simulation/run_simulation.py --real --weights weights/yolo_recycling.pt
    python simulation/run_simulation.py --oracle --save-gif out/sim_run.gif
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DEFAULT_CONFIG
from simulation.world import SimWorld
from simulation.scenario_generator import generate_scenario
from simulation.sim_robot import SimulatedRobot
from planning.ik_neural_net import NeuralIKModel, generate_training_data


def build_oracle_pipeline(robot, nn_model):
    from simulation.oracle_perception import (
        OracleClassifier, OracleDepthEstimator, OraclePoseEstimator, oracle_grasp_point_fn,
    )
    from pipeline.sorter_pipeline import SortingPipeline

    return SortingPipeline(
        robot=robot,
        nn_ik_model=nn_model,
        classifier=OracleClassifier(robot.world),
        depth_estimator=OracleDepthEstimator(),
        pose_estimator=OraclePoseEstimator(),
        grasp_point_fn=oracle_grasp_point_fn,
    )


def build_real_pipeline(robot, nn_model):
    from pipeline.sorter_pipeline import SortingPipeline

    # Uses the real classifier/depth-estimator/pose-estimator/grasp-point
    # defaults, which require the trained weights referenced in
    # config/settings.py's DetectionConfig/GraspDetectionConfig to exist
    # on disk, plus torch/ultralytics/timm installed.
    return SortingPipeline(robot=robot, nn_ik_model=nn_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--oracle", action="store_true", default=True,
                       help="Use ground-truth perception stand-ins (default; no trained weights needed).")
    mode.add_argument("--real", action="store_true",
                       help="Use the real, trained-weight-dependent perception modules.")

    parser.add_argument("--n-objects", type=int, default=5, help="Number of objects to place in the mixed bin.")
    parser.add_argument("--difficulty", type=int, default=1, choices=[1, 2, 3, 4],
                         help="Scene difficulty (1=separated, 4=heavily occluded), matching report Section 6.1.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for scenario generation.")
    parser.add_argument("--ik-samples", type=int, default=20000,
                         help="Training samples for the IK neural network. Default (20000) was "
                              "validated to converge accurately for every bin slot; noticeably "
                              "smaller values (e.g. a few thousand) can cause a handful of "
                              "harder-to-reach targets to fall back to a much less accurate raw "
                              "network prediction (SolutionSource.NEURAL_NETWORK_FALLBACK) rather "
                              "than a converged numerical solution — see planning/motion_planner.py.")
    parser.add_argument("--max-cycles", type=int, default=20, help="Safety cap on pick/place cycles.")
    parser.add_argument("--save-gif", type=str, default=None,
                         help="If given, save the full run as an animated GIF at this path, "
                              "e.g. out/sim_run.gif.")
    parser.add_argument("--gif-frame-ms", type=int, default=400,
                         help="Per-frame display duration in the saved GIF, in milliseconds.")
    parser.add_argument("--gif-elev", type=float, default=28,
                         help="3D camera elevation angle (degrees) for the saved GIF.")
    parser.add_argument("--gif-azim", type=float, default=-60,
                         help="3D camera azimuth angle (degrees) for the saved GIF.")
    parser.add_argument("--save-frames", type=str, default=None,
                         help="If given, additionally save every rendered frame as a PNG "
                              "sequence to this directory (mainly useful for stepping through "
                              "individual frames while debugging; prefer --save-gif for a "
                              "shareable summary of a run).")
    args = parser.parse_args()

    use_oracle = not args.real

    print(f"Generating scenario: n_objects={args.n_objects}, difficulty={args.difficulty}, seed={args.seed}")
    world = generate_scenario(n_objects=args.n_objects, difficulty=args.difficulty, seed=args.seed)
    print(f"  placed {len(world.sink_objects)} objects:")
    for obj in world.sink_objects:
        print(f"    - {obj.material.value:16s} at ({obj.x_cm:6.1f}, {obj.y_cm:6.1f}) cm, rot={obj.rotation_deg:.0f} deg")

    print("\nTraining IK neural-network initial-guess model...")
    X, Y = generate_training_data(args.ik_samples, DEFAULT_CONFIG.arm, seed=0)
    nn_model = NeuralIKModel(hidden_layer_sizes=(100,))
    nn_model.fit(X, Y)

    record_frames = args.save_gif is not None or args.save_frames is not None
    robot = SimulatedRobot(world, record_frames=record_frames)

    print(f"\nBuilding pipeline in {'ORACLE' if use_oracle else 'REAL-WEIGHTS'} mode...")
    pipeline = build_oracle_pipeline(robot, nn_model) if use_oracle else build_real_pipeline(robot, nn_model)

    # Calibrate against a frame of the *empty* sink (matching realistic
    # deployment practice — calibrate once before objects are placed) so
    # that no sink object can be mistaken for the ArUco marker or reference
    # BLOB. See perception/coordinate_mapping.py and
    # config.settings.CameraConfig.reference_blob_diameter_cm.
    calib_world = SimWorld(sink=world.sink)
    calib_robot = SimulatedRobot(calib_world)
    if not pipeline.calibrate(calib_robot.capture_frame()):
        print("ERROR: calibration failed (could not detect ArUco marker / reference BLOB in the rendered frame).")
        return 1
    print("Calibration succeeded.\n")

    print("Running pick-and-place cycles...")
    results = pipeline.run_until_empty(max_cycles=args.max_cycles)

    n_success = sum(1 for r in results if r.success)
    for i, r in enumerate(results):
        material = r.detection.material.value if r.detection else "-"
        slot = f"{r.target_slot.bin_name}[{r.target_slot.slot_index}]" if r.target_slot else "-"
        status = "OK  " if r.success else "FAIL"
        reason = f" ({r.failure_reason})" if not r.success else ""
        print(f"  [{status}] cycle {i:2d}: material={material:16s} -> slot={slot:16s}{reason}")

    print(f"\n{n_success}/{len(results)} cycles succeeded.")
    print(f"Objects remaining in mixed bin: {len(world.sink_objects)}")
    print(f"Objects placed: {len(world.placed_objects)}")
    for obj in world.placed_objects:
        print(f"    - {obj.material.value:16s} -> ({obj.x_cm:.1f}, {obj.y_cm:.1f}) cm")

    if args.save_gif:
        gif_path = robot.save_gif(
            args.save_gif,
            frame_duration_ms=args.gif_frame_ms,
            elev=args.gif_elev,
            azim=args.gif_azim,
        )
        print(f"\nSaved animated GIF ({len(robot.frames)} frames) to {gif_path}")

    if args.save_frames:
        paths = robot.save_frames(args.save_frames)
        print(f"Saved {len(paths)} frames to {args.save_frames}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
