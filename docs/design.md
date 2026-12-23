# Design

How the sorter works and why each choice was made. Measured numbers are in [evaluation.md](evaluation.md).

## The task

Track 3 of the Viam x Intel hackathon, *Spot it, sort it*: one 5 minute run on 6 parts chosen by the judges (good, defective, and at least one defect type never seen before), then a 5 minute design explanation. Scoring covered the right destination for each part, whether each part ended up where the system sent it, time from seeing a part to the first arm motion, recovery when a judge moves a part during the run, and the design explanation. Decisions are read from a log with one line per part.

## One pose for everything

Survey and inspection both happen at the home pose, with the wrist camera about 412 mm above the table. The models were trained on frames from that height, so every inspection frame is taken there and there is no separate hover move per part. Before every frame the gripper returns to the same opening, so the jaw tips look the same in every image.

## Finding parts

- Colour segmentation against the white table on a 640×480 frame.
- Depth aligned to colour (`align_color_depth` on the RealSense). A part whose measured top is more than 15 mm above the table is standing; a lower one is lying or a flat round part such as a washer or nut.
- Anything too high, or moving between two frames, is treated as a hand or a held object and ignored.
- Blobs narrower than 5 mm are edges or shadows, not parts.
- Parts touching the image edge, too close to another object, or too big for the gripper are logged but not picked.
- Pixels map to table positions through the camera intrinsics and Viam's frame system (`TransformPose`), plus a measured camera correction of about 18 mm.

## The anomaly model

PatchCore (anomalib) stores features of good parts, taken from a WideResNet-50 backbone pretrained on ImageNet, and scores how far a new part's features are from anything good it has seen. A score near 0 looks like a good part; a score near 1 looks unlike anything good.

- **Training:** Viam's cloud training script `hackathons:anomalib-train`, on our own captures from the station.
- **Input:** a 192×192 px crop around each part, rotated so its long axis is vertical, with neighbouring parts painted out, resized to 256. The same crop code produces training data and run time inputs, so they always match.
- **Why crops, not whole frames:** the first model scored whole frames. It flagged an empty table when the light changed overnight and scored table scuffs as defects. A crop only sees the part.
- **Versions:** crop v2 added 14 photos of good small screws and 5 of defective ones, with flips and rotations, after a live test scored good small screws like defects. Crop v3 added 9 standing parts; it is the version used in the final run, trained on 287 good crops, with 209 defective crops used only for validation and the threshold.

## The decision

1. **Colour check, per part, on the CPU.** Each part is normalised against the white table right around it, so shadows and light changes don't shift its colours. Blue tape or marks, rust, or a strong colour that isn't metal (the random object) means reject.
2. **Lying parts:** a crop score of 0.90 or more means reject; anything lower is good.
3. **Standing parts:** colour only. From above, a standing part shows only its head or tip, and the model still found that unfamiliar after standing examples were added, so it is not allowed to reject a clean standing part.

Two versions were compared on the same labelled parts, scoring only: this one got 5 of 6 right, and the earlier version, which used the crop score for everything, got 3 of 6. Both missed a screw with tape on its head facing away from the camera. The parts and per part scores are in [results/head_to_head](../results/head_to_head).

The decision is written to the log, then the arm starts moving. The log has one line per part: item, decision, confidence, `seen_at` (frame time) and `timestamp` (decision time).

## Device placement

PatchCore runs through OpenVINO, served by the `viam:viam-openvino` module. Measured per inference on the station:

| Device | Mean | p99 |
|---|---|---|
| Intel Arc iGPU, f32 | 22.9 ms | 23.1 ms |
| CPU | 77.6 ms | 119.1 ms |
| NPU | did not compile (`HETERO:NPU,CPU`) | |

- At f16 the GPU returned an anomaly map of all zeros, so the model runs at f32.
- Scoring one part, including the image transfer, takes about 0.1 to 0.2 s.
- The compiled device can be checked live: the diagnostics service answers `{"command": "get_compiled_properties"}` with `execution_devices: ["GPU.0"]`.
- The anomaly service handles one request at a time, so camera viewers that share it are closed during a run.

## Motion and safety

- Picks go through the Viam motion service, with the table, walls and ceiling as obstacles plus a box covering the real claw tips. The tips are 70 mm below the gripper frame, while the arm model said 50 mm, so without that box the planner did not protect the last 20 mm of the jaws.
- Lying parts are gripped across the shaft with the jaw tips 3 mm above the table. Standing parts are gripped 10 mm below the measured top, and never with more than 25 mm of a part between the jaws.
- Drops use recorded box poses, one continuous joint move each way. Joint moves bypass the planner, so every path is first checked against the obstacles with our own forward kinematics of the xArm6.
- The loop refuses to start if teleop is running or the arm is not at home. Any error or Ctrl+C stops the arm.

## Recovery

- **Missed grab:** look again, follow the part if it rolled, retry 1 mm lower up to 3 times, then try again in a second round.
- **Part moved by a judge:** found again by size and colour, and it keeps its single log line.
- **Dropped connection:** reconnect, go home, finish a drop if a part is still held, continue.

## Other lessons from the build

- The table obstacle sat 23 mm below the real table, so the planner would have let the claws into it. Found with depth and fixed.
- Teleop refused low moves because the leader arm's 2.5× scale amplified small downward motions.
- Early pose saves captured the home pose because the arm had been homed first. Joints are now checked after every save.
- A teammate moved the arm between planned moves, so the pose is now read again right before every move.
- The overview camera's USB link dropped now and then.

## Side camera experiment

To look for tape on the sides of parts, the overview camera was calibrated to the table with a homography from 6 parts, with 1.5 px error. Its warm white balance made blue zinc plating look like blue tape, so it was never trusted to reject anything. `side_view.py`, `side_check.py` and `show_check.py` are kept for reference.
