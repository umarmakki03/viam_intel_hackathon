# Fastener Defect Sorting Arm

A robot arm that inspects fasteners on a table, decides which ones are defective, and sorts them into a good box and a reject box. Built in two days by Team Huskies at the Viam x Intel hackathon in New York (November 13 to 14, 2026), Track 3: *Spot it, sort it*.

It runs on an xArm6 driven through [Viam](https://www.viam.com), with a RealSense depth camera on the wrist and a PatchCore anomaly model served by OpenVINO on an Intel Arc iGPU.

![Wrist camera view with a decision on every part](results/runs/151851.jpg)

<sub>Wrist camera view from the last full test before judging. Every part gets an anomaly score, a colour verdict and a destination before the arm moves.</sub>

## Results

Measured on the hackathon station on November 14, 2026.

| What | Result |
|---|---|
| Last full test before judging | 7 of 7 parts picked and sorted in 2 min 13 s, including a random object and a part added during the run |
| Decisions on the same labelled parts | 5 of 6 correct with the shipped rules, 3 of 6 with the model score alone |
| PatchCore on the Intel Arc iGPU (OpenVINO, f32) | 22.9 ms mean, 23.1 ms p99 per inference |
| Same model on the CPU | 77.6 ms mean, 119.1 ms p99 |
| Same model on the NPU | did not compile |
| Pace | about 17 to 21 s per part, first arm motion within about 5 s of seeing a part |

Every number, with model versions and test conditions, is in [docs/evaluation.md](docs/evaluation.md).

## How it works

```mermaid
flowchart LR
    A["Look from the home pose<br/>(camera 412 mm above the table)"] --> B["Find every part<br/>(colour and aligned depth)"]
    B --> C["Score each part<br/>(PatchCore on the Arc iGPU)"]
    B --> D["Colour check<br/>(blue tape, rust, foreign colour)"]
    C --> E{"Good or reject?"}
    D --> E
    E --> F["Write one log line"]
    F --> G["Pick with the<br/>Viam motion service"]
    G --> H["Drop in the<br/>good or reject box"]
    H --> A
```

1. **Find.** Colour segmentation against the white table finds every part. Depth aligned to colour tells lying parts from standing ones and filters out hands or anything held above the table.
2. **Score.** Each part gets its own 192×192 crop, rotated so its long axis is vertical, with neighbouring parts painted out. A PatchCore model (anomalib), trained in Viam's cloud training on our own captures of good parts, scores how unlike a good part it looks.
3. **Decide.** Blue tape or marks, rust, or a foreign colour means reject. A lying part is rejected if its crop score is 0.90 or higher. A standing part is judged by colour only, because the top view of a standing part stayed unfamiliar to the model even after standing examples were added.
4. **Log, then move.** One line per part (item, decision, confidence, time seen, time decided) is written before the arm moves for it.
5. **Pick and drop.** Picks go through the Viam motion service, with the table, walls, ceiling and the real claw tips modelled as obstacles. Drops follow recorded joint poses, and every path is checked against the obstacles with our own forward kinematics. Then it looks again, and once the table is clear it keeps watching for new parts.

**Recovery.** A missed grab triggers a fresh look and a retry 1 mm lower, up to 3 times. A part moved during the run is found again and keeps its single log line. If the connection drops, the loop reconnects, goes home, finishes any drop in progress and carries on.

**Why the Arc iGPU.** Device placement was chosen by measurement: the iGPU at f32 was more than 3 times faster than the CPU and far steadier at p99, and the NPU could not compile PatchCore. At f16 the GPU returned an anomaly map of all zeros, so the model runs at f32.

More on each design choice in [docs/design.md](docs/design.md).

## What broke and what we changed

- **Claw tips.** The real jaw tips sit 70 mm below the gripper frame, but the arm model said 50 mm, so the planner was not protecting the last 20 mm. We measured it with a ruler and added a collision box for the tips.
- **Camera offset.** The first pick landed about 18 mm off the jaw midline. A measured camera correction fixed it, and the next pick needed no manual nudge.
- **Depth alignment.** Depth was not aligned to colour, so a standing screw was gripped at table height and jammed into the gripper. Aligned depth, height based standing detection and a 25 mm limit on how much of a part goes between the jaws fixed it.
- **Lighting.** The light changed overnight and the first whole frame model flagged an empty table. Switching to per part crops fixed that and also stopped table scuffs from scoring as defects.
- **Tape colour.** Blue tape reads cyan under some light, close to zinc plating, so the colour rule looks for almost no red in each part rather than a hue alone.
- **Frozen camera.** The camera froze after a USB reconnect, so the run checklist now confirms the camera is live before every run.
- **Shadows.** A shadow edge was once read as a part, so detections now need a minimum width and clearance.

## Known limits

- Tape on the underside, or facing away from the camera, can't be seen from above, so that part is called good.
- A 1 to 2 mm mark on a small screw is only 1 to 2 px at 412 mm, too small to separate from a clean screw.
- Thin washers slip out of the jaws, so they are logged and left on the table.
- A grey or metal random object standing upright is called good, since the colour rule can't flag it.
- The rust check was not retested under the second day's lighting.

Next steps would be a side camera or a pose that shows each part's underside, a second, lower inspection pose for small parts, more good examples per part type with thresholds per size class, and a different grasp for thin washers.

## Hardware and software

| | |
|---|---|
| Arm | xArm6 with a gripper; drop poses recorded with a teleop leader arm |
| Cameras | RealSense on the wrist (colour and depth); an overview camera, calibrated but not used for decisions |
| Compute | Intel Arc iGPU for inference; CPU and NPU also benchmarked |
| Viam | Python SDK, motion service, frame system, data capture and datasets, cloud training (`hackathons:anomalib-train`), ML model packages, `viam:viam-openvino` module |
| Model | PatchCore (anomalib) on per part crops, served with OpenVINO at f32 |
| Code | Python, NumPy, Pillow |

## Repository layout

```
sorter/
  loop.py            run loop: look, score, decide, log, pick, drop, repeat
  pickplace.py       survey, grasp planning, pick and drop (shared by the scripts)
  segment.py         colour segmentation of parts against the table
  crop.py            per part crops, identical for training data and run time
  colour_check.py    blue tape, rust and foreign colour check per part
  grasp.py           grasp pose per part and the measured camera correction
  fk_check.py        forward kinematics and collision check for joint moves
  sort_log.py        one CSV line per part, written before any motion
  side_check.py      optional side camera look after each pick (loop.py --show-rotation)
  ...                test and calibration tools, listed below
docs/
  design.md          design choices and how each piece works
  evaluation.md      every measured number, with model versions
  runbook.md         checklist, start command and recovery steps for a judged run
results/
  runs/              run summaries and annotated frames from the afternoon of Nov 14
  logs/              sort logs from the same afternoon
  head_to_head/      the labelled parts and per part scores used to pick the final rules
samples/             labelled photos added to the crop model's training data
```

Tools in `sorter/`: `score_items.py`, `compare_score.py` and `h2h.py` score parts without moving anything; `plan_pick.py` prints a pick plan; `pick_once.py`, `drop_test.py` and `thin_pick.py` move the arm for single tests; `snap.py` takes labelled photos; `side_view.py` and `show_check.py` are the side camera experiments.

## Running it

The code drives the hackathon station, so it needs a Viam machine set up the same way (arm, gripper, cameras and the anomaly vision service). The machine address is at the top of `sorter/loop.py`.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp sorter/.env.example sorter/.env      # add your Viam API key and key ID
cd sorter
../.venv/bin/python loop.py             # dry run: survey, score, decide and log, nothing moves
../.venv/bin/python loop.py --live      # moves the arm; keep someone at the emergency stop
```

If the connection fails with a certificate error on macOS, put `SSL_CERT_FILE=$(../.venv/bin/python -c "import certifi; print(certifi.where())")` in front of the command. The full checklist for a judged run is in [docs/runbook.md](docs/runbook.md).

## Credits
Team Huskies at the Viam x Intel hackathon, New York, November 2026. 
![Team Huskies: Kavinn, Umar, Jay, Sania](results/runs/TeamHuskie.jpeg)
