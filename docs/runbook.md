# Run book

The checklist and commands used for the judged run on November 14, 2026.

## Before the run

- Arm at the home pose, with the camera about 412 mm up and pointing down. Homing moves the arm, so it happens only on an explicit OK.
- Teleop stopped and the leader arm out of the workspace.
- Someone on the team at the emergency stop. The stop is released and the arm reports no error.
- Gripper at the training opening: the gripper's `{"get": true}` command returns `pos` of about 1. `loop.py` checks this in a dry run and sets it with `--live`.
- The table matches training: plain white, only the judges' parts in view, nothing touching the edge of the frame, no hands, and nothing blue that wasn't there in training.
- The camera is live, not frozen: two frames a few seconds apart differ and carry current timestamps.
- The anomaly service points at our trained model package at the intended version, and its threshold is the tuned value rather than the 0.2 default.
- The diagnostics service reports `execution_devices: ["GPU.0"]` at f32, and its call count stays flat while nothing is running.
- Nothing else is using the anomaly service, since it handles one request at a time: camera viewers are closed and no test scripts are running.
- Training capture is off.
- An empty table check under the current light: with the table clear, score a few frames and compare them with the morning's baseline.
- A fresh log: `mv sort_log.csv sort_log.$(date +%H%M%S).csv`

## Start

```sh
cd sorter
../.venv/bin/python loop.py --live
```

- The first line must show `profile final_B (anomaly-crop-test)`. If it doesn't, stop.
- It sorts until the table is clear, then keeps watching for new parts until Ctrl+C, with a 10 minute cap. Ctrl+C stops the arm and saves the summary.
- Output: `sort_log.csv` with one line per part, written before that part's first motion, plus `runs/<time>_summary.csv` and `runs/<time>.jpg` with each slot's score, decision and outcome.

## If something goes wrong

- **Emergency stop pressed:** release it, bring the arm home with the home pose switch, then start the command again. It refuses to start away from home.
- **Connection drop:** the loop reconnects, goes home, finishes a drop if a part is still held, and continues on its own.
- **A part keeps failing:** 3 tries, each 1 mm lower, then a second round. After that it is left on the table and logged.

## Expected timing

6 to 7 parts in about 2 min 10 to 20 s, about 17 to 21 s per part, and the first arm motion 2 to 5 s after a part is seen.
