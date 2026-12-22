# Robot sorter

A simulated robot arm that finds three cubes with a camera, picks them up and sorts them by colour.
It looks again while it moves, so it still works when its main camera is badly placed.

![demo](demo.gif)

## Why
At the Reality Check hackathon (London, November 2026) my team learned that a robot should check and
correct while it moves, and that you need many tests to know if a change really helps. This is a small
project to try both ideas.

## How it works
1. **Look:** the camera above the table finds each cube by its colour (`vision.py`).
2. **Go above the cube:** inverse kinematics turns a point in space into 7 joint angles (`robot.py`).
3. **Look again:** a camera on the wrist gives a better position, twice, and the arm corrects.
4. **Grab and check:** if the fingers close on nothing, it tries again, up to 3 times.
5. **Drop** the cube in the zone of its colour (`sort.py`).

## Results
A real camera is never exactly where we think it is. So I moved the main camera's readings by 0 to 3 cm
and ran 50 random scenes for each case. "Blind" means one look at the start, one try.

| Camera error | Blind: cubes sorted | Looks again: cubes sorted |
|---|---|---|
| 0 cm | 146 / 150 | 148 / 150 |
| 1 cm | 134 / 150 | 149 / 150 |
| 2 cm | 102 / 150 | 148 / 150 |
| 3 cm | 31 / 150 | **148 / 150** |

The test scenes were not used while writing the code. Run `python test.py` to get the same numbers.

## What went wrong
The arm first missed or pushed many cubes. The hand was asked to turn 90 degrees away from its natural
position, which twisted the wrist. Keeping the natural position fixed it.

## Limits
- It is a simulation, not a real robot.
- The cubes are all the same size, never rotated, and have three easy colours.

## Run it
```bash
python3 -m venv venv && source venv/bin/activate
pip install mujoco numpy pillow
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
cd mujoco_menagerie && git sparse-checkout set franka_emika_panda && cd ..
python sort.py            # sorts one scene and saves demo.gif
python scene.py --view    # opens the scene in 3D
python test.py            # the full test, about 10 minutes
```

## Credits
Built with help from Claude (AI). Simulator: [MuJoCo](https://mujoco.org). Robot model:
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
