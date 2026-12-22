"""Sort the 3 cubes into the zone of their colour.

Run:  python sort.py                 -> sorts one scene and saves demo.gif
      python sort.py --seed 7        -> another scene
      python sort.py --blind         -> without looking again during the movement
"""
import argparse

import numpy as np

from robot import Robot
from scene import COLOURS, HALF, build, picture
from vision import find_cube

HIGH, LOOK, GRASP = 0.22, 0.14, 0.02    # heights of the fingertips, in metres
TRIES = 3


def sort_scene(seed, look_again=True, camera_error=0.0, film=None):
    """Sort one scene. Return {colour: True if its cube ended in the right zone}.

    camera_error: how badly the top camera is placed, in metres. A real camera is never exactly
    where we think it is, so everything it sees is shifted.
    """
    model, data = build(seed)
    frames, count = [], [0]

    def record():
        count[0] += 1
        if film and count[0] % film == 0:
            frames.append(picture(model, data, "photo", 480, 360))

    robot = Robot(model, data, on_step=record)
    angle = np.random.default_rng(1000 + seed).uniform(0, 2 * np.pi)
    shift = camera_error * np.array([np.cos(angle), np.sin(angle)])

    # 1. Look at the whole table once, while the arm is out of the way.
    seen = {c: find_cube(model, data, "top", c) for c in COLOURS}
    robot.fingers(True)
    robot.turn_to_work()

    for colour in COLOURS:
        if seen[colour] is None:
            continue
        spot = seen[colour] + shift
        for _ in range(TRIES if look_again else 1):
            # 2. Go above the cube.
            robot.move_to([*spot, LOOK])
            # 3. Look again with the camera on the wrist, and correct. Twice: the closer, the better.
            if look_again:
                for height in (LOOK, 0.10):
                    better = find_cube(model, data, "wrist", colour)
                    if better is not None:
                        spot = better
                    robot.move_to([*spot, height])
            # 4. Go down, close the fingers, go up.
            robot.move_to([*spot, GRASP], speed=0.15)
            robot.fingers(False)
            robot.move_to([*spot, HIGH])
            # 5. Did we get it? If not, open and try again.
            if robot.holding():
                zone = data.geom(f"{colour}_box").xpos
                robot.move_to([zone[0], zone[1], HIGH])
                robot.move_to([zone[0], zone[1], GRASP + 0.008], speed=0.2)
                robot.fingers(True)
                robot.move_to([zone[0], zone[1], HIGH])
                break
            robot.fingers(True)

    result = {}
    for colour in COLOURS:
        cube, zone = data.body(f"{colour}_cube").xpos, data.geom(f"{colour}_box").xpos
        result[colour] = bool(np.abs(cube[:2] - zone[:2]).max() < 0.05 and cube[2] < 2 * HALF)
    return result, frames


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--blind", action="store_true")
    args.add_argument("--camera-error", type=float, default=0.03, help="in metres")
    a = args.parse_args()
    result, frames = sort_scene(a.seed, not a.blind, a.camera_error, film=8)
    print(result)
    from PIL import Image
    images = [Image.fromarray(f) for f in frames]
    palette = images[len(images) // 2].quantize(128)       # same colours for every frame: no flicker
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save("demo.gif", save_all=True, append_images=images[1:], duration=60, loop=0)
    print("saved demo.gif")
