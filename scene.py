"""The scene: a robot arm, 3 cubes, 3 coloured zones and 2 cameras (one above, one on the wrist).

Run:  python scene.py          -> saves scene.png and camera.png
      python scene.py --view   -> opens the 3D viewer (move with the mouse)
"""
import sys

import mujoco
import numpy as np
from PIL import Image

ROBOT = "mujoco_menagerie/franka_emika_panda/scene.xml"
START = [2.4, 0, 0, -1.57079, 0, 1.57079, -0.7853]       # 7 joint angles (radians): arm turned away, so it does not hide the cubes
COLOURS = {"red": [0.8, 0.05, 0.05, 1], "green": [0.05, 0.6, 0.1, 1], "blue": [0.05, 0.15, 0.9, 1]}
HALF = 0.02                                               # half the side of a cube: 2 cm


def build(seed=0):
    """Return a simulation with the cubes in random places. Same seed = same scene."""
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(ROBOT)
    world = spec.worldbody

    # Plain grey floor, so the colours are easy to find in the image.
    floor = next(g for g in spec.geoms if g.name == "floor")
    floor.material = ""
    floor.rgba = [0.25, 0.25, 0.25, 1]

    # The camera looks straight down at the work area. This is what the robot "sees".
    world.add_camera(name="top", pos=[0.5, 0, 1.3], fovy=45)
    # A camera on the robot's hand, looking at what is between the fingers.
    spec.body("hand").add_camera(name="wrist", pos=[0.07, 0, 0.0], fovy=70, xyaxes=[0, 1, 0, 1, 0, 0])
    # A third camera, only to take nice pictures.
    world.add_camera(name="photo", pos=[1.52, -1.07, 0.99], fovy=42,
                     xyaxes=[0.71, 0.71, 0, -0.30, 0.30, 0.91])

    placed = []
    for i, (name, rgba) in enumerate(COLOURS.items()):
        # A flat box where the cube of this colour must go.
        world.add_geom(name=f"{name}_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.002],
                       pos=[0.35 + 0.15 * i, 0.35, 0.002], rgba=[*rgba[:3], 0.35])
        # A random place for the cube, at least 8 cm from the others.
        while True:
            xy = rng.uniform([0.35, -0.30], [0.65, 0.15])
            if all(np.linalg.norm(xy - p) > 0.08 for p in placed):
                break
        placed.append(xy)
        body = world.add_body(name=f"{name}_cube", pos=[*xy, HALF])
        body.add_freejoint()                              # the cube can move
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[HALF] * 3, rgba=rgba, mass=0.05,
                      friction=[1.5, 0.01, 0.001])

    # The robot file has a start pose that does not know our cubes, so we set the pose ourselves.
    for key in list(spec.keys):
        spec.delete(key)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = START
    data.qpos[7:9] = 0.04                                 # fingers open
    data.ctrl[:7] = START
    data.ctrl[7] = 255                                    # 255 = open, 0 = closed
    for _ in range(200):                                  # let everything settle
        mujoco.mj_step(model, data)
    return model, data


_renderers = {}                                           # making a renderer is slow, so we keep them


def picture(model, data, camera, width=640, height=480):
    if _renderers.get("model") is not model:
        for r in _renderers.values():
            if isinstance(r, mujoco.Renderer):
                r.close()
        _renderers.clear()
        _renderers["model"] = model
    if (width, height) not in _renderers:
        _renderers[width, height] = mujoco.Renderer(model, height, width)
    renderer = _renderers[width, height]
    renderer.update_scene(data, camera)
    return renderer.render()


if __name__ == "__main__":
    model, data = build(seed=0)
    for name in COLOURS:
        print(f"{name} cube is really at", data.body(f"{name}_cube").xpos.round(3))
    if "--view" in sys.argv:
        import mujoco.viewer
        mujoco.viewer.launch(model, data)
    else:
        Image.fromarray(picture(model, data, "photo")).save("scene.png")
        Image.fromarray(picture(model, data, "top")).save("camera.png")
        print("saved scene.png and camera.png")
