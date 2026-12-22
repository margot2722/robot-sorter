"""The eyes: find a coloured cube in an image and say where it is on the table."""
import math

import numpy as np

from scene import HALF, picture

SIZES = {"top": (640, 480), "wrist": (320, 240)}


def colour_pixels(image, colour):
    """True for each pixel where this colour is clearly stronger than the two others."""
    rgb = image.astype(float)
    k = ["red", "green", "blue"].index(colour)
    others = [rgb[..., i] for i in range(3) if i != k]
    return (rgb[..., k] > 90) & (rgb[..., k] > 1.25 * np.maximum(*others))


def pixel_to_table(model, data, camera, u, v, height):
    """Follow the line from the camera through pixel (u, v) down to `height`."""
    w, h = SIZES[camera]
    cam = data.camera(camera)
    f = (h / 2) / math.tan(math.radians(model.camera(camera).fovy[0]) / 2)
    ray = cam.xmat.reshape(3, 3) @ [(u - w / 2) / f, -(v - h / 2) / f, -1]
    return (cam.xpos + ray * (height - cam.xpos[2]) / ray[2])[:2]


def find_cube(model, data, camera, colour, height=2 * HALF):
    """Return the (x, y) of the cube, or None if the camera does not see it."""
    w, h = SIZES[camera]
    mask = colour_pixels(picture(model, data, camera, w, h), colour)
    v, u = np.nonzero(mask)
    if len(u) == 0:
        return None
    # Ignore the coloured zones: they are at y > 0.28, and cubes never start beyond 0.18.
    xy = np.array([pixel_to_table(model, data, camera, a + .5, b + .5, height) for a, b in zip(u, v)])
    keep = xy[:, 1] < 0.22
    u, v = u[keep], v[keep]
    if len(u) < 30:
        return None
    return pixel_to_table(model, data, camera, (u.min() + u.max() + 1) / 2, (v.min() + v.max() + 1) / 2, height)
