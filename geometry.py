"""Camera geometry. MuJoCo camera coordinates: right, up, backwards."""
import numpy as np


def look_at(position, focus):
    z = np.asarray(position, float) - np.asarray(focus, float)
    z /= np.linalg.norm(z)
    x = np.cross([0., 0., 1.], z)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def backproject(u, v, depth, width, height, fovy):
    focal = .5 * height / np.tan(np.deg2rad(fovy) / 2)
    return np.array([(u - (width - 1) / 2) * depth / focal,
                     -(v - (height - 1) / 2) * depth / focal, -depth])


def relative_error(target_camera, marker_camera, camera_rotation,
                   tool_rotation, marker_offset):
    # The marker is rigidly offset from the physical grasp reference point.
    return (camera_rotation @ (target_camera - marker_camera)
            + tool_rotation @ marker_offset)
