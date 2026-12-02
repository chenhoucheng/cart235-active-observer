"""Only the worker-side camera-to-base estimate is perturbed."""
from dataclasses import dataclass
import numpy as np


def axis_rotation(axis, degrees):
    axis = np.asarray(axis, float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = np.deg2rad(degrees)
    return np.eye(3) + np.sin(angle) * skew + (1-np.cos(angle)) * (skew @ skew)


PROFILES = {
    'zero': (0., 0.),
    't10mm': (10., 0.),
    't20mm': (20., 0.),
    'r5deg': (0., 5.),
    't20mm_r5deg': (20., 5.),
}


@dataclass
class WorkerCalibration:
    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def from_seed(cls, profile, seed):
        t_mm, r_deg = PROFILES[profile]
        rng = np.random.default_rng(seed + 1891)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        axis = rng.normal(size=3)
        return cls(axis_rotation(axis, r_deg), direction * t_mm / 1000.)

    def transform(self, point):
        return self.rotation @ point + self.translation

    def servo_error(self, target_observed, gripper_observed, gripper_encoder, method):
        if method == 'relative':
            # Both observed points use the SAME erroneous worker-side transform.
            return self.transform(target_observed) - self.transform(gripper_observed)
        if method == 'absolute':
            # Independent visual-target and encoder-tool chains, as in conventional PBVS.
            return self.transform(target_observed) - gripper_encoder
        raise ValueError(method)
