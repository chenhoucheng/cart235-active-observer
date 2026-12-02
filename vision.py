"""RGB-D fiducial detector. No MuJoCo object coordinates or segmentation IDs."""
from dataclasses import dataclass
import cv2
import numpy as np
from geometry import backproject


@dataclass
class Detection:
    point: np.ndarray | None
    confidence: float
    pixels: int
    box: tuple | None


class RGBDDetector:
    def __init__(self, width=480, height=360, fovy=48):
        self.width, self.height, self.fovy = width, height, fovy

    def _detect(self, mask, depth):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
        if count <= 1:
            return Detection(None, 0., 0, None)
        label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        y, x = np.where(labels == label)
        good = np.isfinite(depth[y, x]) & (depth[y, x] > .03) & (depth[y, x] < 2.)
        n = int(good.sum())
        if n < 8:
            return Detection(None, 0., n, None)
        x, y = x[good], y[good]
        z = depth[y, x]
        # Median surface points are robust to edge/background depth pixels.
        cloud = np.stack([backproject(u, v, d, self.width, self.height, self.fovy)
                          for u, v, d in zip(x, y, z)])
        point = np.median(cloud, axis=0)
        box = tuple(int(v) for v in stats[label, :4])
        confidence = min(1., n / 25.) * float(good.mean())
        return Detection(point, confidence, n, box)

    def detect(self, rgb, depth):
        r, g, b = rgb.astype(float).transpose(2, 0, 1)
        target = (r > 95) & (b > 95) & (r > g * 1.6) & (b > g * 1.6)
        gripper = (g > 95) & (g > r * 1.6) & (g > b * 1.35)
        return self._detect(target, depth), self._detect(gripper, depth)
