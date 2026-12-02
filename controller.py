"""Fail-closed visual servo state machine, independent of the physics engine."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Observation:
    time: float
    error: np.ndarray | None
    confidence: float


@dataclass
class Command:
    velocity: np.ndarray
    grip_mm: float = 70.
    search: bool = False
    orientation_weight: float = .3


class Controller:
    def __init__(self, mode='active'):
        self.mode = mode
        self.state = 'ALIGN_ABOVE'
        self.resume_state = 'ALIGN_ABOVE'
        self.state_time = 0.
        self.stable = 0
        self.loss_since = None
        self.lift_origin = None
        self.filtered = None
        self.recoveries = 0
        self.recovery_times = []
        self.events = []

    def transition(self, state, now):
        self.events.append({'time': float(now), 'from': self.state, 'to': state})
        self.state, self.state_time = state, now
        self.stable = 0

    def update(self, observation, now, tool_position):
        zero = np.zeros(3)
        if self.state in ('DONE', 'FAILED'):
            return Command(zero, 26. if self.state == 'DONE' else 70.)
        if self.state == 'CLOSE':
            if now - self.state_time >= .8:
                self.lift_origin = np.asarray(tool_position).copy()
                self.transition('LIFT', now)
            return Command(zero, 26.)
        if self.state == 'LIFT':
            delta = self.lift_origin + [0., 0., .105] - tool_position
            velocity = delta * 2.
            velocity *= min(1., .04 / max(np.linalg.norm(velocity), 1e-9))
            if np.linalg.norm(delta) < .003:
                self.transition('HOLD', now)
            elif now - self.state_time > 6.:
                self.transition('FAILED', now)
            # After closure, prioritize lift position over an exactly vertical wrist.
            return Command(velocity, 26., orientation_weight=.03)
        if self.state == 'HOLD':
            if now - self.state_time >= 1.:
                self.transition('DONE', now)
            return Command(zero, 26.)
        valid = (observation.error is not None and observation.confidence >= .7
                 and 0 <= now - observation.time <= .12
                 and np.isfinite(observation.error).all())
        if not valid:
            self.filtered = None
            self.stable = 0
            if self.loss_since is None:
                self.loss_since = now
            if self.state != 'RECOVER':
                self.resume_state = self.state
                self.transition('RECOVER', now)
            if now - self.loss_since > 4.:
                self.transition('FAILED', now)
            return Command(zero, search=self.mode == 'active' and self.state != 'FAILED')
        if self.state == 'RECOVER':
            self.stable += 1
            if self.stable >= 3:
                self.recoveries += 1
                self.recovery_times.append(float(now - self.loss_since))
                self.loss_since = None
                self.filtered = None
                self.transition(self.resume_state, now)
            return Command(zero)
        error = np.asarray(observation.error).copy()
        if self.state == 'ALIGN_ABOVE':
            error += [0., 0., .09]
        self.filtered = error if self.filtered is None else .6 * error + .4 * self.filtered
        self.stable = self.stable + 1 if np.linalg.norm(error) < .003 else 0
        if self.stable >= 4:
            if self.state == 'ALIGN_ABOVE':
                self.filtered = None
                self.transition('APPROACH', now)
                return Command(zero)
            self.transition('CLOSE', now)
            return Command(zero, 26.)
        velocity = 1.8 * self.filtered
        velocity *= min(1., .045 / max(np.linalg.norm(velocity), 1e-9))
        return Command(velocity)
