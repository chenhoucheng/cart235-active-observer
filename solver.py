"""Small active-set damped least-squares solver with joint velocity bounds."""
import numpy as np


def bounded_velocity(jacobian, task, lower, upper, damping=1e-4):
    jacobian = np.asarray(jacobian, dtype=float)
    task = np.asarray(task, dtype=float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    result = np.zeros(jacobian.shape[1])
    free = list(range(len(result)))
    locked = []
    for _ in range(len(result) + 1):
        if not free:
            break
        residual = task - (jacobian[:, locked] @ result[locked] if locked else 0.)
        reduced = jacobian[:, free]
        solution = np.linalg.solve(reduced.T @ reduced + damping * np.eye(len(free)), reduced.T @ residual)
        result[free] = solution
        violations = [(max(lower[j]-result[j], result[j]-upper[j]), j) for j in free]
        amount, index = max(violations)
        if amount <= 1e-10:
            break
        result[index] = np.clip(result[index], lower[index], upper[index])
        free.remove(index)
        locked.append(index)
    return np.clip(result, lower, upper)
