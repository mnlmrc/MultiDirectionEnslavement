"""
Model second-moment matrices (G) for RSA / PCM of the force patterns.

Conditions are ordered force level, then finger, then direction (80 conditions),
as in the force table (force.add_partitions).
"""

import numpy as np


def G_force_level():
    """Force level: -1 for 1.5 N, +1 for 3 N."""
    fl = np.repeat([-1, 1], 40)
    return np.outer(fl, fl)


def G_finger():
    """Finger: -2 (thumb) ... +2 (pinky)."""
    f = np.repeat([-2, -1, 0, 1, 2], 8)
    f = np.concatenate([f, f])
    return np.outer(f, f)


def G_direction():
    """Direction: cosine of the direction angle."""
    deg = [0, 45, 90, 135, 180, 225, 270, 315]
    rad = np.deg2rad(deg)
    d = np.tile(np.cos(rad), 10)
    return np.outer(d, d)


def make_models():
    """The model G matrices: {name: 80 x 80 G}."""
    return {'force level': G_force_level(),
            'finger':      G_finger(),
            'direction':   G_direction()}
