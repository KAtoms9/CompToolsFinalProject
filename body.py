import numpy as np
# body
class Body:
    """A spherical particle: mass, radius, and position, velocity and force (2D vectors)."""

    def __init__(self, R0, V0, mass, radius=0.0):
        self.mass = mass
        self.rad = radius
        self.R = np.array(R0, dtype=float)
        self.V = np.array(V0, dtype=float)
        self.F = np.zeros(2)
