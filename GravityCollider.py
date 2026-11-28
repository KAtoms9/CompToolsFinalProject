import numpy as np
# Collider
class GravityCollider:
    """Computes the total gravitational force on every body using Newton's Law."""

    def __init__(self, G):
        self.G = G

    def computeForce(self, bodies):
        for body in bodies:
            body.F = np.zeros_like(body.R)        # Two dimensions
        for ii in range(len(bodies)):
            for jj in range(ii + 1, len(bodies)):
                R_ij = bodies[ii].R - bodies[jj].R
                dist = np.linalg.norm(R_ij)
                if dist > 0:
                    force_mag = -self.G * bodies[ii].mass * bodies[jj].mass / (dist**3)
                    force_vec = force_mag * R_ij
                    bodies[ii].F += force_vec
                    bodies[jj].F -= force_vec
