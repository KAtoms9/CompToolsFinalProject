# Euler integrator
class EulerIntegrator:
    """Explicit Euler integrator. V(t+dt) = V(t) + F/m*dt, R(t+dt) = R(t) + V(t)*dt"""

    def __init__(self, dt):
        self.dt = dt

    def startIntegration(self, bodies):
        """Euler does not shift velocities backwards. We just pass."""
        pass

    def timestep(self, bodies):
        """Updates R and V using explicit forward Euler."""
        for body in bodies:
            body.R = body.R + self.dt * body.V
            body.V = body.V + self.dt * body.F / body.mass
