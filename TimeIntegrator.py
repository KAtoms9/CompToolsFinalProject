# Leap-Frog integrator
class TimeIntegrator:
    """Leap-frog integrator. Stored velocities live at half steps: V(t - dt/2)."""

    def __init__(self, dt):
        self.dt = dt

    def startIntegration(self, bodies):
        """Shift V(0) -> V(-dt/2). Needs the forces at t = 0."""
        for body in bodies:
            body.V = body.V - 0.5 * self.dt * body.F / body.mass

    def timestep(self, bodies):
        """V(t - dt/2) -> V(t + dt/2) and R(t) -> R(t + dt), using F(t)."""
        for body in bodies:
            body.V = body.V + self.dt * body.F / body.mass
            body.R = body.R + self.dt * body.V
            body.R = body.R + self.dt * body.V

