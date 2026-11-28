# Simulator
import numpy as np
def simulate(bodies, collider, integrator, tmax, nsave=1):
    """MD main loop. Every `nsave` steps store the time, positions and velocities.

    Returns t (M,), R (M, N, 3), V (M, N, 3), where N = len(bodies).
    With leap-frog, V[k] is the half-step velocity V(t[k] - dt/2).
    """
    nsteps = int(round(tmax / integrator.dt))
    collider.computeForce(bodies)        # F(0)
    integrator.startIntegration(bodies)  # V(0) -> V(-dt/2)
    t, R, V = [], [], []
    for step in range(nsteps + 1):
        if step % nsave == 0:
            t.append(step * integrator.dt)
            R.append([b.R.copy() for b in bodies])
            V.append([b.V.copy() for b in bodies])
        collider.computeForce(bodies)    # F(t)
        integrator.timestep(bodies)      # t -> t + dt
    return np.array(t), np.array(R), np.array(V)
