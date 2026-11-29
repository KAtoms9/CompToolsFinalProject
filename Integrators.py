"""
Integradores estocásticos sobreamortiguados (Euler-Maruyama y Heun / RK2)
compilados con Numba para partículas autopropulsadas en 2D y 3D.
"""

import numpy as np
from numba import njit

from Collider import compute_forces_2d, compute_forces_3d


@njit
def seed_numba(seed: int) -> None:
    """Fija la semilla del generador aleatorio interno de Numba."""
    np.random.seed(seed)


@njit
def _wrap(val: float, period: float) -> float:
    """Envuelve un escalar estrictamente en [0, period)."""
    res = val % period
    if res >= period:
        res -= period
    elif res < 0.0:
        res += period
    return res


@njit
def _rotate_unit_3d(nu: np.ndarray, i: int, sigma_rot: float) -> None:
    """
    Aplica difusión rotacional isotrópica sobre la esfera S^2 para la partícula i
    proyectando ruido gaussiano en el plano tangente y renormalizando.
    """
    ux, uy, uz = nu[i, 0], nu[i, 1], nu[i, 2]

    gx = np.random.normal(0.0, 1.0)
    gy = np.random.normal(0.0, 1.0)
    gz = np.random.normal(0.0, 1.0)

    # Proyección ortogonal al vector unitario actual
    dot = gx * ux + gy * uy + gz * uz
    px = gx - dot * ux
    py = gy - dot * uy
    pz = gz - dot * uz

    nx = ux + sigma_rot * px
    ny = uy + sigma_rot * py
    nz = uz + sigma_rot * pz

    inv_norm = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nu[i, 0] = nx * inv_norm
    nu[i, 1] = ny * inv_norm
    nu[i, 2] = nz * inv_norm


# =====================================================================
# Núcleos @njit: Euler-Maruyama (2D y 3D)
# =====================================================================


@njit
def _euler_advance_2d(
    r: np.ndarray,
    theta: np.ndarray,
    forces: np.ndarray,
    head: np.ndarray,
    lscl: np.ndarray,
    L: float,
    k: float,
    a: float,
    M: int,
    dt: float,
    v0: float,
    mu: float,
    nu_r: float,
    D: float,
    n_steps: int,
) -> None:
    N = r.shape[0]
    sigma_theta = np.sqrt(2.0 * nu_r * dt) if nu_r > 0.0 else 0.0
    sigma_r = np.sqrt(2.0 * D * dt) if D > 0.0 else 0.0
    two_pi = 2.0 * np.pi

    for _ in range(n_steps):
        compute_forces_2d(r, forces, head, lscl, L, k, a, M)

        for i in range(N):
            vx = v0 * np.cos(theta[i]) + mu * forces[i, 0]
            vy = v0 * np.sin(theta[i]) + mu * forces[i, 1]

            dx = vx * dt
            dy = vy * dt
            if sigma_r > 0.0:
                dx += sigma_r * np.random.normal(0.0, 1.0)
                dy += sigma_r * np.random.normal(0.0, 1.0)

            r[i, 0] = _wrap(r[i, 0] + dx, L)
            r[i, 1] = _wrap(r[i, 1] + dy, L)

            if sigma_theta > 0.0:
                theta[i] = _wrap(
                    theta[i] + sigma_theta * np.random.normal(0.0, 1.0), two_pi
                )


@njit
def _euler_advance_3d(
    r: np.ndarray,
    nu: np.ndarray,
    forces: np.ndarray,
    head: np.ndarray,
    lscl: np.ndarray,
    L: float,
    k: float,
    a: float,
    M: int,
    dt: float,
    v0: float,
    mu: float,
    nu_r: float,
    D: float,
    n_steps: int,
) -> None:
    N = r.shape[0]
    sigma_rot = np.sqrt(2.0 * nu_r * dt) if nu_r > 0.0 else 0.0
    sigma_r = np.sqrt(2.0 * D * dt) if D > 0.0 else 0.0

    for _ in range(n_steps):
        compute_forces_3d(r, forces, head, lscl, L, k, a, M)

        for i in range(N):
            vx = v0 * nu[i, 0] + mu * forces[i, 0]
            vy = v0 * nu[i, 1] + mu * forces[i, 1]
            vz = v0 * nu[i, 2] + mu * forces[i, 2]

            dx = vx * dt
            dy = vy * dt
            dz = vz * dt
            if sigma_r > 0.0:
                dx += sigma_r * np.random.normal(0.0, 1.0)
                dy += sigma_r * np.random.normal(0.0, 1.0)
                dz += sigma_r * np.random.normal(0.0, 1.0)

            r[i, 0] = _wrap(r[i, 0] + dx, L)
            r[i, 1] = _wrap(r[i, 1] + dy, L)
            r[i, 2] = _wrap(r[i, 2] + dz, L)

            if sigma_rot > 0.0:
                _rotate_unit_3d(nu, i, sigma_rot)


# =====================================================================
# Núcleos @njit: Heun / RK2 estocástico (2D y 3D)
# =====================================================================


@njit
def _heun_advance_2d(
    r: np.ndarray,
    theta: np.ndarray,
    forces: np.ndarray,
    r_pred: np.ndarray,
    drift_1: np.ndarray,
    noise_r: np.ndarray,
    head: np.ndarray,
    lscl: np.ndarray,
    L: float,
    k: float,
    a: float,
    M: int,
    dt: float,
    v0: float,
    mu: float,
    nu_r: float,
    D: float,
    n_steps: int,
) -> None:
    N = r.shape[0]
    half_dt = 0.5 * dt
    sigma_theta = np.sqrt(2.0 * nu_r * dt) if nu_r > 0.0 else 0.0
    sigma_r = np.sqrt(2.0 * D * dt) if D > 0.0 else 0.0
    two_pi = 2.0 * np.pi

    for _ in range(n_steps):
        # Etapa 1: Predictor
        compute_forces_2d(r, forces, head, lscl, L, k, a, M)

        for i in range(N):
            vx1 = v0 * np.cos(theta[i]) + mu * forces[i, 0]
            vy1 = v0 * np.sin(theta[i]) + mu * forces[i, 1]
            drift_1[i, 0] = vx1
            drift_1[i, 1] = vy1

            if sigma_r > 0.0:
                nx = sigma_r * np.random.normal(0.0, 1.0)
                ny = sigma_r * np.random.normal(0.0, 1.0)
                noise_r[i, 0] = nx
                noise_r[i, 1] = ny
                r_pred[i, 0] = _wrap(r[i, 0] + vx1 * dt + nx, L)
                r_pred[i, 1] = _wrap(r[i, 1] + vy1 * dt + ny, L)
            else:
                r_pred[i, 0] = _wrap(r[i, 0] + vx1 * dt, L)
                r_pred[i, 1] = _wrap(r[i, 1] + vy1 * dt, L)

            if sigma_theta > 0.0:
                theta[i] = _wrap(
                    theta[i] + sigma_theta * np.random.normal(0.0, 1.0), two_pi
                )

        # Etapa 2: Corrector (fuerzas evaluadas en r_pred)
        compute_forces_2d(r_pred, forces, head, lscl, L, k, a, M)

        for i in range(N):
            vx2 = v0 * np.cos(theta[i]) + mu * forces[i, 0]
            vy2 = v0 * np.sin(theta[i]) + mu * forces[i, 1]

            dx = half_dt * (drift_1[i, 0] + vx2)
            dy = half_dt * (drift_1[i, 1] + vy2)
            if sigma_r > 0.0:
                dx += noise_r[i, 0]
                dy += noise_r[i, 1]

            r[i, 0] = _wrap(r[i, 0] + dx, L)
            r[i, 1] = _wrap(r[i, 1] + dy, L)


@njit
def _heun_advance_3d(
    r: np.ndarray,
    nu: np.ndarray,
    forces: np.ndarray,
    r_pred: np.ndarray,
    drift_1: np.ndarray,
    noise_r: np.ndarray,
    head: np.ndarray,
    lscl: np.ndarray,
    L: float,
    k: float,
    a: float,
    M: int,
    dt: float,
    v0: float,
    mu: float,
    nu_r: float,
    D: float,
    n_steps: int,
) -> None:
    N = r.shape[0]
    half_dt = 0.5 * dt
    sigma_rot = np.sqrt(2.0 * nu_r * dt) if nu_r > 0.0 else 0.0
    sigma_r = np.sqrt(2.0 * D * dt) if D > 0.0 else 0.0

    for _ in range(n_steps):
        # Etapa 1: Predictor
        compute_forces_3d(r, forces, head, lscl, L, k, a, M)

        for i in range(N):
            vx1 = v0 * nu[i, 0] + mu * forces[i, 0]
            vy1 = v0 * nu[i, 1] + mu * forces[i, 1]
            vz1 = v0 * nu[i, 2] + mu * forces[i, 2]
            drift_1[i, 0] = vx1
            drift_1[i, 1] = vy1
            drift_1[i, 2] = vz1

            if sigma_r > 0.0:
                nx = sigma_r * np.random.normal(0.0, 1.0)
                ny = sigma_r * np.random.normal(0.0, 1.0)
                nz = sigma_r * np.random.normal(0.0, 1.0)
                noise_r[i, 0] = nx
                noise_r[i, 1] = ny
                noise_r[i, 2] = nz
                r_pred[i, 0] = _wrap(r[i, 0] + vx1 * dt + nx, L)
                r_pred[i, 1] = _wrap(r[i, 1] + vy1 * dt + ny, L)
                r_pred[i, 2] = _wrap(r[i, 2] + vz1 * dt + nz, L)
            else:
                r_pred[i, 0] = _wrap(r[i, 0] + vx1 * dt, L)
                r_pred[i, 1] = _wrap(r[i, 1] + vy1 * dt, L)
                r_pred[i, 2] = _wrap(r[i, 2] + vz1 * dt, L)

            if sigma_rot > 0.0:
                _rotate_unit_3d(nu, i, sigma_rot)

        # Etapa 2: Corrector (fuerzas evaluadas en r_pred)
        compute_forces_3d(r_pred, forces, head, lscl, L, k, a, M)

        for i in range(N):
            vx2 = v0 * nu[i, 0] + mu * forces[i, 0]
            vy2 = v0 * nu[i, 1] + mu * forces[i, 1]
            vz2 = v0 * nu[i, 2] + mu * forces[i, 2]

            dx = half_dt * (drift_1[i, 0] + vx2)
            dy = half_dt * (drift_1[i, 1] + vy2)
            dz = half_dt * (drift_1[i, 2] + vz2)
            if sigma_r > 0.0:
                dx += noise_r[i, 0]
                dy += noise_r[i, 1]
                dz += noise_r[i, 2]

            r[i, 0] = _wrap(r[i, 0] + dx, L)
            r[i, 1] = _wrap(r[i, 1] + dy, L)
            r[i, 2] = _wrap(r[i, 2] + dz, L)


# =====================================================================
# Clases de interfaz modular para md.py
# =====================================================================


class EulerMaruyama:
    """Integrador de Euler-Maruyama para dinámica sobreamortiguada."""

    name = "euler"

    def __init__(self, bodies, dt: float = 0.01):
        self.dt = float(dt)

    def advance(self, bodies, collider, n_steps: int = 1) -> None:
        """Avanza el sistema `n_steps` pasos compilados sin volver a Python."""
        if bodies.dim == 2:
            _euler_advance_2d(
                bodies.r,
                bodies.theta,
                bodies.forces,
                collider.head,
                collider.lscl,
                bodies.L,
                collider.k,
                bodies.a,
                collider.M,
                self.dt,
                bodies.v0,
                bodies.mu,
                bodies.nu_r,
                bodies.D,
                n_steps,
            )
        else:
            _euler_advance_3d(
                bodies.r,
                bodies.nu,
                bodies.forces,
                collider.head,
                collider.lscl,
                bodies.L,
                collider.k,
                bodies.a,
                collider.M,
                self.dt,
                bodies.v0,
                bodies.mu,
                bodies.nu_r,
                bodies.D,
                n_steps,
            )

    def step(self, bodies, collider) -> None:
        """Avanza un solo paso de tiempo."""
        self.advance(bodies, collider, n_steps=1)


class Heun:
    """
    Integrador predictor-corrector de Heun (RK2 estocástico).
    Preasigna sus arreglos auxiliares una sola vez para evitar reservas por paso.
    """

    name = "heun"

    def __init__(self, bodies, dt: float = 0.01):
        self.dt = float(dt)
        self._r_pred = np.empty_like(bodies.r)
        self._drift_1 = np.empty_like(bodies.r)
        self._noise_r = np.empty_like(bodies.r)

    def advance(self, bodies, collider, n_steps: int = 1) -> None:
        """Avanza el sistema `n_steps` pasos compilados sin volver a Python."""
        if bodies.dim == 2:
            _heun_advance_2d(
                bodies.r,
                bodies.theta,
                bodies.forces,
                self._r_pred,
                self._drift_1,
                self._noise_r,
                collider.head,
                collider.lscl,
                bodies.L,
                collider.k,
                bodies.a,
                collider.M,
                self.dt,
                bodies.v0,
                bodies.mu,
                bodies.nu_r,
                bodies.D,
                n_steps,
            )
        else:
            _heun_advance_3d(
                bodies.r,
                bodies.nu,
                bodies.forces,
                self._r_pred,
                self._drift_1,
                self._noise_r,
                collider.head,
                collider.lscl,
                bodies.L,
                collider.k,
                bodies.a,
                collider.M,
                self.dt,
                bodies.v0,
                bodies.mu,
                bodies.nu_r,
                bodies.D,
                n_steps,
            )

    def step(self, bodies, collider) -> None:
        """Avanza un solo paso de tiempo."""
        self.advance(bodies, collider, n_steps=1)


def get_integrator(name: str, bodies, dt: float = 0.01):
    """Fábrica para seleccionar el integrador por nombre ('euler' o 'heun')."""
    key = name.strip().lower()
    if key in ("euler", "euler_maruyama", "em"):
        return EulerMaruyama(bodies, dt=dt)
    if key in ("heun", "rk2"):
        return Heun(bodies, dt=dt)
    raise ValueError(f"Integrador no reconocido: '{name}'. Usa 'euler' o 'heun'.")