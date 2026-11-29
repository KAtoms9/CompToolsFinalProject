"""
Cálculo de fuerzas de interacción repulsiva en O(N) mediante Cell Lists
compiladas en Numba y aplicación de ligaduras de frontera (PBC) en 2D y 3D.
"""

import numpy as np
from numba import njit

# Media capa de celdas vecinas (evita evaluar dos veces el mismo par usando 3ra ley de Newton)
_OFFSETS_2D = np.array(
    [
        [1, 0],
        [1, 1],
        [0, 1],
        [-1, 1],
    ],
    dtype=np.int64,
)

_OFFSETS_3D = np.array(
    [
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [-1, 1, 0],
        [-1, -1, 1],
        [0, -1, 1],
        [1, -1, 1],
        [-1, 0, 1],
        [0, 0, 1],
        [1, 0, 1],
        [-1, 1, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.int64,
)


@njit
def apply_pbc(r: np.ndarray, L: float) -> None:
    """Aplica condiciones periódicas de frontera en [0, L) in-place (2D o 3D)."""
    N = r.shape[0]
    dim = r.shape[1]
    for i in range(N):
        for d in range(dim):
            val = r[i, d] % L
            if val < 0.0:
                val += L
            r[i, d] = val


@njit
def _compute_forces_naive_2d(
    r: np.ndarray, forces: np.ndarray, L: float, k: float, a: float
) -> None:
    """Respaldo O(N^2) en 2D para cajas demasiado pequeñas (M < 3 celdas por lado)."""
    N = r.shape[0]
    forces[:, :] = 0.0
    r_cut = 2.0 * a
    r_cut_sq = r_cut * r_cut
    half_L = 0.5 * L

    for i in range(N - 1):
        xi, yi = r[i, 0], r[i, 1]
        for j in range(i + 1, N):
            dx = r[j, 0] - xi
            dy = r[j, 1] - yi

            if dx > half_L:
                dx -= L
            elif dx < -half_L:
                dx += L
            if dy > half_L:
                dy -= L
            elif dy < -half_L:
                dy += L

            dist_sq = dx * dx + dy * dy
            if 0.0 < dist_sq < r_cut_sq:
                dist = np.sqrt(dist_sq)
                f_over_r = k * (r_cut - dist) / dist
                fx = f_over_r * dx
                fy = f_over_r * dy
                forces[i, 0] -= fx
                forces[i, 1] -= fy
                forces[j, 0] += fx
                forces[j, 1] += fy


@njit
def _compute_forces_naive_3d(
    r: np.ndarray, forces: np.ndarray, L: float, k: float, a: float
) -> None:
    """Respaldo O(N^2) en 3D para cajas demasiado pequeñas (M < 3 celdas por lado)."""
    N = r.shape[0]
    forces[:, :] = 0.0
    r_cut = 2.0 * a
    r_cut_sq = r_cut * r_cut
    half_L = 0.5 * L

    for i in range(N - 1):
        xi, yi, zi = r[i, 0], r[i, 1], r[i, 2]
        for j in range(i + 1, N):
            dx = r[j, 0] - xi
            dy = r[j, 1] - yi
            dz = r[j, 2] - zi

            if dx > half_L:
                dx -= L
            elif dx < -half_L:
                dx += L
            if dy > half_L:
                dy -= L
            elif dy < -half_L:
                dy += L
            if dz > half_L:
                dz -= L
            elif dz < -half_L:
                dz += L

            dist_sq = dx * dx + dy * dy + dz * dz
            if 0.0 < dist_sq < r_cut_sq:
                dist = np.sqrt(dist_sq)
                f_over_r = k * (r_cut - dist) / dist
                fx = f_over_r * dx
                fy = f_over_r * dy
                fz = f_over_r * dz
                forces[i, 0] -= fx
                forces[i, 1] -= fy
                forces[i, 2] -= fz
                forces[j, 0] += fx
                forces[j, 1] += fy
                forces[j, 2] += fz


@njit
def compute_forces_2d(
    r: np.ndarray,
    forces: np.ndarray,
    head: np.ndarray,
    lscl: np.ndarray,
    L: float,
    k: float,
    a: float,
    M: int,
) -> None:
    """
    Calcula fuerzas repulsivas F_ij = -k*(2a - r_ij)*r_hat_ij en 2D
    escribiendo directamente sobre `forces` usando Cell Lists con media capa.
    """
    if M < 3:
        _compute_forces_naive_2d(r, forces, L, k, a)
        return

    N = r.shape[0]
    forces[:, :] = 0.0
    head[:] = -1

    r_cut = 2.0 * a
    r_cut_sq = r_cut * r_cut
    half_L = 0.5 * L
    inv_cell = M / L

    # 1. Asignación de partículas a celdas (lista enlazada)
    for i in range(N):
        cx = int(np.floor(r[i, 0] * inv_cell)) % M
        cy = int(np.floor(r[i, 1] * inv_cell)) % M
        c_idx = cx * M + cy
        lscl[i] = head[c_idx]
        head[c_idx] = i

    # 2. Interacciones dentro de cada celda y con sus 4 celdas vecinas adelantadas
    for cx in range(M):
        for cy in range(M):
            c_idx = cx * M + cy
            i = head[c_idx]
            if i == -1:
                continue

            # Pares dentro de la misma celda
            while i != -1:
                xi, yi = r[i, 0], r[i, 1]
                j = lscl[i]
                while j != -1:
                    dx = r[j, 0] - xi
                    dy = r[j, 1] - yi

                    if dx > half_L:
                        dx -= L
                    elif dx < -half_L:
                        dx += L
                    if dy > half_L:
                        dy -= L
                    elif dy < -half_L:
                        dy += L

                    dist_sq = dx * dx + dy * dy
                    if 0.0 < dist_sq < r_cut_sq:
                        dist = np.sqrt(dist_sq)
                        f_over_r = k * (r_cut - dist) / dist
                        fx = f_over_r * dx
                        fy = f_over_r * dy
                        forces[i, 0] -= fx
                        forces[i, 1] -= fy
                        forces[j, 0] += fx
                        forces[j, 1] += fy
                    j = lscl[j]
                i = lscl[i]

            # Pares con las 4 celdas vecinas adelantadas
            for n_idx in range(4):
                ncx = (cx + _OFFSETS_2D[n_idx, 0]) % M
                ncy = (cy + _OFFSETS_2D[n_idx, 1]) % M
                nc_idx = ncx * M + ncy
                j_start = head[nc_idx]
                if j_start == -1:
                    continue

                i = head[c_idx]
                while i != -1:
                    xi, yi = r[i, 0], r[i, 1]
                    j = j_start
                    while j != -1:
                        dx = r[j, 0] - xi
                        dy = r[j, 1] - yi

                        if dx > half_L:
                            dx -= L
                        elif dx < -half_L:
                            dx += L
                        if dy > half_L:
                            dy -= L
                        elif dy < -half_L:
                            dy += L

                        dist_sq = dx * dx + dy * dy
                        if 0.0 < dist_sq < r_cut_sq:
                            dist = np.sqrt(dist_sq)
                            f_over_r = k * (r_cut - dist) / dist
                            fx = f_over_r * dx
                            fy = f_over_r * dy
                            forces[i, 0] -= fx
                            forces[i, 1] -= fy
                            forces[j, 0] += fx
                            forces[j, 1] += fy
                        j = lscl[j]
                    i = lscl[i]


@njit
def compute_forces_3d(
    r: np.ndarray,
    forces: np.ndarray,
    head: np.ndarray,
    lscl: np.ndarray,
    L: float,
    k: float,
    a: float,
    M: int,
) -> None:
    """
    Calcula fuerzas repulsivas F_ij = -k*(2a - r_ij)*r_hat_ij en 3D
    escribiendo directamente sobre `forces` usando Cell Lists con media capa.
    """
    if M < 3:
        _compute_forces_naive_3d(r, forces, L, k, a)
        return

    N = r.shape[0]
    forces[:, :] = 0.0
    head[:] = -1

    r_cut = 2.0 * a
    r_cut_sq = r_cut * r_cut
    half_L = 0.5 * L
    inv_cell = M / L
    M2 = M * M

    # 1. Asignación de partículas a celdas 3D
    for i in range(N):
        cx = int(np.floor(r[i, 0] * inv_cell)) % M
        cy = int(np.floor(r[i, 1] * inv_cell)) % M
        cz = int(np.floor(r[i, 2] * inv_cell)) % M
        c_idx = cx * M2 + cy * M + cz
        lscl[i] = head[c_idx]
        head[c_idx] = i

    # 2. Interacciones dentro de cada celda y con sus 13 celdas vecinas adelantadas
    for cx in range(M):
        for cy in range(M):
            for cz in range(M):
                c_idx = cx * M2 + cy * M + cz
                i = head[c_idx]
                if i == -1:
                    continue

                # Pares dentro de la misma celda
                while i != -1:
                    xi, yi, zi = r[i, 0], r[i, 1], r[i, 2]
                    j = lscl[i]
                    while j != -1:
                        dx = r[j, 0] - xi
                        dy = r[j, 1] - yi
                        dz = r[j, 2] - zi

                        if dx > half_L:
                            dx -= L
                        elif dx < -half_L:
                            dx += L
                        if dy > half_L:
                            dy -= L
                        elif dy < -half_L:
                            dy += L
                        if dz > half_L:
                            dz -= L
                        elif dz < -half_L:
                            dz += L

                        dist_sq = dx * dx + dy * dy + dz * dz
                        if 0.0 < dist_sq < r_cut_sq:
                            dist = np.sqrt(dist_sq)
                            f_over_r = k * (r_cut - dist) / dist
                            fx = f_over_r * dx
                            fy = f_over_r * dy
                            fz = f_over_r * dz
                            forces[i, 0] -= fx
                            forces[i, 1] -= fy
                            forces[i, 2] -= fz
                            forces[j, 0] += fx
                            forces[j, 1] += fy
                            forces[j, 2] += fz
                        j = lscl[j]
                    i = lscl[i]

                # Pares con las 13 celdas vecinas adelantadas
                for n_idx in range(13):
                    ncx = (cx + _OFFSETS_3D[n_idx, 0]) % M
                    ncy = (cy + _OFFSETS_3D[n_idx, 1]) % M
                    ncz = (cz + _OFFSETS_3D[n_idx, 2]) % M
                    nc_idx = ncx * M2 + ncy * M + ncz
                    j_start = head[nc_idx]
                    if j_start == -1:
                        continue

                    i = head[c_idx]
                    while i != -1:
                        xi, yi, zi = r[i, 0], r[i, 1], r[i, 2]
                        j = j_start
                        while j != -1:
                            dx = r[j, 0] - xi
                            dy = r[j, 1] - yi
                            dz = r[j, 2] - zi

                            if dx > half_L:
                                dx -= L
                            elif dx < -half_L:
                                dx += L
                            if dy > half_L:
                                dy -= L
                            elif dy < -half_L:
                                dy += L
                            if dz > half_L:
                                dz -= L
                            elif dz < -half_L:
                                dz += L

                            dist_sq = dx * dx + dy * dy + dz * dz
                            if 0.0 < dist_sq < r_cut_sq:
                                dist = np.sqrt(dist_sq)
                                f_over_r = k * (r_cut - dist) / dist
                                fx = f_over_r * dx
                                fy = f_over_r * dy
                                fz = f_over_r * dz
                                forces[i, 0] -= fx
                                forces[i, 1] -= fy
                                forces[i, 2] -= fz
                                forces[j, 0] += fx
                                forces[j, 1] += fy
                                forces[j, 2] += fz
                            j = lscl[j]
                        i = lscl[i]


class Collider:
    """
    Gestiona las fuerzas de repulsión y las ligaduras periódicas de un sistema
    ActiveBodies, preasignando la memoria de la Cell List una sola vez.
    """

    def __init__(self, bodies, k: float = 1.0):
        self.k = float(k)
        self.a = bodies.a
        self.L = bodies.L
        self.dim = bodies.dim
        self.r_cut = 2.0 * self.a

        self.M = int(np.floor(self.L / self.r_cut))
        n_cells = (self.M ** self.dim) if self.M >= 3 else 1

        self.head = np.full(n_cells, -1, dtype=np.int64)
        self.lscl = np.full(bodies.N, -1, dtype=np.int64)

    def compute_forces(self, bodies) -> None:
        """Actualiza bodies.forces in-place."""
        if self.dim == 2:
            compute_forces_2d(
                bodies.r, bodies.forces, self.head, self.lscl, self.L, self.k, self.a, self.M
            )
        else:
            compute_forces_3d(
                bodies.r, bodies.forces, self.head, self.lscl, self.L, self.k, self.a, self.M
            )

    def apply_boundaries(self, bodies) -> None:
        """Aplica condiciones periódicas de frontera sobre bodies.r in-place."""
        apply_pbc(bodies.r, self.L)