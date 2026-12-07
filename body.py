"""
Definición de los cuerpos, geometría de la caja y estado inicial
para partículas autopropulsadas en 2D y 3D.
"""

import numpy as np


def compute_box_length(N: int, phi: float, a: float = 1.0, dim: int = 2) -> float:
    """
    Calcula el lado L de la caja (cuadrada en 2D o cúbica en 3D) a partir del
    número de partículas N, la fracción de empaquetamiento phi y el radio a.
    """
    if N <= 0:
        raise ValueError("N debe ser un entero positivo.")
    if phi <= 0.0:
        raise ValueError("phi debe ser mayor que 0.")
    if dim == 2:
        return float(np.sqrt((np.pi * (a ** 2) * N) / phi))
    if dim == 3:
        return float(((4.0 * np.pi * (a ** 3) * N) / (3.0 * phi)) ** (1.0 / 3.0))
    raise ValueError("dim debe ser 2 o 3.")


class ActiveBodies:
    """
    Contenedor del estado físico y parámetros del conjunto de N discos (2D)
    o esferas (3D) autopropulsados.

    Almacena posiciones, orientaciones y fuerzas como arreglos contiguos
    float64 para pasarlos directamente a funciones @njit en Collider.py
    e Integrators.py sin sobrecosto de memoria.
    """

    def __init__(
        self,
        N: int,
        phi: float,
        a: float = 1.0,
        v0: float = 1.0,
        nu_r: float = 5e-3,
        mu: float = 1.0,
        D: float = 0.0,
        dim: int = 2,
        init_mode: str = "random",
        seed: int = 67,
    ):
        self.N = int(N)
        self.phi = float(phi)
        self.a = float(a)
        self.v0 = float(v0)
        self.nu_r = float(nu_r)
        self.mu = float(mu)
        self.D = float(D)
        self.dim = int(dim)
        self.seed = int(seed)

        self.L = compute_box_length(self.N, self.phi, a=self.a, dim=self.dim)

        rng = np.random.default_rng(self.seed)

        # Arreglos de estado (contiguos en memoria para Numba)
        self.r = self._init_positions(init_mode, rng)
        self.forces = np.zeros((self.N, self.dim), dtype=np.float64)

        # Orientación: ángulo theta en 2D; vector unitario nu en 3D
        if self.dim == 2:
            self.theta = np.ascontiguousarray(
                rng.uniform(0.0, 2.0 * np.pi, size=self.N), dtype=np.float64
            )
            self.nu = None
        else:
            self.theta = None
            self.nu = self._init_unit_vectors_3d(rng)

    def _init_positions(self, mode: str, rng: np.random.Generator) -> np.ndarray:
        """Inicializa posiciones en [0, L)^dim ('random' o 'lattice')."""
        if mode == "random":
            pos = rng.uniform(0.0, self.L, size=(self.N, self.dim))
            return np.ascontiguousarray(pos, dtype=np.float64)

        if mode == "lattice":
            # Malla regular con ligera perturbación: evita solapamientos extremos en phi altas
            n_side = int(np.ceil(self.N ** (1.0 / self.dim)))
            while n_side ** self.dim < self.N:
                n_side += 1

            spacing = self.L / n_side
            coords_1d = (np.arange(n_side) + 0.5) * spacing
            grids = np.meshgrid(*([coords_1d] * self.dim), indexing="ij")
            pts = np.column_stack([g.ravel() for g in grids])

            idx = rng.choice(pts.shape[0], size=self.N, replace=False)
            pos = pts[idx] + rng.uniform(-0.1 * spacing, 0.1 * spacing, size=(self.N, self.dim))
            pos = np.mod(pos, self.L)
            return np.ascontiguousarray(pos, dtype=np.float64)

        raise ValueError("init_mode debe ser 'random' o 'lattice'.")

    def _init_unit_vectors_3d(self, rng: np.random.Generator) -> np.ndarray:
        """Genera vectores unitarios isotrópicos sobre la esfera S^2."""
        v = rng.standard_normal(size=(self.N, 3))
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        # Evita división por cero si algún vector sale exactamente nulo
        zero_mask = norms[:, 0] == 0.0
        while np.any(zero_mask):
            v[zero_mask] = rng.standard_normal(size=(np.sum(zero_mask), 3))
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            zero_mask = norms[:, 0] == 0.0
        return np.ascontiguousarray(v / norms, dtype=np.float64)

    def get_orientations(self) -> np.ndarray:
        """
        Devuelve los vectores unitarios de propulsión (N, dim).
        Útil para exportar flechas/direcciones en Ovito.py o graficar.
        """
        if self.dim == 2:
            return np.column_stack((np.cos(self.theta), np.sin(self.theta)))
        return self.nu

    def __repr__(self) -> str:
        return (
            f"ActiveBodies(dim={self.dim}D, N={self.N}, phi={self.phi}, "
            f"L={self.L:.3f}, a={self.a}, v0={self.v0}, nu_r={self.nu_r}, "
            f"mu={self.mu}, D={self.D})"
        )