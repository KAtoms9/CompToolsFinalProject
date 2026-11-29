"""
Detección y análisis estadístico de cúmulos en 2D y 3D con condiciones
periódicas de frontera usando SciPy (cKDTree + connected_components).
"""

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from md import load_simulation


def _wrap_for_kdtree(r: np.ndarray, L: float) -> np.ndarray:
    """
    Convierte posiciones a float64 y las garantiza estrictamente en [0, L).
    Evita errores de frontera en cKDTree(boxsize=L) cuando la trayectoria se
    guardó en float32 y un valor cercano a L se redondea exactamente a L.
    """
    r64 = np.mod(np.asarray(r, dtype=np.float64), float(L))
    r64[r64 >= L] = 0.0
    return r64


def find_clusters(
    r: np.ndarray,
    L: float,
    cutoff: float,
    sort_by_size: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Identifica todos los cúmulos conectados en un snapshot (2D o 3D).

    Dos partículas pertenecen al mismo cúmulo si su distancia mínima periódica
    satisface r_ij <= cutoff (típicamente 2*a para contacto/solapamiento).

    Retorna:
    - labels: (N,) int32, ID del cúmulo al que pertenece cada partícula.
              Si sort_by_size=True, el ID 0 es siempre el cúmulo más grande.
    - cluster_sizes: (n_clusters,) int32, tamaño de cada cúmulo único.
    - particle_cluster_sizes: (N,) int32, tamaño del cúmulo de cada partícula
                              (listo para colorear en OVITO).
    """
    r_wrapped = _wrap_for_kdtree(r, L)
    N = r_wrapped.shape[0]

    tree = cKDTree(r_wrapped, boxsize=float(L))
    pairs = tree.query_pairs(r=float(cutoff), output_type="ndarray")

    if pairs.shape[0] == 0:
        labels = np.arange(N, dtype=np.int32)
        cluster_sizes = np.ones(N, dtype=np.int32)
        particle_cluster_sizes = np.ones(N, dtype=np.int32)
        return labels, cluster_sizes, particle_cluster_sizes

    ones = np.ones(pairs.shape[0], dtype=np.int8)
    adj = csr_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(N, N))

    n_clusters, raw_labels = connected_components(
        csgraph=adj, directed=False, return_labels=True
    )
    raw_sizes = np.bincount(raw_labels, minlength=n_clusters).astype(np.int32)

    if sort_by_size:
        order = np.argsort(-raw_sizes)
        inv_order = np.empty(n_clusters, dtype=np.int32)
        inv_order[order] = np.arange(n_clusters, dtype=np.int32)
        labels = inv_order[raw_labels]
        cluster_sizes = raw_sizes[order]
    else:
        labels = raw_labels.astype(np.int32, copy=False)
        cluster_sizes = raw_sizes

    particle_cluster_sizes = cluster_sizes[labels]
    return labels, cluster_sizes, particle_cluster_sizes


def frame_observables(
    cluster_sizes: np.ndarray,
    N: int,
    min_cluster_size: int = 10,
) -> dict:
    """
    Calcula observables escalares de agregación para un snapshot:
    - largest_size: tamaño del cúmulo más grande S_max.
    - largest_fraction: fracción de partículas en el cúmulo más grande (S_max / N).
    - n_clusters: número total de cúmulos (incluyendo monómeros).
    - mean_size: tamaño medio por cúmulo <s> = N / n_clusters.
    - weighted_mean_size: tamaño medio pesado por partícula <s^2>/<s> = sum(s^2) / N.
    - clustered_fraction: fracción de partículas en cúmulos de tamaño >= min_cluster_size.
    """
    s = cluster_sizes.astype(np.int64, copy=False)
    largest = int(s.max()) if s.size > 0 else 0
    clustered = int(s[s >= min_cluster_size].sum()) if s.size > 0 else 0

    return {
        "largest_size": largest,
        "largest_fraction": largest / N,
        "n_clusters": int(s.size),
        "mean_size": float(N / s.size) if s.size > 0 else 0.0,
        "weighted_mean_size": float(np.sum(s * s) / N),
        "clustered_fraction": clustered / N,
    }


def analyze_trajectory(
    sim_or_path: dict | str | Path,
    cutoff_factor: float = 1.0,
    min_cluster_size: int = 10,
    return_per_particle: bool = False,
    frame_stride: int = 1,
) -> dict:
    """
    Analiza la evolución temporal de cúmulos a lo largo de una simulación.

    Parámetros:
    - sim_or_path: diccionario retornado por md.run_simulation() o ruta a un .npz.
    - cutoff_factor: multiplicador sobre el diámetro 2*a (1.0 = solapamiento estricto;
                     ej. 1.02 si quieren incluir contactos rasantes).
    - min_cluster_size: umbral mínimo para `clustered_fraction`.
    - return_per_particle: si es True, incluye `labels` y `particle_cluster_sizes`
                           de forma (n_frames, N) para pasarlos directo a Ovito.py.
    - frame_stride: analiza 1 de cada `frame_stride` snapshots.
    """
    sim = (
        load_simulation(sim_or_path)
        if isinstance(sim_or_path, (str, Path))
        else sim_or_path
    )

    traj_r = sim["r"][::frame_stride]
    times = sim["times"][::frame_stride]
    L = float(sim["L"])
    a = float(sim["a"])
    N = int(sim["N"])
    cutoff = 2.0 * a * float(cutoff_factor)

    n_frames = traj_r.shape[0]
    largest_size = np.empty(n_frames, dtype=np.int32)
    largest_fraction = np.empty(n_frames, dtype=np.float64)
    n_clusters = np.empty(n_frames, dtype=np.int32)
    mean_size = np.empty(n_frames, dtype=np.float64)
    weighted_mean_size = np.empty(n_frames, dtype=np.float64)
    clustered_fraction = np.empty(n_frames, dtype=np.float64)
    all_cluster_sizes: list[np.ndarray] = []

    if return_per_particle:
        labels_traj = np.empty((n_frames, N), dtype=np.int32)
        psizes_traj = np.empty((n_frames, N), dtype=np.int32)
    else:
        labels_traj = None
        psizes_traj = None

    for f_idx in range(n_frames):
        labels, c_sizes, p_sizes = find_clusters(traj_r[f_idx], L=L, cutoff=cutoff)
        obs = frame_observables(c_sizes, N=N, min_cluster_size=min_cluster_size)

        largest_size[f_idx] = obs["largest_size"]
        largest_fraction[f_idx] = obs["largest_fraction"]
        n_clusters[f_idx] = obs["n_clusters"]
        mean_size[f_idx] = obs["mean_size"]
        weighted_mean_size[f_idx] = obs["weighted_mean_size"]
        clustered_fraction[f_idx] = obs["clustered_fraction"]
        all_cluster_sizes.append(c_sizes)

        if return_per_particle:
            labels_traj[f_idx] = labels
            psizes_traj[f_idx] = p_sizes

    out = {
        "times": times,
        "N": N,
        "phi": float(sim["phi"]),
        "L": L,
        "dim": int(sim["dim"]),
        "cutoff": cutoff,
        "largest_size": largest_size,
        "largest_fraction": largest_fraction,
        "n_clusters": n_clusters,
        "mean_size": mean_size,
        "weighted_mean_size": weighted_mean_size,
        "clustered_fraction": clustered_fraction,
        "cluster_sizes_per_frame": all_cluster_sizes,
    }

    if return_per_particle:
        out["labels"] = labels_traj
        out["particle_cluster_sizes"] = psizes_traj

    return out


def compute_csd(
    analysis: dict,
    start_frac: float = 0.5,
    log_bins: Optional[int] = None,
) -> dict:
    """
    Calcula la distribución de tamaños de cúmulo (CSD) promediada en estado
    estacionario (por defecto usando la segunda mitad de la trayectoria).

    Retorna:
    - s: tamaños de cúmulo (o centros geométricos de bin si `log_bins` no es None).
    - p_cluster: probabilidad P(s) de que un cúmulo elegido al azar tenga tamaño s.
    - p_particle: fracción de partículas en cúmulos de tamaño s, s*P(s)/<s>.
    - counts: conteo acumulado de cúmulos en cada tamaño o bin.
    """
    frames = analysis["cluster_sizes_per_frame"]
    start_idx = int(len(frames) * start_frac)
    steady_frames = frames[start_idx:]
    if not steady_frames:
        steady_frames = frames

    all_sizes = np.concatenate(steady_frames)
    total_clusters = all_sizes.size
    total_particles = float(all_sizes.sum())

    if log_bins is None:
        s_vals, counts = np.unique(all_sizes, return_counts=True)
        p_cluster = counts / total_clusters
        p_particle = (s_vals * counts) / total_particles
        return {
            "s": s_vals.astype(np.float64),
            "counts": counts,
            "p_cluster": p_cluster,
            "p_particle": p_particle,
        }

    s_max = int(all_sizes.max())
    edges = np.unique(
        np.geomspace(1.0, max(2.0, s_max + 1.0), num=log_bins + 1).astype(np.int64)
    )
    if edges[-1] <= s_max:
        edges = np.append(edges, s_max + 1)

    counts, edges = np.histogram(all_sizes, bins=edges)
    widths = np.diff(edges).astype(np.float64)
    centers = np.sqrt(edges[:-1] * (edges[1:] - 1.0 + 1e-12))

    # Densidad de probabilidad normalizada por ancho de bin logarítmico
    mask = counts > 0
    p_cluster = counts / (total_clusters * widths)
    particle_weights, _ = np.histogram(all_sizes, bins=edges, weights=all_sizes)
    p_particle = particle_weights / (total_particles * widths)

    return {
        "s": centers[mask],
        "counts": counts[mask],
        "p_cluster": p_cluster[mask],
        "p_particle": p_particle[mask],
        "edges": edges,
    }


def analyze_phi_sweep(
    npz_paths: Iterable[str | Path],
    cutoff_factor: float = 1.0,
    min_cluster_size: int = 10,
    steady_start_frac: float = 0.5,
) -> dict:
    """
    Resume un barrido de densidades (.npz generados por md.run_phi_sweep)
    calculando medias y desviaciones estándar en estado estacionario para cada phi.
    """
    rows = []
    for path in npz_paths:
        res = analyze_trajectory(
            path,
            cutoff_factor=cutoff_factor,
            min_cluster_size=min_cluster_size,
            return_per_particle=False,
        )
        n_frames = res["times"].size
        s0 = min(n_frames - 1, int(n_frames * steady_start_frac))

        rows.append(
            {
                "phi": res["phi"],
                "largest_fraction_mean": float(res["largest_fraction"][s0:].mean()),
                "largest_fraction_std": float(res["largest_fraction"][s0:].std()),
                "clustered_fraction_mean": float(
                    res["clustered_fraction"][s0:].mean()
                ),
                "clustered_fraction_std": float(res["clustered_fraction"][s0:].std()),
                "weighted_mean_size_mean": float(
                    res["weighted_mean_size"][s0:].mean()
                ),
                "weighted_mean_size_std": float(res["weighted_mean_size"][s0:].std()),
                "path": str(path),
            }
        )

    rows.sort(key=lambda d: d["phi"])
    return {
        key: np.array([r[key] for r in rows]) if key != "path" else [r[key] for r in rows]
        for key in rows[0]
    }