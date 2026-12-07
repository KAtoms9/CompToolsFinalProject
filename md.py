"""
Orquestador de la simulación de dinámica sobreamortiguada (2D y 3D).
Gestiona relajación inicial, muestreo de trayectorias, guardado en .npz,
exportación en vivo mediante callbacks (para Ovito.py) y barridos en paralelo.
"""

import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from body import ActiveBodies
from Collider import Collider
from Integrators import EulerMaruyama, get_integrator, seed_numba


def relax_system(
    bodies: ActiveBodies,
    collider: Collider,
    relax_steps: int = 300,
    dt_relax: float = 0.005,
) -> None:
    """
    Ejecuta pasos cortos pasivos (v0 = 0, sin ruido) para eliminar solapamientos
    iniciales fuertes antes de activar la autopropulsión.
    """
    if relax_steps <= 0:
        return

    orig_v0, orig_nu_r, orig_D = bodies.v0, bodies.nu_r, bodies.D
    try:
        bodies.v0 = 0.0
        bodies.nu_r = 0.0
        bodies.D = 0.0
        relax_int = EulerMaruyama(bodies, dt=dt_relax)
        relax_int.advance(bodies, collider, n_steps=relax_steps)
    finally:
        bodies.v0 = orig_v0
        bodies.nu_r = orig_nu_r
        bodies.D = orig_D


def save_simulation(path: str | Path, result: dict, compress: bool = False) -> Path:
    """
    Guarda el diccionario de resultados en un archivo .npz sin requerir pickle al leer.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {k: v for k, v in result.items() if v is not None}
    if compress:
        np.savez_compressed(out_path, **payload)
    else:
        np.savez(out_path, **payload)
    return out_path


def load_simulation(path: str | Path) -> dict:
    """Carga un archivo .npz generado por md.py y restaura los metadatos escalares."""
    scalar_keys = {
        "N",
        "dim",
        "seed",
        "L",
        "phi",
        "a",
        "k",
        "v0",
        "nu_r",
        "mu",
        "D",
        "dt",
        "integrator",
    }
    data = {}
    with np.load(path, allow_pickle=False) as f:
        for key in f.files:
            val = f[key]
            if key in scalar_keys:
                data[key] = val.item()
            else:
                data[key] = val
    return data


def run_simulation(
    N: int,
    phi: float,
    n_steps: int,
    dt: float = 0.01,
    v0: float = 1.0,
    nu_r: float = 5e-3,
    mu: float = 1.0,
    k: float = 1.0,
    a: float = 1.0,
    D: float = 0.0,
    dim: int = 2,
    integrator: str = "euler",
    init_mode: str = "lattice",
    relax_steps: int = 300,
    save_every: int = 200,
    seed: int = 42,
    save_path: Optional[str | Path] = None,
    save_dtype: np.dtype = np.float32,
    compress: bool = False,
    return_traj: bool = True,
    on_snapshot: Optional[Callable[[int, float, ActiveBodies], None]] = None,
    verbose: bool = True,
) -> dict:
    """
    Ejecuta una simulación completa de partículas autopropulsadas.

    Parámetros relevantes para memoria y OVITO:
    - save_dtype: np.float32 ahorra 50% de RAM y disco en corridas de N=10^5
      (la integración interna siempre corre en float64).
    - on_snapshot: callback opcional `fn(step, t, bodies)` que se ejecuta en cada
      muestreo (útil para escribir frames en vivo hacia Ovito.py sin acumular RAM).
    - return_traj: si es False junto con save_path, libera la trayectoria tras
      guardarla (recomendado en barridos paralelos grandes).
    """
    bodies = ActiveBodies(
        N=N,
        phi=phi,
        a=a,
        v0=v0,
        nu_r=nu_r,
        mu=mu,
        D=D,
        dim=dim,
        init_mode=init_mode,
        seed=seed,
    )
    collider = Collider(bodies, k=k)

    # Relajación inicial pasiva y semilla de Numba para la dinámica activa
    relax_system(bodies, collider, relax_steps=relax_steps)
    seed_numba(seed + 1)

    integ = get_integrator(integrator, bodies, dt=dt)

    keep_in_mem = return_traj or (save_path is not None)
    n_snaps = int(np.ceil(n_steps / save_every)) + 1

    if keep_in_mem:
        traj_r = np.empty((n_snaps, N, dim), dtype=save_dtype)
        times = np.empty(n_snaps, dtype=np.float64)
        if dim == 2:
            traj_theta = np.empty((n_snaps, N), dtype=save_dtype)
            traj_nu = None
        else:
            traj_theta = None
            traj_nu = np.empty((n_snaps, N, 3), dtype=save_dtype)

        traj_r[0] = bodies.r
        times[0] = 0.0
        if dim == 2:
            traj_theta[0] = bodies.theta
        else:
            traj_nu[0] = bodies.nu
    else:
        traj_r = traj_theta = traj_nu = times = None

    if on_snapshot is not None:
        on_snapshot(0, 0.0, bodies)

    t0 = time.perf_counter()
    snap_idx = 1
    step = 0
    log_interval = max(1, (n_snaps - 1) // 10)

    while step < n_steps:
        chunk = min(save_every, n_steps - step)
        integ.advance(bodies, collider, n_steps=chunk)
        step += chunk
        sim_time = step * dt

        if not np.isfinite(bodies.r).all():
            raise FloatingPointError(
                f"Inestabilidad numérica (NaN/Inf) en el paso {step} "
                f"(phi={phi}, dt={dt}, integrador={integ.name}). Reduce dt."
            )

        if keep_in_mem:
            traj_r[snap_idx] = bodies.r
            times[snap_idx] = sim_time
            if dim == 2:
                traj_theta[snap_idx] = bodies.theta
            else:
                traj_nu[snap_idx] = bodies.nu

        if on_snapshot is not None:
            on_snapshot(step, sim_time, bodies)

        if verbose and (snap_idx % log_interval == 0 or step == n_steps):
            elapsed = time.perf_counter() - t0
            pct = 100.0 * step / n_steps
            eta = elapsed * (n_steps - step) / step if step > 0 else 0.0
            print(
                f"[{dim}D | phi={phi:.3f} | {integ.name}] "
                f"{pct:5.1f}% | paso {step}/{n_steps} | "
                f"t={sim_time:.1f} | {elapsed:.1f}s (ETA {eta:.1f}s)",
                flush=True,
            )

        snap_idx += 1

    elapsed_total = time.perf_counter() - t0

    meta = {
        "L": bodies.L,
        "N": bodies.N,
        "phi": bodies.phi,
        "a": bodies.a,
        "k": collider.k,
        "v0": bodies.v0,
        "nu_r": bodies.nu_r,
        "mu": bodies.mu,
        "D": bodies.D,
        "dim": bodies.dim,
        "dt": dt,
        "integrator": integ.name,
        "seed": seed,
    }

    result = dict(meta)
    if keep_in_mem:
        result["r"] = traj_r[:snap_idx]
        result["times"] = times[:snap_idx]
        if dim == 2:
            result["theta"] = traj_theta[:snap_idx]
        else:
            result["nu"] = traj_nu[:snap_idx]

    saved_file = None
    if save_path is not None:
        saved_file = str(save_simulation(save_path, result, compress=compress))

    if not return_traj:
        return {**meta, "save_path": saved_file, "elapsed_sec": elapsed_total}

    result["save_path"] = saved_file
    result["elapsed_sec"] = elapsed_total
    return result


# =====================================================================
# Barridos en paralelo (seguro para Slackware + Numba usando 'spawn')
# =====================================================================


def _sweep_worker(kwargs: dict) -> dict:
    """Worker de nivel superior (picklable por 'spawn') para correr una densidad."""
    os.environ["OMP_NUM_THREADS"] = "1"
    return run_simulation(**kwargs)


def run_phi_sweep(
    phis: Iterable[float],
    out_dir: str | Path = "data",
    n_workers: Optional[int] = None,
    base_seed: int = 42,
    **sim_kwargs,
) -> list[dict]:
    """
    Lanza en paralelo un barrido de fracciones de empaquetamiento `phis`.
    Guarda cada corrida como un .npz independiente en `out_dir` y devuelve
    la lista de rutas y metadatos (sin saturar la RAM devolviendo trayectorias).
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    phi_list = [float(p) for p in phis]
    dim = sim_kwargs.get("dim", 2)
    N = sim_kwargs["N"]
    integ = sim_kwargs.get("integrator", "euler")

    tasks = []
    for idx, phi in enumerate(phi_list):
        fname = out_path / f"sim_{dim}D_N{N}_phi{phi:.3f}_{integ}.npz"
        cfg = dict(sim_kwargs)
        cfg.update(
            phi=phi,
            seed=base_seed + idx * 100,
            save_path=str(fname),
            return_traj=False,
        )
        tasks.append(cfg)

    if n_workers is None:
        n_workers = min(len(tasks), max(1, (os.cpu_count() or 2) - 1))

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        summaries = pool.map(_sweep_worker, tasks)

    return summaries