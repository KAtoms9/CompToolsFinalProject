"""
Análisis complementario para reproducir las figuras de Fily & Marchetti (PRL 108, 235702, 2012):

  * MSD (Fig. 3): desplazamiento cuadrático medio con trayectorias desenvueltas (unwrapped),
    promedio sobre partículas y orígenes de tiempo, ajuste de caminata aleatoria persistente
    (PRW) para obtener v_e(phi) y D_e(phi), y la figura con sus dos insets.
  * Último frame: guardado en un .npz ligero (posiciones, orientaciones, cúmulos) y mapeo con
    SciPy + Matplotlib (estilo Fig. 1 y mapa de densidad local).

Funciona en 2D y 3D. No modifica ningún otro módulo del proyecto.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

from Clusters import find_clusters

# =====================================================================
# Utilidades de carga
# =====================================================================

_SCALARS = ("N", "dim", "seed", "L", "phi", "a", "k", "v0", "nu_r", "mu", "D", "dt", "integrator")


def _load(sim_or_path, keys: Optional[Iterable[str]] = None) -> dict:
    """Carga un .npz de md.py (solo las claves pedidas + escalares) o devuelve el dict tal cual."""
    if isinstance(sim_or_path, dict):
        return sim_or_path
    out = {}
    with np.load(sim_or_path, allow_pickle=False) as f:
        wanted = set(_SCALARS) | set(keys or f.files)
        for key in f.files:
            if key in wanted:
                val = f[key]
                out[key] = val.item() if val.ndim == 0 else val
    return out


# =====================================================================
# MSD
# =====================================================================


def unwrap_positions(r: np.ndarray, L: float) -> tuple[np.ndarray, float]:
    """
    Reconstruye trayectorias continuas (sin saltos periódicos) a partir de posiciones
    envueltas en [0, L) usando la imagen mínima entre frames consecutivos.

    Es válido mientras una partícula se mueva menos de L/2 entre dos frames guardados
    (v0 * dt_frame << L/2). Devuelve (u, paso_max) con u de forma (F, N, dim) en float64.
    """
    r64 = np.asarray(r, dtype=np.float64)
    d = np.diff(r64, axis=0)
    d -= L * np.rint(d / L)
    max_step = float(np.abs(d).max()) if d.size else 0.0
    u = np.empty_like(r64)
    u[0] = r64[0]
    np.cumsum(d, axis=0, out=u[1:])
    u[1:] += r64[0]
    return u, max_step


def compute_msd(
    sim_or_path,
    n_lags: int = 60,
    origin_stride: int = 1,
    t_origin_min: float = 0.0,
) -> dict:
    """
    MSD de partícula marcada, <|r(t0+t) - r(t0)|^2>, promediado sobre las N partículas y
    sobre los orígenes de tiempo t0 >= t_origin_min (cada `origin_stride` frames).

    Los lags son enteros espaciados logarítmicamente (en unidades de frames guardados).
    También devuelve `msd_t0`: el MSD respecto al primer frame (un solo origen).
    """
    sim = _load(sim_or_path, keys=("r", "times"))
    L = float(sim["L"])
    times = np.asarray(sim["times"], dtype=np.float64)
    u, max_step = unwrap_positions(sim["r"], L)
    F, N, dim = u.shape

    if max_step > 0.25 * L:
        warnings.warn(
            f"Paso máximo entre frames = {max_step:.2f} > L/4 = {0.25 * L:.2f}: "
            "el desenvuelto puede fallar. Reduce save_every.",
            RuntimeWarning,
        )

    dtf = (times[-1] - times[0]) / (F - 1)
    i0 = int(np.ceil(t_origin_min / dtf))
    max_lag = F - 1 - i0
    if max_lag < 2:
        raise ValueError("t_origin_min demasiado grande: no quedan frames para el MSD.")

    lags = np.unique(np.round(np.geomspace(1, max_lag, n_lags)).astype(np.int64))
    msd = np.empty(lags.size)
    n_orig = np.empty(lags.size, dtype=np.int64)
    s = max(1, int(origin_stride))
    for k, m in enumerate(lags):
        d = u[i0 + m : F : s] - u[i0 : F - m : s]
        msd[k] = np.mean(np.sum(d * d, axis=-1))
        n_orig[k] = d.shape[0]

    disp0 = u - u[0]
    msd_t0 = np.mean(np.sum(disp0 * disp0, axis=-1), axis=1)

    return {
        "t": lags * dtf,
        "msd": msd,
        "n_origins": n_orig,
        "t0_times": times - times[0],
        "msd_t0": msd_t0,
        "N": int(sim["N"]),
        "phi": float(sim["phi"]),
        "dim": int(sim["dim"]),
        "L": L,
        "v0": float(sim["v0"]),
        "nu_r": float(sim["nu_r"]),
        "integrator": str(sim["integrator"]),
        "max_step": max_step,
    }


def prw_msd(t, v_e: float, lam_e: float):
    """
    MSD de una caminata aleatoria persistente (válido en 2D y 3D):
        MSD(t) = (2 v_e^2 / lam_e) * [ t + (exp(-lam_e t) - 1) / lam_e ]
    con lam_e = (dim-1) * nu_r  (2D: nu_r ; 3D: 2 nu_r). En 2D coincide con
    4 D_e [t + (e^{-nu t} - 1)/nu],  D_e = v_e^2 / (2 nu)  (paper, Fig. 3).
    """
    t = np.asarray(t, dtype=np.float64)
    return (2.0 * v_e**2 / lam_e) * (t + np.expm1(-lam_e * t) / lam_e)


def fit_prw(t, msd, dim: int, v0: float, nu_r: float) -> dict:
    """Ajusta (v_e, lam_e) del PRW al MSD (mínimos cuadrados en log-log) y calcula D_e."""
    t = np.asarray(t, dtype=np.float64)
    msd = np.asarray(msd, dtype=np.float64)
    ok = (t > 0) & (msd > 0)
    lam0 = (dim - 1) * nu_r

    def resid(p):
        return np.log(prw_msd(t[ok], np.exp(p[0]), np.exp(p[1]))) - np.log(msd[ok])

    sol = least_squares(resid, x0=[np.log(v0), np.log(lam0)])
    v_e, lam_e = np.exp(sol.x)
    return {
        "v_e": float(v_e),
        "lam_e": float(lam_e),
        "D_e": float(v_e**2 / (dim * lam_e)),
        "rms_log_resid": float(np.sqrt(np.mean(sol.fun**2))),
    }


def msd_sweep(
    npz_paths: Iterable,
    n_lags: int = 60,
    origin_stride: int = 1,
    t_origin_min: float = 0.0,
) -> list[dict]:
    """MSD + ajuste PRW para cada .npz de un barrido en phi. Devuelve la lista ordenada por phi."""
    rows = []
    for p in npz_paths:
        res = compute_msd(p, n_lags=n_lags, origin_stride=origin_stride, t_origin_min=t_origin_min)
        res.update(fit_prw(res["t"], res["msd"], res["dim"], res["v0"], res["nu_r"]))
        lam0 = (res["dim"] - 1) * res["nu_r"]
        res["D0"] = res["v0"] ** 2 / (res["dim"] * lam0)
        res["path"] = str(p)
        rows.append(res)
    rows.sort(key=lambda d: d["phi"])
    return rows


def plot_msd(
    results: list[dict],
    phi_c: float = 0.4,
    title: Optional[str] = None,
    show_fit: bool = True,
    figsize=(8.5, 6.0),
):
    """
    Réplica de la Fig. 3 del paper: MSD vs t en log-log para cada phi, rectas de pendiente 2
    (balístico, v0^2 t^2) y 1 (difusivo, 2 d D0 t), e insets con D_e(phi)/D0 y v_e(phi)/v0.
    Sobre v_e/v0 se ajusta v_e = v0 (1 - lambda * phi) usando los phi < phi_c.

    Devuelve (fig, ax, info) con info = {"lambda": ..., "phi_star": 1/(2 lambda)}.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    dim = results[0]["dim"]
    v0, nu_r, D0 = results[0]["v0"], results[0]["nu_r"], results[0]["D0"]
    lam0 = (dim - 1) * nu_r
    phis = np.array([r["phi"] for r in results])

    cmap = LinearSegmentedColormap.from_list(
        "fily", ["#00a000", "#8fd000", "#f0e000", "#ff9000", "#ff2000", "#a000a0", "#3030c0"]
    )
    if dim == 2:
        vmin, vmax = min(0.1, phis.min()), max(0.8, phis.max())
    else:
        vmin, vmax = phis.min(), phis.max()
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=figsize)
    for r in results:
        c = cmap(norm(r["phi"]))
        ax.loglog(r["t"], r["msd"], "-", color=c, lw=1.6, label=f"{r['phi']:g}")
        if show_fit:
            ax.loglog(r["t"], prw_msd(r["t"], r["v_e"], r["lam_e"]), ":", color="k", lw=0.7)

    t_all = np.concatenate([r["t"] for r in results])
    tmin, tmax = t_all.min(), t_all.max()
    t_b = np.geomspace(tmin, min(tmax, 0.5 / lam0), 20)
    ax.loglog(t_b, v0**2 * t_b**2, "k-", lw=1.2)
    ax.text(t_b[len(t_b) // 3], 2.5 * v0**2 * t_b[len(t_b) // 3] ** 2, "pendiente 2", rotation=40, fontsize=9)
    t_d0 = max(tmin, 2.0 / lam0)
    if t_d0 < tmax:  # el régimen difusivo solo se dibuja si la corrida llega hasta ahí
        t_d = np.geomspace(t_d0, tmax, 20)
        ax.loglog(t_d, 2 * dim * D0 * t_d, "k-", lw=1.2)
        ax.text(t_d[len(t_d) // 2], 0.3 * 2 * dim * D0 * t_d[len(t_d) // 2], "pendiente 1", rotation=25, fontsize=9)
    ax.set_xlim(tmin * 0.9, tmax * 1.1)

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"Desplazamiento cuadrático medio $\langle[\Delta r(t)]^2\rangle$")
    ttl = title or f"MSD, {dim}D, N={results[0]['N']}, {results[0]['integrator']}"
    ax.set_title(ttl)
    ax.grid(alpha=0.25, which="both")
    leg = ax.legend(title=r"$\phi$", loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    leg._legend_box.align = "left"

    # --- Insets ---
    De = np.array([r["D_e"] for r in results]) / D0
    ve = np.array([r["v_e"] for r in results]) / v0
    colors = [cmap(norm(p)) for p in phis]

    ax_D = ax.inset_axes([0.07, 0.60, 0.26, 0.30])
    ax_D.scatter(phis, De, c=colors, s=18, edgecolor="k", linewidth=0.4)
    ax_D.set_ylim(0, 1.05)
    ax_D.set_ylabel(r"$D_e/D_0$", fontsize=8)
    ax_D.set_xlabel(r"$\phi$", fontsize=8, labelpad=0)
    ax_D.tick_params(labelsize=7)

    ax_v = ax.inset_axes([0.64, 0.10, 0.26, 0.28])
    ax_v.scatter(phis, ve, c=colors, s=18, edgecolor="k", linewidth=0.4)
    ax_v.set_ylim(0, 1.05)
    ax_v.set_ylabel(r"$v_e/v_0$", fontsize=8)
    ax_v.set_xlabel(r"$\phi$", fontsize=8, labelpad=0)
    ax_v.tick_params(labelsize=7)

    info = {"lambda": np.nan, "phi_star": np.nan}
    mask = phis < phi_c
    if mask.sum() >= 2:
        # v_e = v0 (1 - lambda phi)  ->  regresión por el origen en (1 - ve) = lambda * phi
        lam_fit = float(np.sum(phis[mask] * (1 - ve[mask])) / np.sum(phis[mask] ** 2))
        info = {"lambda": lam_fit, "phi_star": 1.0 / (2.0 * lam_fit)}
        xx = np.linspace(0, phis.max(), 50)
        ax_v.plot(xx, 1 - lam_fit * xx, "k--", lw=0.8)
        ax_v.text(0.05, 0.08, rf"$\lambda\approx{lam_fit:.2f}$", transform=ax_v.transAxes, fontsize=7)

    fig.tight_layout()
    return fig, ax, info


# =====================================================================
# Último frame: guardado y mapeo (SciPy + Matplotlib)
# =====================================================================


def save_last_frame(sim_or_path, out_path: Optional[str | Path] = None, cutoff_factor: float = 1.02) -> Path:
    """
    Guarda el último frame de una simulación en un .npz ligero `<nombre>_last.npz` con:
    posiciones `r` (float64), orientaciones `orient` (N, dim), cúmulos (labels, tamaño por
    partícula, log10(s/N)) calculados con SciPy y los metadatos de la simulación.
    """
    sim = _load(sim_or_path, keys=("r", "times", "theta", "nu"))
    L, a, N, dim = float(sim["L"]), float(sim["a"]), int(sim["N"]), int(sim["dim"])
    r = np.asarray(sim["r"][-1], dtype=np.float64)

    labels, sizes, psizes = find_clusters(r, L=L, cutoff=2.0 * a * cutoff_factor)
    if dim == 2:
        th = np.asarray(sim["theta"][-1], dtype=np.float64)
        orient = np.column_stack((np.cos(th), np.sin(th)))
    else:
        orient = np.asarray(sim["nu"][-1], dtype=np.float64)

    if out_path is None:
        if isinstance(sim_or_path, (str, Path)):
            p = Path(sim_or_path)
            out_path = p.with_name(f"{p.stem}_last.npz")
        else:
            raise ValueError("Indica out_path cuando entregas un dict.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        out_path,
        r=r,
        orient=orient,
        labels=labels,
        particle_cluster_sizes=psizes,
        log_frac=np.log10(psizes / N),
        t=float(np.asarray(sim["times"])[-1]),
        cutoff_factor=cutoff_factor,
        **{k: sim[k] for k in _SCALARS if k in sim},
    )
    return out_path


def load_last_frame(path: str | Path) -> dict:
    """Carga un `_last.npz` (escalares como tipos de Python)."""
    out = {}
    with np.load(path, allow_pickle=False) as f:
        for key in f.files:
            val = f[key]
            out[key] = val.item() if val.ndim == 0 else val
    return out


def _cluster_colors(last: dict, log_min: float = -4.0, cmap_name: str = "jet"):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    norm = Normalize(vmin=log_min, vmax=0.0)
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(norm(last["log_frac"]))
    colors[last["particle_cluster_sizes"] == 1] = (0.6, 0.6, 0.6, 1.0)  # discos aislados
    return colors, cmap, norm


def plot_last_frame(
    last: dict,
    ax=None,
    log_min: float = -4.0,
    slab_width: Optional[float] = None,
    colorbar: bool = True,
    title: Optional[str] = None,
):
    """
    Mapa del último frame estilo Fig. 1: discos de radio a coloreados por log10(tamaño de
    cúmulo / N); los discos aislados salen en gris. En 3D dibuja una rebanada central de
    espesor `slab_width` (por defecto 4a) proyectada sobre el plano xy.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import EllipseCollection
    from matplotlib.patches import Rectangle

    L, a, dim = float(last["L"]), float(last["a"]), int(last["dim"])
    r = last["r"]
    colors, cmap, norm = _cluster_colors(last, log_min)

    sel = np.ones(r.shape[0], dtype=bool)
    if dim == 3:
        w = 4.0 * a if slab_width is None else slab_width
        sel = np.abs(r[:, 2] - 0.5 * L) <= 0.5 * w

    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 6.4))
    # los discos del fondo (z menor) primero en 3D
    order = np.argsort(r[sel, 2]) if dim == 3 else np.arange(sel.sum())
    xy = r[sel][order][:, :2]
    ec = EllipseCollection(
        widths=2 * a, heights=2 * a, angles=0.0, units="xy",
        facecolors=colors[sel][order], edgecolors="none",
        offsets=xy, offset_transform=ax.transData,
    )
    ax.add_collection(ec)
    ax.add_patch(Rectangle((0, 0), L, L, fill=False, ls="--", lw=0.9, ec="k"))
    ax.set_xlim(-0.02 * L, 1.02 * L)
    ax.set_ylim(-0.02 * L, 1.02 * L)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    extra = "" if dim == 2 else f" (rebanada z, {sel.sum()} part.)"
    ax.set_title(title or f"{dim}D  N={last['N']}  φ={last['phi']:.3f}  {last['integrator']}{extra}", fontsize=10)

    if colorbar:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(r"$\log_{10}$(tamaño cúmulo / N)", fontsize=8)
    return ax


def local_density_map(last: dict, sigma: Optional[float] = None, cell: Optional[float] = None) -> dict:
    """
    Fracción de empaquetamiento local phi_loc(r): histograma de posiciones suavizado con un
    filtro gaussiano periódico (scipy.ndimage.gaussian_filter, mode='wrap'), multiplicado por
    el volumen de una partícula. Devuelve el campo y su extensión.
    """
    L, a, dim = float(last["L"]), float(last["a"]), int(last["dim"])
    sigma = 3.0 * a if sigma is None else sigma
    cell = 0.5 * a if cell is None else cell
    nb = int(min(max(16, round(L / cell)), 600 if dim == 2 else 128))
    cell = L / nb
    H, _ = np.histogramdd(last["r"] % L, bins=[nb] * dim, range=[(0.0, L)] * dim)
    rho = gaussian_filter(H, sigma=sigma / cell, mode="wrap") / cell**dim
    vol = np.pi * a**2 if dim == 2 else 4.0 / 3.0 * np.pi * a**3
    return {"phi_loc": rho * vol, "L": L, "dim": dim, "nb": nb}


def plot_density_map(last: dict, ax=None, vmax: Optional[float] = None, sigma: Optional[float] = None):
    """Mapa de φ_local (en 3D, el corte central z = L/2)."""
    import matplotlib.pyplot as plt

    dm = local_density_map(last, sigma=sigma)
    field = dm["phi_loc"] if dm["dim"] == 2 else dm["phi_loc"][:, :, dm["nb"] // 2]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 6.4))
    im = ax.imshow(field.T, origin="lower", extent=[0, dm["L"], 0, dm["L"]], cmap="viridis",
                   vmin=0, vmax=vmax or max(1.0, float(field.max())))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"φ local  (φ global = {last['phi']:.3f})", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=r"$\phi_{loc}$")
    return ax


def plot_last_frame_gallery(last_paths: Iterable, ncols: int = 4, with_density: bool = False, panel: float = 3.6):
    """Galería de últimos frames (uno por phi). Con with_density=True añade una fila de φ_local."""
    import matplotlib.pyplot as plt

    lasts = sorted((load_last_frame(p) for p in last_paths), key=lambda d: d["phi"])
    n = len(lasts)
    nrows = int(np.ceil(n / ncols))
    mult = 2 if with_density else 1
    fig, axes = plt.subplots(nrows * mult, ncols, figsize=(panel * ncols, panel * nrows * mult), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, last in enumerate(lasts):
        row, col = divmod(i, ncols)
        ax = axes[row * mult, col]
        ax.axis("on")
        plot_last_frame(last, ax=ax, colorbar=False, title=f"φ = {last['phi']:g}")
        if with_density:
            ax2 = axes[row * mult + 1, col]
            ax2.axis("on")
            plot_density_map(last, ax=ax2)
    fig.tight_layout()
    return fig
