#!/usr/bin/env python3
"""
Exportación a formato LAMMPS dump y renderizado de animaciones/imágenes en OVITO
para simulaciones 2D y 3D generadas por md.py y analizadas con Clusters.py.

Novedades respecto a la versión anterior:
  * La caja de simulación se dibuja como líneas a trozos (punteadas). OVITO no dibuja celdas
    discontinuas de forma nativa, así que se añaden al dump pequeñas esferas (type 2) que
    forman los segmentos; se colorean de negro en el pipeline y no afectan a la física.
  * La leyenda de color (log10 de tamaño de cúmulo / N) es vertical y está a la izquierda.
  * Cada video/imagen muestra N, phi, integrador y dimensión (más el tiempo t).

Uso por terminal:
  python Ovito.py data/2D_N1000/sim_2D_N1000_phi0.700_euler.npz [--fps 15] [--size 900] [--renderer tachyon]
  python Ovito.py data/2D_N1000/sim_2D_N1000_phi0.700_euler.npz --export-only
"""

import argparse
import io
import itertools
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from Clusters import find_clusters
from md import load_simulation

# Relación ancho/alto de los videos: deja márgenes laterales para la leyenda vertical.
ASPECT = 1.3

INTEGRATOR_LABELS = {"euler": "Euler-Maruyama", "heun": "Heun (RK2)"}


# =====================================================================
# Caja punteada (esferas pequeñas, type 2)
# =====================================================================


def _box_dash_points(L: float, dim: int, line_radius: float) -> np.ndarray:
    """
    Posiciones (M, 3) de las esferas que forman las aristas de la caja como segmentos
    (trazo = L/40 aprox., hueco = L/80). Cada arista empieza y termina en trazo, de modo que
    las esquinas quedan cerradas. 2D: 4 aristas en z=0. 3D: 12 aristas.
    """
    gap = L / 80.0
    dash0 = L / 40.0
    n = max(3, int(round((L + gap) / (dash0 + gap))))
    dash = (L - (n - 1) * gap) / n
    step = 0.7 * line_radius
    npts = max(2, int(np.ceil(dash / step)) + 1)

    s_one = np.concatenate(
        [np.linspace(k * (dash + gap), k * (dash + gap) + dash, npts) for k in range(n)]
    )

    pts = []
    for ax in range(dim):
        others = [i for i in range(dim) if i != ax]
        for combo in itertools.product((0.0, L), repeat=dim - 1):
            p = np.zeros((s_one.size, 3))
            p[:, ax] = s_one
            for o, c in zip(others, combo):
                p[:, o] = c
            pts.append(p)
    return np.vstack(pts)


def _info_label(sim: dict) -> str:
    """Texto con los parámetros de la simulación para superponer en el video."""
    integ = INTEGRATOR_LABELS.get(str(sim["integrator"]), str(sim["integrator"]))
    return f"N = {int(sim['N'])}   φ = {float(sim['phi']):.3f}   {integ}   ({int(sim['dim'])}D)"


# =====================================================================
# Exportación LAMMPS dump
# =====================================================================


def export_lammps_dump(
    sim_or_path: dict | str | Path,
    dump_path: str | Path,
    analysis: Optional[dict] = None,
    cutoff_factor: float = 1.0,
    frame_stride: int = 1,
    box_dashes: bool = True,
) -> Path:
    """
    Exporta una trayectoria (.npz o dict de md.py) a formato LAMMPS dump (.dump)
    compatible directamente con OVITO.

    Columnas exportadas por partícula:
      id type x y z radius mux muy muz cluster_id cluster_size log_frac

    type 1 = disco/esfera real; type 2 = esferas diminutas que dibujan la caja punteada
    (si `box_dashes=True`).

    Si `analysis` viene de `Clusters.analyze_trajectory(..., return_per_particle=True)`,
    reutiliza esos cúmulos sin recalcularlos; si no, los calcula frame a frame con
    `Clusters.find_clusters`.
    """
    sim = (
        load_simulation(sim_or_path)
        if isinstance(sim_or_path, (str, Path))
        else sim_or_path
    )

    out_path = Path(dump_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    traj_r = sim["r"][::frame_stride]
    times = sim["times"][::frame_stride]
    L = float(sim["L"])
    a = float(sim["a"])
    dt = float(sim["dt"])
    N = int(sim["N"])
    dim = int(sim["dim"])
    cutoff = 2.0 * a * float(cutoff_factor)

    if dim == 2:
        traj_theta = sim["theta"][::frame_stride]
        traj_nu = None
    else:
        traj_theta = None
        traj_nu = sim["nu"][::frame_stride]

    use_precomputed = (
        analysis is not None
        and "labels" in analysis
        and "particle_cluster_sizes" in analysis
        and analysis["labels"].shape[0] == traj_r.shape[0]
    )

    ids = np.arange(1, N + 1, dtype=np.int32)
    types = np.ones(N, dtype=np.int32)
    radii = np.full(N, a, dtype=np.float32)
    zeros_z = np.zeros(N, dtype=np.float32)

    z_bounds = f"{-a:.6f} {a:.6f}" if dim == 2 else f"0.000000 {L:.6f}"
    pbc_flags = "pp pp ff" if dim == 2 else "pp pp pp"
    header_cols = (
        "ITEM: ATOMS id type x y z radius mux muy muz cluster_id cluster_size log_frac\n"
    )
    fmt = "%d %d %.5f %.5f %.5f %.4f %.4f %.4f %.4f %d %d %.5f"

    # Caja punteada: se calcula una sola vez y se reescribe idéntica en cada frame
    border_txt = ""
    n_border = 0
    if box_dashes:
        line_radius = max(0.08, 0.0025 * L)
        bpts = _box_dash_points(L, dim, line_radius)
        n_border = bpts.shape[0]
        m = n_border
        btable = np.column_stack(
            (
                np.arange(N + 1, N + 1 + m),  # id
                np.full(m, 2),  # type
                bpts,  # x y z
                np.full(m, line_radius),  # radius
                np.zeros((m, 3)),  # mux muy muz
                np.full(m, -1),  # cluster_id
                np.zeros(m),  # cluster_size (0: no cuenta como monómero)
                np.full(m, -4.0),  # log_frac (se sobrescribe el color en el pipeline)
            )
        )
        buf = io.StringIO()
        np.savetxt(buf, btable, fmt=fmt)
        border_txt = buf.getvalue()

    with out_path.open("w", encoding="utf-8") as fh:
        for f_idx in range(traj_r.shape[0]):
            pos = traj_r[f_idx]
            timestep = int(round(float(times[f_idx]) / dt))

            if use_precomputed:
                labels = analysis["labels"][f_idx]
                p_sizes = analysis["particle_cluster_sizes"][f_idx]
            else:
                labels, _, p_sizes = find_clusters(pos, L=L, cutoff=cutoff)

            log_frac = np.log10(p_sizes.astype(np.float64) / N)

            if dim == 2:
                x, y, z = pos[:, 0], pos[:, 1], zeros_z
                mux = np.cos(traj_theta[f_idx])
                muy = np.sin(traj_theta[f_idx])
                muz = zeros_z
            else:
                x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
                mux, muy, muz = (
                    traj_nu[f_idx, :, 0],
                    traj_nu[f_idx, :, 1],
                    traj_nu[f_idx, :, 2],
                )

            fh.write(f"ITEM: TIMESTEP\n{timestep}\n")
            fh.write(f"ITEM: NUMBER OF ATOMS\n{N + n_border}\n")
            fh.write(f"ITEM: BOX BOUNDS {pbc_flags}\n")
            fh.write(f"0.000000 {L:.6f}\n")
            fh.write(f"0.000000 {L:.6f}\n")
            fh.write(f"{z_bounds}\n")
            fh.write(header_cols)

            table = np.column_stack(
                (ids, types, x, y, z, radii, mux, muy, muz, labels, p_sizes, log_frac)
            )
            np.savetxt(fh, table, fmt=fmt)
            if n_border:
                fh.write(border_txt)

    return out_path


# =====================================================================
# Suavizado de videos: frames intermedios y ventana de tiempo
# =====================================================================


def slice_time(sim: dict, t_range: tuple[float, float]) -> dict:
    """Recorta la trayectoria a los frames con t0 <= t <= t1 (reduce costo de render)."""
    t = np.asarray(sim["times"], dtype=np.float64)
    idx = np.where((t >= t_range[0]) & (t <= t_range[1]))[0]
    if idx.size < 2:
        raise ValueError(f"t_range={t_range} no contiene al menos 2 frames.")
    out = dict(sim)
    out["times"] = t[idx]
    out["r"] = sim["r"][idx]
    if int(sim["dim"]) == 2:
        out["theta"] = sim["theta"][idx]
    else:
        out["nu"] = sim["nu"][idx]
    return out


def interpolate_trajectory(sim: dict, subframes: int) -> dict:
    """
    Inserta `subframes - 1` frames entre cada par de frames guardados (todos los
    originales se conservan). Las posiciones se interpolan linealmente usando la
    imagen mínima periódica, así que una partícula que cruza la caja no "salta".
    La orientación 2D interpola el ángulo por el camino corto; en 3D se interpola y
    se renormaliza el vector. Es una aproximación visual (no recalcula la física):
    es buena aquí porque en 2 unidades de tiempo la dirección apenas cambia
    (sqrt(2*nu_r*dt) ~ 0.14 rad).
    """
    k = int(subframes)
    if k <= 1:
        return sim
    L = float(sim["L"])
    dim = int(sim["dim"])
    r = np.asarray(sim["r"], dtype=np.float64)
    t = np.asarray(sim["times"], dtype=np.float64)
    F, N = r.shape[0], r.shape[1]
    n_out = (F - 1) * k + 1

    r_out = np.empty((n_out, N, dim), dtype=np.float32)
    t_out = np.empty(n_out, dtype=np.float64)
    if dim == 2:
        th = np.asarray(sim["theta"], dtype=np.float64)
        o_out = np.empty((n_out, N), dtype=np.float32)
    else:
        nu = np.asarray(sim["nu"], dtype=np.float64)
        o_out = np.empty((n_out, N, 3), dtype=np.float32)

    for f in range(F - 1):
        d = r[f + 1] - r[f]
        d -= L * np.rint(d / L)
        if dim == 2:
            dth = (th[f + 1] - th[f] + np.pi) % (2 * np.pi) - np.pi
        for j in range(k):
            s = j / k
            o = f * k + j
            r_out[o] = np.mod(r[f] + s * d, L)
            t_out[o] = t[f] + s * (t[f + 1] - t[f])
            if dim == 2:
                o_out[o] = np.mod(th[f] + s * dth, 2 * np.pi)
            else:
                v = (1 - s) * nu[f] + s * nu[f + 1]
                o_out[o] = v / np.linalg.norm(v, axis=1, keepdims=True)
    r_out[-1] = np.mod(r[-1], L)
    t_out[-1] = t[-1]
    o_out[-1] = np.mod(th[-1], 2 * np.pi) if dim == 2 else nu[-1]

    out = dict(sim)
    out["r"], out["times"] = r_out, t_out
    if dim == 2:
        out["theta"] = o_out
    else:
        out["nu"] = o_out
    return out


# =====================================================================
# Exportación a extended XYZ (mismos colores y datos que el dump)
# =====================================================================


def export_xyz(
    sim_or_path: dict | str | Path,
    xyz_path: str | Path,
    cutoff_factor: float = 1.0,
    frame_stride: int = 1,
    box_dashes: bool = True,
    log_min: float = -4.0,
    log_max: float = 0.0,
) -> Path:
    """
    Exporta la trayectoria a *extended XYZ* (lo leen OVITO, ASE, VMD con plugin, etc.)
    con el mismo aspecto que los videos:

      * Color RGB por partícula = jet(log10(s/N)) en [log_min, log_max] (como la Fig. 1).
      * Monómeros aislados (cluster_size == 1) en gris (0.6, 0.6, 0.6).
      * Caja punteada como esferas diminutas (especie "B") en negro.
      * Radio, orientación (mux muy muz), cluster_id, cluster_size y log_frac.

    Cada frame lleva en su línea de comentario: Lattice, pbc, Time y Timestep, y
    `Properties=species:S:1:pos:R:3:radius:R:1:color:R:3:...`. `frame_stride=1` exporta
    todos los frames (el xyz no guarda fps: se fijan al reproducir).
    """
    import io

    import matplotlib

    sim = (
        load_simulation(sim_or_path)
        if isinstance(sim_or_path, (str, Path))
        else sim_or_path
    )
    out_path = Path(xyz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    traj_r = sim["r"][::frame_stride]
    times = sim["times"][::frame_stride]
    L = float(sim["L"])
    a = float(sim["a"])
    dt = float(sim["dt"])
    N = int(sim["N"])
    dim = int(sim["dim"])
    cutoff = 2.0 * a * float(cutoff_factor)
    Lz = 2.0 * a if dim == 2 else L
    pbc = "T T F" if dim == 2 else "T T T"

    if dim == 2:
        traj_theta = sim["theta"][::frame_stride]
    else:
        traj_nu = sim["nu"][::frame_stride]

    cmap = matplotlib.colormaps["jet"]
    gray = np.array([0.6, 0.6, 0.6])
    zeros = np.zeros(N)
    radii = np.full(N, a)
    fmt = "%s %.5f %.5f %.5f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %d %d %.5f"

    border_txt = ""
    n_border = 0
    if box_dashes:
        line_radius = max(0.08, 0.0025 * L)
        bpts = _box_dash_points(L, dim, line_radius)
        n_border = bpts.shape[0]
        buf = io.StringIO()
        for p in bpts:
            buf.write(
                f"B {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {line_radius:.4f} "
                f"0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 -1 0 -4.00000\n"
            )
        border_txt = buf.getvalue()

    props = (
        "species:S:1:pos:R:3:radius:R:1:color:R:3:"
        "mux:R:1:muy:R:1:muz:R:1:cluster_id:I:1:cluster_size:I:1:log_frac:R:1"
    )
    lattice = f'"{L:.6f} 0.0 0.0 0.0 {L:.6f} 0.0 0.0 0.0 {Lz:.6f}"'

    with out_path.open("w", encoding="utf-8") as fh:
        for f_idx in range(traj_r.shape[0]):
            pos = traj_r[f_idx]
            labels, _, p_sizes = find_clusters(pos, L=L, cutoff=cutoff)
            log_frac = np.log10(p_sizes.astype(np.float64) / N)

            rgb = cmap((log_frac - log_min) / (log_max - log_min))[:, :3]
            rgb[p_sizes == 1] = gray

            if dim == 2:
                x, y, z = pos[:, 0], pos[:, 1], zeros
                mux, muy, muz = np.cos(traj_theta[f_idx]), np.sin(traj_theta[f_idx]), zeros
            else:
                x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
                mux, muy, muz = traj_nu[f_idx, :, 0], traj_nu[f_idx, :, 1], traj_nu[f_idx, :, 2]

            t_val = float(times[f_idx])
            fh.write(f"{N + n_border}\n")
            fh.write(
                f"Lattice={lattice} Properties={props} pbc=\"{pbc}\" "
                f"Time={t_val:.4f} Timestep={int(round(t_val / dt))}\n"
            )
            for i in range(N):
                fh.write(
                    fmt
                    % ("C", x[i], y[i], z[i], radii[i], rgb[i, 0], rgb[i, 1], rgb[i, 2],
                       mux[i], muy[i], muz[i], labels[i], p_sizes[i], log_frac[i])
                    + "\n"
                )
            if n_border:
                fh.write(border_txt)

    return out_path


# =====================================================================
# Pipeline y viewport de OVITO
# =====================================================================


def _build_ovito_pipeline(
    dump_path: str | Path,
    dt: float,
    dim: int = 2,
    log_min: float = -4.0,
    log_max: float = 0.0,
):
    """Construye el pipeline de OVITO con colores por tamaño de cúmulo y etiqueta t."""
    from ovito.io import import_file
    from ovito.modifiers import (
        AssignColorModifier,
        ClearSelectionModifier,
        ColorCodingModifier,
        ExpressionSelectionModifier,
    )

    pipe = import_file(str(dump_path))

    # La celda nativa de OVITO solo admite líneas continuas: se oculta y se usa la
    # caja punteada (type 2) escrita en el dump.
    pipe.source.data.cell.vis.enabled = False

    # 1) Tiempo físico formateado
    def add_time(frame, data):
        t_val = float(data.attributes["Timestep"]) * dt
        data.attributes["t"] = t_val
        data.attributes["t_str"] = f"{t_val:.1f}"

    pipe.modifiers.append(add_time)

    # 2) Color por log10(cluster_size / N) como en la Fig. 1
    cc = ColorCodingModifier(
        property="log_frac",
        start_value=log_min,
        end_value=log_max,
        gradient=ColorCodingModifier.Jet(),
    )
    pipe.modifiers.append(cc)

    # 3) Monómeros aislados en gris (solo partículas reales, type 1)
    pipe.modifiers.append(
        ExpressionSelectionModifier(expression="ParticleType == 1 && cluster_size == 1")
    )
    pipe.modifiers.append(AssignColorModifier(color=(0.6, 0.6, 0.6)))
    pipe.modifiers.append(ClearSelectionModifier())

    # 4) Esferas de la caja punteada (type 2) en negro
    pipe.modifiers.append(ExpressionSelectionModifier(expression="ParticleType == 2"))
    pipe.modifiers.append(AssignColorModifier(color=(0.0, 0.0, 0.0)))
    pipe.modifiers.append(ClearSelectionModifier())

    return pipe, cc


def _image_size(size: int) -> tuple[int, int]:
    """(ancho, alto) en píxeles; `size` es el alto. El ancho extra aloja la leyenda."""
    return (int(round(ASPECT * size)), int(size))


def _build_viewport(
    pipe,
    cc_modifier,
    dim: int = 2,
    show_overlays: bool = True,
    info_text: Optional[str] = None,
    size: int = 900,
):
    """Configura la cámara (2D cenital o 3D perspectiva) y los overlays."""
    from ovito.qt_compat import QtCore
    from ovito.vis import ColorLegendOverlay, TextLabelOverlay, Viewport

    Align = QtCore.Qt.AlignmentFlag
    img_size = _image_size(size)

    if dim == 2:
        vp = Viewport(type=Viewport.Type.Top)
        vp.zoom_all(size=img_size)
        vp.fov *= 1.15  # pequeño margen para el texto superior
    else:
        vp = Viewport(type=Viewport.Type.Perspective)
        cell = pipe.source.data.cell
        L = float(cell[0, 0])
        center = (0.5 * L, 0.5 * L, 0.5 * L)
        vp.camera_pos = (1.8 * L, -1.3 * L, 1.4 * L)
        vp.camera_dir = (
            center[0] - vp.camera_pos[0],
            center[1] - vp.camera_pos[1],
            center[2] - vp.camera_pos[2],
        )
        vp.zoom_all(size=img_size)

    if show_overlays:
        # Leyenda de color vertical, pegada al borde izquierdo y centrada en vertical
        vp.overlays.append(
            ColorLegendOverlay(
                modifier=cc_modifier,
                title="log10( s / N )",
                alignment=Align.AlignLeft | Align.AlignVCenter,
                orientation=QtCore.Qt.Orientation.Vertical,
                offset_x=0.01,
                font_size=0.04,
            )
        )
        # Parámetros de la simulación (arriba a la izquierda)
        if info_text:
            vp.overlays.append(
                TextLabelOverlay(
                    text=info_text,
                    alignment=Align.AlignLeft | Align.AlignTop,
                    offset_x=0.01,
                    offset_y=-0.01,
                    font_size=0.035,
                    text_color=(0.0, 0.0, 0.0),
                )
            )
        # Tiempo (arriba a la derecha)
        vp.overlays.append(
            TextLabelOverlay(
                text="t = [t_str]",
                alignment=Align.AlignRight | Align.AlignTop,
                offset_x=-0.01,
                offset_y=-0.01,
                font_size=0.04,
                text_color=(0.0, 0.0, 0.0),
            )
        )

    return vp


def _get_renderer(renderer_name: str, dim: int = 2):
    from ovito.vis import OpenGLRenderer, TachyonRenderer

    if renderer_name == "opengl":
        return OpenGLRenderer()
    # En 2D desactivar ambient_occlusion acelera mucho Tachyon y evita sombras falsas
    return TachyonRenderer(ambient_occlusion=(dim == 3), shadows=(dim == 3))


def render_animation(
    dump_path: str | Path,
    out_mp4: str | Path,
    dt: float = 0.01,
    dim: int = 2,
    fps: int = 15,
    size: int = 900,
    renderer: str = "opengl",
    log_min: float = -4.0,
    log_max: float = 0.0,
    show_overlays: bool = True,
    info_text: Optional[str] = None,
    fallback_cpu: bool = False,
) -> Path:
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pipe, cc = _build_ovito_pipeline(
        dump_path, dt=dt, dim=dim, log_min=log_min, log_max=log_max
    )
    nframes = pipe.source.num_frames
    print(f"[OVITO] {dump_path}: {nframes} frames ({dim}D, {renderer})")

    pipe.add_to_scene()
    try:
        vp = _build_viewport(
            pipe, cc, dim=dim, show_overlays=show_overlays, info_text=info_text, size=size
        )
        rend = _get_renderer(renderer, dim=dim)
        res = _image_size(size)

        try:
            vp.render_anim(
                filename=str(out_path),
                size=res,
                fps=fps,
                renderer=rend,
                background=(1.0, 1.0, 1.0),
                range=(0, nframes - 1),
            )
            print(f"  -> {out_path}")
        except Exception as exc:
            fdir = out_path.with_name(f"{out_path.stem}_frames")
            fdir.mkdir(parents=True, exist_ok=True)

            # Verificar si el fallo es del códec MP4 o del contexto OpenGL/GPU
            try:
                vp.render_image(
                    filename=str(fdir / "f00000.png"),
                    size=res,
                    frame=0,
                    renderer=rend,
                    background=(1.0, 1.0, 1.0),
                )
                print(f"  GPU OK, pero falló el códec MP4 de OVITO ({exc}). Renderizando PNGs + ffmpeg...")
                start_fr = 1
            except Exception as gl_exc:
                if not fallback_cpu:
                    raise RuntimeError(
                        f"OpenGL/GPU no disponible en este entorno ({gl_exc}). "
                        "Si estás en Linux sin monitor, lanza Jupyter con: xvfb-run -a jupyter lab"
                    ) from gl_exc
                print(f"  OpenGL falló ({gl_exc}); cambiando a Tachyon (CPU)...")
                rend = _get_renderer("tachyon", dim=dim)
                start_fr = 0

            for fr in range(start_fr, nframes):
                vp.render_image(
                    filename=str(fdir / f"f{fr:05d}.png"),
                    size=res,
                    frame=fr,
                    renderer=rend,
                    background=(1.0, 1.0, 1.0),
                )

            if shutil.which("ffmpeg"):
                subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-framerate", str(fps),
                        "-i", str(fdir / "f%05d.png"),
                        "-c:v", "libx264",
                        "-pix_fmt", "yuv420p",
                        str(out_path),
                    ],
                    check=True,
                )
                shutil.rmtree(fdir, ignore_errors=True)
                print(f"  -> {out_path}")
            else:
                print(f"  ffmpeg no está instalado: los PNG quedaron en {fdir}/")
    finally:
        pipe.remove_from_scene()

    return out_path


def render_snapshot(
    dump_path: str | Path,
    out_png: str | Path,
    frame: int = -1,
    dt: float = 0.01,
    dim: int = 2,
    size: int = 1200,
    renderer: str = "tachyon",
    log_min: float = -4.0,
    log_max: float = 0.0,
    show_overlays: bool = True,
    info_text: Optional[str] = None,
) -> Path:
    """
    Renderiza un solo frame en alta resolución (ideal para incluir figuras tipo
    Fig. 1 en el informe o en Final.ipynb). `frame=-1` toma el último snapshot.
    """
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pipe, cc = _build_ovito_pipeline(
        dump_path, dt=dt, dim=dim, log_min=log_min, log_max=log_max
    )
    nframes = pipe.source.num_frames
    target_frame = nframes - 1 if frame < 0 else frame

    pipe.add_to_scene()
    try:
        vp = _build_viewport(
            pipe, cc, dim=dim, show_overlays=show_overlays, info_text=info_text, size=size
        )
        rend = _get_renderer(renderer, dim=dim)
        vp.render_image(
            filename=str(out_path),
            size=_image_size(size),
            frame=target_frame,
            renderer=rend,
            background=(1.0, 1.0, 1.0),
        )
    finally:
        pipe.remove_from_scene()

    return out_path


# =====================================================================
# Centrado en el cúmulo final (video sin saltos del cúmulo grande)
# =====================================================================


def circular_cm(coords: np.ndarray, L: float) -> np.ndarray:
    """Centro de masa circular en un toro [0, L)^d."""
    angles = (2.0 * np.pi / L) * coords
    mean_angle = np.arctan2(
        np.sin(angles).mean(axis=0),
        np.cos(angles).mean(axis=0),
    ) % (2.0 * np.pi)
    return mean_angle * (L / (2.0 * np.pi))


def center_trajectory_on_final_cluster(
    sim: dict,
    cutoff_factor: float = 1.02,
) -> dict:
    """
    Devuelve una copia ligera de `sim` con todas las posiciones desplazadas
    rígidamente (mod L) para que el cúmulo más grande del último frame quede
    en el centro de la caja. No altera distancias ni física.
    """
    L = float(sim["L"])
    cutoff = 2.0 * float(sim["a"]) * cutoff_factor
    last_pos = sim["r"][-1]

    # Identificar las partículas del cúmulo más grande en el último frame
    labels, sizes, _ = find_clusters(last_pos, L=L, cutoff=cutoff)
    biggest_id = int(np.argmax(sizes))
    cm = circular_cm(last_pos[labels == biggest_id], L=L)

    # Desplazamiento fijo para todos los frames (video fluido, sin saltos)
    shift = 0.5 * L - cm
    sim_centered = dict(sim)
    sim_centered["r"] = np.mod(sim["r"] + shift, L)
    return sim_centered


def export_and_render(
    npz_path: str | Path,
    out_dir: Optional[str | Path] = None,
    cutoff_factor: float = 1.0,
    frame_stride: int = 1,
    fps: int = 15,
    size: int = 900,
    renderer: str = "tachyon",
    export_only: bool = False,
    max_frames: Optional[int] = None,
    center: bool = False,
    also_xyz: bool = False,
    subframes: int = 1,
    t_range: Optional[tuple[float, float]] = None,
    keep_dump: bool = True,
) -> tuple[Path, Optional[Path]]:
    """
    Atajo de un paso: toma un .npz de md.py, genera el .dump con cúmulos y
    renderiza el .mp4 (salvo que `export_only=True`).

    - max_frames: si se indica, aumenta el stride para que el video tenga <= max_frames frames.
    - center: centra la trayectoria en el cúmulo más grande final (sufijo `_centered`).
    - also_xyz: además escribe un .xyz con colores (mismos frames que el video).
    - subframes: k>1 inserta k-1 frames interpolados entre cada par (video más fluido).
    - t_range: (t0, t1) renderiza solo esa ventana de tiempo simulado.
    - keep_dump: False borra el .dump (pesa cientos de MB o GB) tras renderizar el video.
    El video incluye N, phi, integrador y dimensión en la esquina superior izquierda.
    """
    npz = Path(npz_path)
    sim = load_simulation(npz)
    target_dir = Path(out_dir) if out_dir is not None else npz.parent
    suffix = ("_centered" if center else "") + (f"_x{int(subframes)}" if int(subframes) > 1 else "") + ("_win" if t_range is not None else "")
    dump_file = target_dir / f"{npz.stem}{suffix}.dump"

    if t_range is not None:
        sim = slice_time(sim, t_range)

    if center:
        sim = center_trajectory_on_final_cluster(sim, cutoff_factor=max(cutoff_factor, 1.02))

    if int(subframes) > 1:
        sim = interpolate_trajectory(sim, int(subframes))

    stride = int(frame_stride)
    if max_frames is not None:
        n_frames = sim["r"].shape[0]
        stride = max(stride, int(np.ceil(n_frames / max_frames)))

    export_lammps_dump(sim, dump_file, cutoff_factor=cutoff_factor, frame_stride=stride)
    print(f"[EXPORT] -> {dump_file}")

    if also_xyz:
        xyz_file = export_xyz(sim, target_dir / f"{npz.stem}{suffix}.xyz",
                              cutoff_factor=cutoff_factor, frame_stride=stride)
        print(f"[EXPORT] -> {xyz_file}")

    if export_only:
        return dump_file, None

    mp4_file = target_dir / f"{npz.stem}{suffix}.mp4"
    render_animation(
        dump_file,
        mp4_file,
        dt=float(sim["dt"]),
        dim=int(sim["dim"]),
        fps=fps,
        size=size,
        renderer=renderer,
        info_text=_info_label(sim),
    )
    if not keep_dump:
        try:
            dump_file.unlink()
        except OSError as exc:  # no debe tumbar un video ya renderizado
            print(f"  No se pudo borrar {dump_file}: {exc}")
    return dump_file, mp4_file


def _cli():
    ap = argparse.ArgumentParser(
        description="Exporta y renderiza simulaciones (.npz o .dump) en OVITO."
    )
    ap.add_argument(
        "inputs",
        nargs="+",
        help="Archivos .npz (de md.py), archivos .dump o carpetas con traj.dump",
    )
    ap.add_argument("--dt", type=float, default=0.01, help="dt (solo si entras .dump)")
    ap.add_argument("--dim", type=int, choices=[2, 3], default=2, help="dim (solo .dump)")
    ap.add_argument("--label", type=str, default=None, help="texto de parámetros (solo .dump)")
    ap.add_argument("--stride", type=int, default=1, help="Exportar 1 de cada N frames")
    ap.add_argument("--max-frames", type=int, default=None, help="Tope de frames del video")
    ap.add_argument("--center", action="store_true", help="Centrar en el cúmulo final")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--size", type=int, default=900, help="Alto en píxeles")
    ap.add_argument(
        "--renderer",
        choices=["tachyon", "opengl"],
        default="tachyon",
        help="tachyon: CPU sin pantalla. opengl: más rápido si hay GPU/offscreen.",
    )
    ap.add_argument(
        "--export-only",
        action="store_true",
        help="Solo genera el .dump para abrirlo manualmente en OVITO GUI.",
    )
    ap.add_argument(
        "--snapshot-only",
        action="store_true",
        help="Renderiza solo el último frame en PNG en lugar de video completo.",
    )
    args = ap.parse_args()

    for raw in args.inputs:
        p = Path(raw)
        if p.suffix == ".npz":
            if args.snapshot_only:
                sim = load_simulation(p)
                dump_file = p.with_suffix(".dump")
                export_lammps_dump(sim, dump_file, frame_stride=args.stride)
                render_snapshot(
                    dump_file,
                    p.with_suffix(".png"),
                    frame=-1,
                    dt=float(sim["dt"]),
                    dim=int(sim["dim"]),
                    size=args.size,
                    renderer=args.renderer,
                    info_text=_info_label(sim),
                )
            else:
                export_and_render(
                    p,
                    frame_stride=args.stride,
                    max_frames=args.max_frames,
                    center=args.center,
                    fps=args.fps,
                    size=args.size,
                    renderer=args.renderer,
                    export_only=args.export_only,
                )
        else:
            dump_file = p / "traj.dump" if p.is_dir() else p
            base = p if p.is_dir() else p.with_suffix("")
            if args.snapshot_only:
                render_snapshot(
                    dump_file,
                    f"{base}.png",
                    frame=-1,
                    dt=args.dt,
                    dim=args.dim,
                    size=args.size,
                    renderer=args.renderer,
                    info_text=args.label,
                )
            else:
                render_animation(
                    dump_file,
                    f"{base}.mp4",
                    dt=args.dt,
                    dim=args.dim,
                    fps=args.fps,
                    size=args.size,
                    renderer=args.renderer,
                    info_text=args.label,
                )


if __name__ == "__main__":
    _cli()
