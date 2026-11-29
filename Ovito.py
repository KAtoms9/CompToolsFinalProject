#!/usr/bin/env python3
"""
Exportación a formato LAMMPS dump y renderizado de animaciones/imágenes en OVITO
para simulaciones 2D y 3D generadas por md.py y analizadas con Clusters.py.

Uso por terminal:
  python Ovito.py data/sim_2D_N10000_phi0.700_euler.npz [--fps 15] [--size 900] [--renderer tachyon]
  python Ovito.py data/sim_2D_N10000_phi0.700_euler.npz --export-only
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from Clusters import find_clusters
from md import load_simulation


def export_lammps_dump(
    sim_or_path: dict | str | Path,
    dump_path: str | Path,
    analysis: Optional[dict] = None,
    cutoff_factor: float = 1.0,
    frame_stride: int = 1,
) -> Path:
    """
    Exporta una trayectoria (.npz o dict de md.py) a formato LAMMPS dump (.dump)
    compatible directamente con OVITO.

    Columnas exportadas por partícula:
      id x y z radius mux muy muz cluster_id cluster_size log_frac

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
    radii = np.full(N, a, dtype=np.float32)
    zeros_z = np.zeros(N, dtype=np.float32)

    z_bounds = f"{-a:.6f} {a:.6f}" if dim == 2 else f"0.000000 {L:.6f}"
    pbc_flags = "pp pp ff" if dim == 2 else "pp pp pp"
    header_cols = (
        "ITEM: ATOMS id x y z radius mux muy muz cluster_id cluster_size log_frac\n"
    )
    fmt = "%d %.5f %.5f %.5f %.4f %.4f %.4f %.4f %d %d %.5f"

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
            fh.write(f"ITEM: NUMBER OF ATOMS\n{N}\n")
            fh.write(f"ITEM: BOX BOUNDS {pbc_flags}\n")
            fh.write(f"0.000000 {L:.6f}\n")
            fh.write(f"0.000000 {L:.6f}\n")
            fh.write(f"{z_bounds}\n")
            fh.write(header_cols)

            table = np.column_stack(
                (ids, x, y, z, radii, mux, muy, muz, labels, p_sizes, log_frac)
            )
            np.savetxt(fh, table, fmt=fmt)

    return out_path


def _build_ovito_pipeline(
    dump_path: str | Path,
    dt: float,
    dim: int = 2,
    log_min: float = -4.0,
    log_max: float = 0.0,
    show_box: Optional[bool] = None,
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

    # Caja visible en 3D, oculta en 2D por defecto
    box_vis = (dim == 3) if show_box is None else show_box
    pipe.source.data.cell.vis.enabled = box_vis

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

    # 3) Monómeros aislados en gris y limpieza de selección
    pipe.modifiers.append(ExpressionSelectionModifier(expression="cluster_size == 1"))
    pipe.modifiers.append(AssignColorModifier(color=(0.6, 0.6, 0.6)))
    pipe.modifiers.append(ClearSelectionModifier())

    return pipe, cc


def _build_viewport(
    pipe,
    cc_modifier,
    dim: int = 2,
    show_overlays: bool = True,
):
    """Configura la cámara (2D cenital o 3D perspectiva) y los overlays."""
    from ovito.qt_compat import QtCore
    from ovito.vis import ColorLegendOverlay, TextLabelOverlay, Viewport

    if dim == 2:
        vp = Viewport(type=Viewport.Type.Top)
        vp.zoom_all()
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
        vp.zoom_all()

    if show_overlays:
        vp.overlays.append(
            ColorLegendOverlay(
                modifier=cc_modifier,
                title="log10( cluster size / N )",
                alignment=QtCore.Qt.AlignmentFlag.AlignHCenter
                | QtCore.Qt.AlignmentFlag.AlignBottom,
                orientation=QtCore.Qt.Orientation.Horizontal,
                font_size=0.045,
            )
        )
        vp.overlays.append(
            TextLabelOverlay(
                text="t = [t_str]",
                alignment=QtCore.Qt.AlignmentFlag.AlignLeft
                | QtCore.Qt.AlignmentFlag.AlignTop,
                offset_x=0.02,
                offset_y=-0.02,
                font_size=0.05,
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
    renderer: str = "tachyon",
    log_min: float = -4.0,
    log_max: float = 0.0,
    show_overlays: bool = True,
) -> Path:
    """
    Renderiza todos los frames de `dump_path` en un video MP4 usando OVITO.
    Si falla el codificador integrado, renderiza PNGs y usa ffmpeg si existe.
    """
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pipe, cc = _build_ovito_pipeline(
        dump_path, dt=dt, dim=dim, log_min=log_min, log_max=log_max
    )
    nframes = pipe.source.num_frames
    print(f"[OVITO] {dump_path}: {nframes} frames ({dim}D, {renderer})")

    pipe.add_to_scene()
    try:
        vp = _build_viewport(pipe, cc, dim=dim, show_overlays=show_overlays)
        rend = _get_renderer(renderer, dim=dim)
        res = (size, size)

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
            print(f"  Falló la codificación MP4 de OVITO ({exc}).")
            print("  Renderizando PNGs y codificando con ffmpeg...")
            fdir = out_path.with_name(f"{out_path.stem}_frames")
            fdir.mkdir(parents=True, exist_ok=True)
            for fr in range(nframes):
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
                        "ffmpeg",
                        "-y",
                        "-framerate",
                        str(fps),
                        "-i",
                        str(fdir / "f%05d.png"),
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(out_path),
                    ],
                    check=True,
                )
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
        vp = _build_viewport(pipe, cc, dim=dim, show_overlays=show_overlays)
        rend = _get_renderer(renderer, dim=dim)
        vp.render_image(
            filename=str(out_path),
            size=(size, size),
            frame=target_frame,
            renderer=rend,
            background=(1.0, 1.0, 1.0),
        )
    finally:
        pipe.remove_from_scene()

    return out_path


def export_and_render(
    npz_path: str | Path,
    out_dir: Optional[str | Path] = None,
    cutoff_factor: float = 1.0,
    frame_stride: int = 1,
    fps: int = 15,
    size: int = 900,
    renderer: str = "tachyon",
    export_only: bool = False,
) -> tuple[Path, Optional[Path]]:
    """
    Atajo de un paso: toma un .npz de md.py, genera el .dump con cúmulos y
    renderiza el .mp4 (salvo que `export_only=True`).
    """
    npz = Path(npz_path)
    sim = load_simulation(npz)
    target_dir = Path(out_dir) if out_dir is not None else npz.parent
    dump_file = target_dir / f"{npz.stem}.dump"

    export_lammps_dump(
        sim, dump_file, cutoff_factor=cutoff_factor, frame_stride=frame_stride
    )
    print(f"[EXPORT] -> {dump_file}")

    if export_only:
        return dump_file, None

    mp4_file = target_dir / f"{npz.stem}.mp4"
    render_animation(
        dump_file,
        mp4_file,
        dt=float(sim["dt"]),
        dim=int(sim["dim"]),
        fps=fps,
        size=size,
        renderer=renderer,
    )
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
    ap.add_argument("--stride", type=int, default=1, help="Exportar 1 de cada N frames")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--size", type=int, default=900)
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
                )
            else:
                export_and_render(
                    p,
                    frame_stride=args.stride,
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
                )


if __name__ == "__main__":
    _cli()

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
    labels, sizes, _ = Clusters.find_clusters(last_pos, L=L, cutoff=cutoff)
    biggest_id = int(np.argmax(sizes))
    cm = circular_cm(last_pos[labels == biggest_id], L=L)

    # Desplazamiento fijo para todos los frames (video fluido, sin saltos)
    shift = 0.5 * L - cm
    sim_centered = dict(sim)
    sim_centered["r"] = np.mod(sim["r"] + shift, L)
    return sim_centered