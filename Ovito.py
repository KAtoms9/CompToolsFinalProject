#!/usr/bin/env python3
"""
Animacion completa en OVITO de una corrida de sim_eq1.py.
Uso:  python animate_ovito.py act07 [act039 th07 ...]  [--dt 0.01] [--fps 15] [--size 900]
Cada argumento es una carpeta con traj.dump. Salida: <carpeta>.mp4 (y <carpeta>_frames/ con PNGs).
"""
import argparse, os, subprocess, shutil
from ovito.io import import_file
from ovito.modifiers import ColorCodingModifier, ExpressionSelectionModifier, AssignColorModifier
from ovito.vis import Viewport, TachyonRenderer, OpenGLRenderer, ColorLegendOverlay, TextLabelOverlay
from ovito.qt_compat import QtCore

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--dt", type=float, default=0.01, help="dt de la simulacion (t = TIMESTEP*dt)")
ap.add_argument("--fps", type=int, default=15)
ap.add_argument("--size", type=int, default=900)
ap.add_argument("--renderer", choices=["tachyon", "opengl"], default="tachyon",
                help="tachyon: CPU, siempre funciona. opengl: mas rapido, requiere OpenGL offscreen")
args = ap.parse_args()


def make_time_attribute(dt):
    def add_time(frame, data):
        data.attributes["t"] = float(data.attributes["Timestep"]) * dt
    return add_time


for d in args.dirs:
    dump = os.path.join(d, "traj.dump")
    pipe = import_file(dump)                       # carga TODOS los frames del dump
    nframes = pipe.source.num_frames
    print(f"{d}: {nframes} frames")

    # Caja de simulacion sin dibujar
    pipe.source.data.cell.vis.enabled = False

    # 1) Atributo de tiempo fisico t = TIMESTEP * dt
    pipe.modifiers.append(make_time_attribute(args.dt))

    # 2) Color por tamano de cluster (escala log de la Fig. 1: 1e-4 ... 1)
    cc = ColorCodingModifier(property="log_frac", start_value=-4.0, end_value=0.0,
                             gradient=ColorCodingModifier.Jet())
    pipe.modifiers.append(cc)

    # 3) Discos aislados en gris
    pipe.modifiers.append(ExpressionSelectionModifier(expression="cluster_size==1"))
    pipe.modifiers.append(AssignColorModifier(color=(0.6, 0.6, 0.6)))

    pipe.add_to_scene()

    # Vista 2D desde arriba
    vp = Viewport(type=Viewport.Type.Top)
    vp.zoom_all()

    # Overlays: barra de color y tiempo
    vp.overlays.append(ColorLegendOverlay(
        modifier=cc, title="log10( cluster size / N )",
        alignment=QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignBottom,
        orientation=QtCore.Qt.Orientation.Horizontal, font_size=0.05))
    vp.overlays.append(TextLabelOverlay(
        text="t = [t]", alignment=QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop,
        offset_x=0.02, offset_y=-0.02, font_size=0.05, text_color=(0, 0, 0)))

    renderer = TachyonRenderer() if args.renderer == "tachyon" else OpenGLRenderer()
    size = (args.size, args.size)

    # ---- Exporta MP4 directamente con OVITO (todos los frames) ----
    mp4 = f"{d}.mp4"
    try:
        vp.render_anim(filename=mp4, size=size, fps=args.fps, renderer=renderer,
                       background=(1, 1, 1), range=(0, nframes - 1))
        print(f"  -> {mp4}")
    except Exception as e:
        print(f"  Fallo la codificacion de video de OVITO ({e}).")
        print("  Renderizando PNGs y codificando con ffmpeg...")
        fdir = f"{d}_frames"
        os.makedirs(fdir, exist_ok=True)
        for fr in range(nframes):
            vp.render_image(filename=os.path.join(fdir, f"f{fr:05d}.png"), size=size,
                            frame=fr, renderer=renderer, background=(1, 1, 1))
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-framerate", str(args.fps),
                            "-i", os.path.join(fdir, "f%05d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4], check=True)
            print(f"  -> {mp4}")
        else:
            print(f"  ffmpeg no esta instalado: los PNG estan en {fdir}/")

    pipe.remove_from_scene()