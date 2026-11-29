#!/usr/bin/env python3
"""
Fily & Marchetti, PRL 108, 235702 (2012). Discos blandos autopropulsados sin alineamiento.

Unidades: a = 1, tiempo en unidades de 10/(mu k)  ->  mu*k = 10 (en estas unidades).
Fuerza:  F_ij = k(2a - r) r_hat  (repulsiva, r < 2a).

Modos:
  eq2     : Ec. (2). dr/dt = muk*sum(F) + xi(t), xi = ruido OU, <xi xi> = (v0^2/2) exp(-nu_r |t|)
  eq1     : Ec. (1). dr/dt = v0 n(theta) + muk*sum(F),  dtheta/dt = eta, <eta eta> = 2 nu_r delta
  thermal : sistema termico equivalente. dr = muk*F dt + sqrt(2 D dt) N(0,1), D = 1 para kBT = k*delta^2 = 0.1
"""
import argparse, os
import numpy as np
from numba import njit


@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


@njit(cache=True)
def build_cells(x, y, L, nc):
    N = x.shape[0]
    head = -np.ones(nc * nc, dtype=np.int64)
    nxt = -np.ones(N, dtype=np.int64)
    for i in range(N):
        cx = int(x[i] / L * nc) % nc
        cy = int(y[i] / L * nc) % nc
        c = cx * nc + cy
        nxt[i] = head[c]
        head[c] = i
    return head, nxt


@njit(cache=True)
def forces(x, y, L, nc, muk, fx, fy):
    head, nxt = build_cells(x, y, L, nc)
    fx[:] = 0.0
    fy[:] = 0.0
    for cx in range(nc):
        for cy in range(nc):
            i = head[cx * nc + cy]
            while i >= 0:
                for ddx in range(-1, 2):
                    for ddy in range(-1, 2):
                        c = ((cx + ddx) % nc) * nc + ((cy + ddy) % nc)
                        j = head[c]
                        while j >= 0:
                            if j != i:
                                dx = x[i] - x[j]
                                dy = y[i] - y[j]
                                dx -= L * np.rint(dx / L)
                                dy -= L * np.rint(dy / L)
                                r2 = dx * dx + dy * dy
                                if r2 < 4.0 and r2 > 1e-24:
                                    r = np.sqrt(r2)
                                    f = muk * (2.0 - r) / r
                                    fx[i] += f * dx
                                    fy[i] += f * dy
                            j = nxt[j]
                i = nxt[i]


@njit(cache=True)
def _find(p, i):
    while p[i] != i:
        p[i] = p[p[i]]
        i = p[i]
    return i


@njit(cache=True)
def cluster_sizes(x, y, L, nc):
    """Cluster = componente conexa del grafo de solapamiento (r < 2a). Devuelve tamano por particula."""
    N = x.shape[0]
    head, nxt = build_cells(x, y, L, nc)
    p = np.arange(N)
    for cx in range(nc):
        for cy in range(nc):
            i = head[cx * nc + cy]
            while i >= 0:
                for ddx in range(-1, 2):
                    for ddy in range(-1, 2):
                        c = ((cx + ddx) % nc) * nc + ((cy + ddy) % nc)
                        j = head[c]
                        while j >= 0:
                            if j > i:
                                dx = x[i] - x[j]
                                dy = y[i] - y[j]
                                dx -= L * np.rint(dx / L)
                                dy -= L * np.rint(dy / L)
                                if dx * dx + dy * dy < 4.0:
                                    ri = _find(p, i)
                                    rj = _find(p, j)
                                    if ri != rj:
                                        p[ri] = rj
                            j = nxt[j]
                i = nxt[i]
    cnt = np.zeros(N, dtype=np.int64)
    for i in range(N):
        cnt[_find(p, i)] += 1
    out = np.empty(N, dtype=np.int64)
    for i in range(N):
        out[i] = cnt[_find(p, i)]
    return out


@njit(cache=True)
def relax(x, y, L, nc, muk, nsteps):
    """Elimina solapamientos grandes de la condicion inicial aleatoria (pasos acotados, sin ruido)."""
    N = x.shape[0]
    fx = np.zeros(N)
    fy = np.zeros(N)
    for _ in range(nsteps):
        forces(x, y, L, nc, muk, fx, fy)
        for i in range(N):
            dx = 0.01 * fx[i]
            dy = 0.01 * fy[i]
            d = np.sqrt(dx * dx + dy * dy)
            if d > 0.05:
                dx *= 0.05 / d
                dy *= 0.05 / d
            x[i] += dx
            y[i] += dy
            x[i] -= L * np.floor(x[i] / L)
            y[i] -= L * np.floor(y[i] / L)


@njit(cache=True)
def run_block(x, y, ox, oy, th, L, nc, muk, v0, nu, D, dt, nsteps, mode):
    N = x.shape[0]
    fx = np.zeros(N)
    fy = np.zeros(N)
    a = np.exp(-nu * dt)
    s_ou = v0 * np.sqrt(0.5 * (1.0 - a * a))
    s_th = np.sqrt(2.0 * D * dt)
    s_rot = np.sqrt(2.0 * nu * dt)
    for _ in range(nsteps):
        forces(x, y, L, nc, muk, fx, fy)
        for i in range(N):
            if mode == 0:      # Ec. (2): ruido OU
                ox[i] = a * ox[i] + s_ou * np.random.randn()
                oy[i] = a * oy[i] + s_ou * np.random.randn()
                x[i] += dt * (fx[i] + ox[i])
                y[i] += dt * (fy[i] + oy[i])
            elif mode == 1:    # Ec. (1)
                x[i] += dt * (fx[i] + v0 * np.cos(th[i]))
                y[i] += dt * (fy[i] + v0 * np.sin(th[i]))
                th[i] += s_rot * np.random.randn()
            else:              # termico
                x[i] += dt * fx[i] + s_th * np.random.randn()
                y[i] += dt * fy[i] + s_th * np.random.randn()
            x[i] -= L * np.floor(x[i] / L)
            y[i] -= L * np.floor(y[i] / L)


def write_frame(f, t, x, y, L, csize, N, ox, oy, th, mode, v0):
    frac = csize / N
    if mode == 0:
        px, py = (ox / v0, oy / v0) if v0 > 0 else (0 * ox, 0 * oy)
    elif mode == 1:
        px, py = np.cos(th), np.sin(th)
    else:
        px, py = np.zeros(N), np.zeros(N)
    f.write(f"ITEM: TIMESTEP\n{int(round(t * 1000))}\n")   # timestep = t*1000 (entero); el tiempo real esta en 'time'
    f.write(f"ITEM: NUMBER OF ATOMS\n{N}\n")
    f.write(f"ITEM: BOX BOUNDS pp pp pp\n0 {L:.8f}\n0 {L:.8f}\n-0.5 0.5\n")
    f.write("ITEM: ATOMS id type x y z radius cluster_size cluster_frac log_frac ox oy time\n")
    data = np.column_stack([
        np.arange(1, N + 1), np.ones(N, dtype=int), x, y, np.zeros(N), np.ones(N),
        csize, frac, np.log10(frac), px, py, np.full(N, t)])
    np.savetxt(f, data, fmt="%d %d %.6f %.6f %.1f %.2f %d %.6e %.6f %.5f %.5f %.3f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eq2", "eq1", "thermal"], default="eq2")
    ap.add_argument("--N", type=int, default=10000)
    ap.add_argument("--phi", type=float, default=0.7)
    ap.add_argument("--v0", type=float, default=1.0)
    ap.add_argument("--nu_r", type=float, default=5e-3)
    ap.add_argument("--D", type=float, default=1.0, help="solo modo thermal (kBT=0.1 <-> D=1)")
    ap.add_argument("--muk", type=float, default=10.0)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--t_end", type=float, default=20000.0)
    ap.add_argument("--dump_every", type=float, default=200.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="run")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    seed_rng(args.seed)
    rng = np.random.default_rng(args.seed)
    N = args.N
    L = np.sqrt(N * np.pi / args.phi)           # phi = N pi a^2 / L^2
    nc = max(3, int(L // 2.0))
    mode = {"eq2": 0, "eq1": 1, "thermal": 2}[args.mode]

    x = rng.uniform(0, L, N)
    y = rng.uniform(0, L, N)
    th = rng.uniform(0, 2 * np.pi, N)
    ox = rng.normal(0, args.v0 / np.sqrt(2), N)   # estado estacionario del OU
    oy = rng.normal(0, args.v0 / np.sqrt(2), N)
    relax(x, y, L, nc, args.muk, 3000)

    steps = int(round(args.dump_every / args.dt))
    nblocks = int(round(args.t_end / args.dump_every))
    print(f"L={L:.2f}, celdas={nc}, pasos/bloque={steps}, bloques={nblocks}, modo={args.mode}")
    with open(os.path.join(args.out, "traj.dump"), "w") as f, \
         open(os.path.join(args.out, "log.txt"), "w") as lg:
        lg.write("# t  largest_cluster_fraction  n_clusters\n")
        t = 0.0
        for b in range(nblocks + 1):
            cs = cluster_sizes(x, y, L, nc)
            write_frame(f, t, x, y, L, cs, N, ox, oy, th, mode, args.v0)
            f.flush()
            lg.write(f"{t:.1f} {cs.max()/N:.5f} {len(np.unique(cs))}\n")
            lg.flush()
            print(f"t={t:9.1f}  cluster mayor = {cs.max()/N:.4f}")
            if b < nblocks:
                run_block(x, y, ox, oy, th, L, nc, args.muk, args.v0, args.nu_r,
                          args.D, args.dt, steps, mode)
                t += args.dump_every


if __name__ == "__main__":
    main()