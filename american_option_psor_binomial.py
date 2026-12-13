"""Person 3: American put.
Binomial benchmark, explicit / implicit / Crank-Nicolson schemes with PSOR,
convergence studies, complementarity checks, Greeks and exercise boundary.
Run:  python person3_american.py      (needs numpy, matplotlib)
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K, r, sigma, T, SMAX = 100.0, 0.1, 0.2, 0.25, 300.0
THETA = {"explicit": 0.0, "implicit": 1.0, "cn": 0.5}    # weight of the new time level
NAME = {"explicit": "Explicit", "implicit": "Implicit", "cn": "Crank-Nicolson"}


# ---------------- binomial benchmark ----------------
def binomial_put(S0, N, boundary=False):
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt)); d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    j = np.arange(N + 1)
    V = np.maximum(K - S0 * u**j * d**(N - j), 0.0)
    times, bnd = [], []
    for n in range(N - 1, -1, -1):
        j = np.arange(n + 1)
        S = S0 * u**j * d**(n - j)
        cont = disc * (p * V[1:] + (1 - p) * V[:-1])
        V = np.maximum(K - S, cont)
        if boundary:
            ex = np.where((K - S > 0) & (K - S >= cont))[0]
            if len(ex):
                times.append(n * dt); bnd.append(S[ex[-1]])
    if boundary:
        return float(V[0]), np.array(times[::-1]), np.array(bnd[::-1])
    return float(V[0])


# ---------------- finite differences ----------------
def coefficients(M):
    """L V_i = lo*V_{i-1} + mid*V_i + up*V_{i+1} at interior nodes."""
    i = np.arange(1, M, dtype=float)
    lo = 0.5 * sigma**2 * i**2 - 0.5 * r * i
    mid = -sigma**2 * i**2 - r
    up = 0.5 * sigma**2 * i**2 + 0.5 * r * i
    return lo, mid, up


def best_omega(a, b, c):
    """SOR estimate 2/(1+sqrt(1-rho^2)), rho = Jacobi spectral radius."""
    off = np.sqrt(np.maximum(a[1:] * c[:-1], 0.0) / (b[1:] * b[:-1]))
    v = np.ones(len(b))
    for _ in range(200):                      # power iteration on J^2
        for _ in range(2):
            w = np.zeros_like(v)
            w[1:] += off * v[:-1]
            w[:-1] += off * v[1:]
            v = w
        rho2 = np.linalg.norm(v)
        v = v / rho2
    return 2 / (1 + np.sqrt(max(1 - rho2, 1e-6)))


def natural_residual(a, b, c, rhs, V, g):
    """max | min(AV - rhs, V - g) |, zero exactly at the LCP solution."""
    res = b * V[1:-1] + a * V[:-2] + c * V[2:] - rhs
    return np.max(np.abs(np.minimum(res, V[1:-1] - g[1:-1])))


def psor(a, b, c, rhs, start, g, omega, tol=1e-9, history=False, max_iter=20000):
    V, gl = start.tolist(), g.tolist()
    al, bl, cl, fl = a.tolist(), b.tolist(), c.tolist(), rhs.tolist()
    hist = []
    for it in range(1, max_iter + 1):
        err = 0.0
        for k in range(1, len(V) - 1):
            j = k - 1
            y = (fl[j] - al[j] * V[k-1] - cl[j] * V[k+1]) / bl[j]
            new = V[k] + omega * (y - V[k])
            if new < gl[k]:                    # projection on the payoff
                new = gl[k]
            if abs(new - V[k]) > err:
                err = abs(new - V[k])
            V[k] = new
        if history:
            hist.append(natural_residual(a, b, c, rhs, np.array(V), g))
        if err < tol:
            return np.array(V), it, hist
    raise RuntimeError("PSOR did not converge")


def solve(scheme, M, N, check=False):
    """American put on the grid. CN starts with 2 implicit steps (Rannacher)."""
    S = np.linspace(0, SMAX, M + 1)
    g = np.maximum(K - S, 0.0)
    dt = T / N
    lo, mid, up = coefficients(M)
    V = g.copy()
    iters, bnd = 0, []
    worst = {"min(V-g)": 0.0, "min(AV-rhs)": 0.0, "max|product|": 0.0, "natural": 0.0}
    omega = {}
    for n in range(N):
        th = THETA[scheme]
        if scheme == "cn" and n < 2:
            th = 1.0
        old = V
        rhs = old[1:-1] + (1 - th) * dt * (lo * old[:-2] + mid * old[1:-1] + up * old[2:])
        if th == 0.0:                          # explicit: update, then project
            V = old.copy()
            V[1:-1] = np.maximum(rhs, g[1:-1])
            V[0], V[-1] = K, 0.0
            a, b, c = 0 * lo, np.ones(M - 1), 0 * up
        else:
            a, b, c = -th * dt * lo, 1 - th * dt * mid, -th * dt * up
            if th not in omega:
                omega[th] = best_omega(a, b, c)
            start = old.copy()
            start[0], start[-1] = K, 0.0
            V, it, _ = psor(a, b, c, rhs, start, g, omega[th])
            iters += it
        if check:
            res = b * V[1:-1] + a * V[:-2] + c * V[2:] - rhs
            gap = V[1:-1] - g[1:-1]
            worst["min(V-g)"] = min(worst["min(V-g)"], gap.min())
            worst["min(AV-rhs)"] = min(worst["min(AV-rhs)"], res.min())
            worst["max|product|"] = max(worst["max|product|"], np.abs(res * gap).max())
            worst["natural"] = max(worst["natural"], natural_residual(a, b, c, rhs, V, g))
        ex = np.where((g > 0) & (V - g <= 1e-10))[0]
        ex = ex[ex > 0]
        bnd.append(S[ex[-1]] if len(ex) else 0.0)
        if n == N - 2:
            prev = V.copy()
    return {"S": S, "V": V, "g": g, "prev": prev, "dt": dt, "iters": iters / N,
            "tau": dt * np.arange(1, N + 1), "bnd": np.array(bnd), "worst": worst}


def greeks(res):
    S, V = res["S"], res["V"]
    h = S[1] - S[0]
    delta = (V[2:] - V[:-2]) / (2 * h)
    gamma = (V[2:] - 2 * V[1:-1] + V[:-2]) / h**2
    theta = -(V[1:-1] - res["prev"][1:-1]) / res["dt"]   # dV/dt = -dV/dtau
    return S[1:-1], delta, gamma, theta


def common_error(res, ref):
    """Max error on the nodes S = 0, 4, 8, ... within [60, 140]."""
    pts = np.arange(60, 141, 4.0)
    return np.max(np.abs(np.interp(pts, res["S"], res["V"]) - np.interp(pts, ref["S"], ref["V"])))


def study(title, scheme, runs, ref, sizes):
    print(f"\n{title}: {NAME[scheme]}")
    errs, prev = [], None
    for (M, N), h in zip(runs, sizes):
        e = common_error(solve(scheme, M, N), ref)
        order = "" if prev is None else f"order={np.log(prev/e)/np.log(2):.2f}"
        print(f"  M={M:5d} N={N:6d}  max error={e:.3e}  {order}")
        errs.append(e); prev = e
    slope = np.polyfit(np.log(sizes), np.log(errs), 1)[0]
    print(f"  fitted log-log slope = {slope:.2f}")
    return errs, slope


if __name__ == "__main__":
    tree_ref = 0.5 * (binomial_put(100, 10000) + binomial_put(100, 10001))
    print(f"Binomial reference V(100,0) = {tree_ref:.5f}")

    print("\n[1] Scheme comparison, M=600")
    for sch, N in (("explicit", 4000), ("implicit", 100), ("cn", 100)):
        t = time.perf_counter(); res = solve(sch, 600, N); t = time.perf_counter() - t
        v = np.interp(100, res["S"], res["V"])
        print(f"  {NAME[sch]:15s} N={N:5d} price={v:.5f} error={abs(v-tree_ref):.5f} "
              f"iter/step={res['iters']:.1f} time={t:.2f}s")
    bound = int(np.ceil(T * (sigma**2 * 300**2 + r)))
    print(f"  Explicit stability, M=300. Sufficient (conservative) bound: N >= {bound}.")
    print("  It is not a necessary condition; the rows below are observed behaviour.")
    for N in (200, 400, 600, 1000):
        with np.errstate(all="ignore"):
            res = solve("explicit", 300, N)
        seen = "blow-up" if res["V"].max() > K + 1e-6 else "no blow-up observed"
        note = "satisfies bound" if N >= bound else "bound not met"
        print(f"    N={N}: V(100)={np.interp(100, res['S'], res['V']):.5g} "
              f"max V={res['V'].max():.5g}  [{note}; {seen}]")

    print("\n[2] Price table (Crank-Nicolson, M=1200, N=200)")
    base = solve("cn", 1200, 200, check=True)
    for s0 in (80, 90, 100, 110, 120):
        fd = np.interp(s0, base["S"], base["V"]); tr = binomial_put(s0, 6400)
        print(f"  S={s0}: FD={fd:.4f} tree={tr:.4f} diff={abs(fd-tr):.4f}")

    # spatial refinement: N fixed, reference = same scheme on a much finer S grid
    Ms = [75, 150, 300, 600]
    hs = [SMAX / M for M in Ms]
    spatial = {}
    for sch, N in (("explicit", 16000), ("implicit", 100), ("cn", 100)):
        Mref = 1200 if sch == "explicit" else 2400
        ref = solve(sch, Mref, N)
        spatial[sch] = study("Spatial refinement", sch, [(M, N) for M in Ms], ref, hs)

    # temporal refinement: M fixed, reference = Crank-Nicolson with tiny time step
    ref = solve("cn", 300, 5120)
    temporal = {}
    for sch, Ns in (("explicit", [1000, 2000, 4000, 8000]),
                    ("implicit", [20, 40, 80, 160]), ("cn", [20, 40, 80, 160])):
        temporal[sch] = (Ns,) + study("Temporal refinement", sch, [(300, N) for N in Ns],
                                      ref, [T / N for N in Ns])

    print("\n[3] Complementarity check (worst value over all time steps)")
    for sch, res in (("cn", base), ("implicit", solve("implicit", 1200, 200, check=True))):
        print(f"  {NAME[sch]}: " + ", ".join(f"{k}={v:.2e}" for k, v in res["worst"].items()))

    print("\n[4] PSOR convergence vs omega (first implicit step, M=600, N=100)")
    M, dt = 600, T / 100
    S = np.linspace(0, SMAX, M + 1); g = np.maximum(K - S, 0.0)
    lo, mid, up = coefficients(M)
    a, b, c = -dt * lo, 1 - dt * mid, -dt * up
    start = g.copy(); start[0] = K
    histories = {}
    for w in (1.0, 1.2, 1.4, 1.6, 1.8):
        _, it, histories[w] = psor(a, b, c, g[1:-1], start, g, w, history=True)
        print(f"  omega={w}: iterations={it}, final natural residual={histories[w][-1]:.2e}")
    print(f"  estimated omega = {best_omega(a, b, c):.3f}")

    print("\n[5] Greeks at t=0 (Crank-Nicolson, M=1200, N=200)")
    x, de, ga, th = greeks(base)
    for s0 in (85, 90, 95, 100, 105, 110):
        d, gm, t_ = (np.interp(s0, x, q) for q in (de, ga, th))
        v = np.interp(s0, base["S"], base["V"])
        pde = t_ + 0.5 * sigma**2 * s0**2 * gm + r * s0 * d - r * v
        if s0 > base["bnd"][-1]:       # continuation region: the PDE is an equality
            check = f"continuation: PDE residual={pde:.3f}"
        else:                          # exercise region: V = payoff, PDE is an inequality
            check = f"exercise: V-payoff={v - (K - s0):.1e}, V_t+LV={pde:.3f} (= -rK <= 0)"
        print(f"  S={s0}: delta={d:.4f} gamma={gm:.4f} theta={t_:.3f} | {check}")

    print("\n[6] Early-exercise boundary")
    _, tt, tb = binomial_put(100, 6400, boundary=True)
    t_fd, b_fd = T - base["tau"][::-1], base["bnd"][::-1]
    for t in (0.0, 0.05, 0.10, 0.15, 0.20, 0.24):
        tree = f"{np.interp(t, tt, tb):.2f}" if t >= tt[0] else "n/a"
        print(f"  t={t:.2f}: tree={tree} FD={np.interp(t, t_fd, b_fd):.2f}")
    print(f"  perpetual-put boundary = {2*r*K/(2*r+sigma**2):.2f}")

    # ---------------- raw PSOR data (Crank-Nicolson, M=1200, N=200) ----------------
    gap = base["V"] - base["g"]
    region = np.where((base["g"] > 0) & (gap <= 1e-10), "exercise", "continuation").astype(object)
    region[0], region[-1] = "boundary node", "boundary node"
    with open("psor_solution_t0.csv", "w") as fh:
        fh.write("S,payoff,V,V_minus_payoff,region\n")
        for row in zip(base["S"], base["g"], base["V"], gap, region):
            fh.write("{:.2f},{:.10f},{:.10f},{:.3e},{}\n".format(*row))
    with open("psor_exercise_boundary.csv", "w") as fh:
        fh.write("t,tau,S_star\n")
        for tau_, s_ in zip(base["tau"][::-1], base["bnd"][::-1]):
            fh.write(f"{abs(T - tau_):.5f},{tau_:.5f},{s_:.2f}\n")
    print("\nSaved: psor_solution_t0.csv, psor_exercise_boundary.csv")

    # ---------------- figures ----------------
    S, V, g = base["S"], base["V"], base["g"]
    m = (S >= 70) & (S <= 130)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(S[m], g[m], "k--", label="Payoff"); ax[0].plot(S[m], V[m], label="American put")
    ax[0].set_xlabel("S"); ax[0].set_ylabel("V(S,0)"); ax[0].legend()
    ax[1].plot(tt, tb, ".", ms=2, label="Binomial"); ax[1].plot(t_fd, b_fd, label="Finite difference")
    ax[1].set_xlabel("t"); ax[1].set_ylabel("S*(t)"); ax[1].legend()
    plt.tight_layout(); plt.savefig("fig1_value_boundary.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for sch, mk in (("explicit", "o-"), ("implicit", "s--"), ("cn", "^-")):
        ax[0].loglog(hs, spatial[sch][0], mk, label=f"{NAME[sch]} ({spatial[sch][1]:.2f})")
        Ns, e, sl = temporal[sch]
        ax[1].loglog([T / N for N in Ns], e, mk, label=f"{NAME[sch]} ({sl:.2f})")
    ax[0].set_xlabel("Price step dS"); ax[0].set_ylabel("Max error"); ax[0].set_title("Spatial")
    ax[1].set_xlabel("Time step dt"); ax[1].set_title("Temporal")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("fig2_convergence.png", dpi=150); plt.close()

    w_ = (x >= 75) & (x <= 130)
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
    for axis, q, nm in zip(ax, (de, ga, th), ("Delta", "Gamma", "Theta")):
        axis.plot(x[w_], q[w_]); axis.set_title(nm); axis.set_xlabel("S")
    plt.tight_layout(); plt.savefig("fig3_greeks.png", dpi=150); plt.close()

    plt.figure(figsize=(6.5, 3.0))
    for w, hist in histories.items():
        plt.semilogy(np.arange(1, len(hist) + 1), np.maximum(hist, 1e-16), label=f"omega={w}")
    plt.xlabel("PSOR iteration"); plt.ylabel("Natural residual"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("fig4_psor.png", dpi=150); plt.close()
    print("\nSaved: fig1_value_boundary.png, fig2_convergence.png, fig3_greeks.png, fig4_psor.png")
