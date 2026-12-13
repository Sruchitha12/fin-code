"""Person 4: American put by the penalty method.
Penalised Black-Scholes PDE (in time to maturity tau = T - t)
        V_tau = L V + rho * max(g - V, 0),   g(S) = max(K - S, 0),
discretised with the fully implicit scheme (and Crank-Nicolson/Rannacher for
comparison). The nonlinear system at each time step is solved by semi-smooth
(generalised) Newton iteration, also called policy iteration.
Compared with the binomial tree and with PSOR on the same grid.
Run:  python person4_penalty.py      (needs numpy, matplotlib)
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# same parameters as the rest of the group (Person 3)
K, r, sigma, T, SMAX = 100.0, 0.1, 0.2, 0.25, 300.0


# ---------------- binomial benchmark (same as Person 3) ----------------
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


# ---------------- linear algebra ----------------
def coefficients(M, upwind=False):
    """L V_i = lo*V_{i-1} + mid*V_i + up*V_{i+1} at interior nodes i = 1..M-1."""
    i = np.arange(1, M, dtype=float)
    lo = 0.5 * sigma**2 * i**2 - 0.5 * r * i
    mid = -sigma**2 * i**2 - r
    up = 0.5 * sigma**2 * i**2 + 0.5 * r * i
    if upwind:                      # one-sided S-derivative where lo < 0 (M-matrix fix)
        bad = lo < 0
        lo = np.where(bad, 0.5 * sigma**2 * i**2, lo)
        up = np.where(bad, 0.5 * sigma**2 * i**2 + r * i, up)
        mid = np.where(bad, -sigma**2 * i**2 - r * i - r, mid)
    return lo, mid, up


def thomas(a, b, c, d):
    """Solve a tridiagonal system: a = sub-diagonal (a[0] unused),
    b = diagonal, c = super-diagonal (c[-1] unused), d = right-hand side."""
    a, b, c, d = a.tolist(), b.tolist(), c.tolist(), d.tolist()
    m = len(b)
    cp, dp = [0.0] * m, [0.0] * m
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for k in range(1, m):
        den = b[k] - a[k] * cp[k - 1]
        cp[k] = c[k] / den
        dp[k] = (d[k] - a[k] * dp[k - 1]) / den
    x = [0.0] * m
    x[-1] = dp[-1]
    for k in range(m - 2, -1, -1):
        x[k] = dp[k] - cp[k] * x[k + 1]
    return np.array(x)


# ---------------- penalty method ----------------
def penalty_step(a, b, c, rhs, g, start, pen, tol=1e-10, max_iter=100, history=False):
    """Solve  (b,a,c) V - pen * max(g - V, 0) = rhs  by semi-smooth Newton.
    a, b, c : tridiagonal matrix I - theta*dt*A (interior nodes, boundary terms in rhs)
    pen     : rho * dt (penalty in the discrete equation)
    Each iteration freezes the active set D = {i : V_i < g_i} and solves
        (I - theta dt A + pen*D) V_new = rhs + pen*D*g .
    Stops when the active set repeats (V_new is then the exact discrete
    solution) or the relative change is below tol."""
    V = start.copy()
    hist = []
    for k in range(1, max_iter + 1):
        D = (V < g).astype(float)
        V_new = thomas(a, b + pen * D, c, rhs + pen * D * g)
        change = np.max(np.abs(V_new - V) / np.maximum(1.0, np.abs(V_new)))
        V = V_new
        if history:                             # nonlinear residual |F(V)|_inf
            F = b * V - pen * np.maximum(g - V, 0.0) - rhs
            F[1:] += a[1:] * V[:-1]; F[:-1] += c[:-1] * V[1:]
            hist.append(np.max(np.abs(F)))
        if np.array_equal(V < g, D.astype(bool)) or change < tol:
            return V, k, hist
    raise RuntimeError("penalty Newton iteration did not converge")


def solve_penalty(M, N, rho, theta=1.0, rannacher=2, upwind=False):
    """American put by the penalty method on an M x N grid.
    theta = 1: fully implicit; theta = 0.5: Crank-Nicolson, whose first
    `rannacher` steps are fully implicit to damp the payoff kink."""
    S = np.linspace(0, SMAX, M + 1)
    g = np.maximum(K - S, 0.0)
    dt = T / N
    lo, mid, up = coefficients(M, upwind)
    V = g.copy()
    iters, bnd = [], []
    worst_res = 0.0                 # most negative value of (A V - rhs)
    for n in range(N):
        th = 1.0 if (theta < 1.0 and n < rannacher) else theta
        old = V
        rhs = old[1:-1] + (1 - th) * dt * (lo * old[:-2] + mid * old[1:-1] + up * old[2:])
        a, b, c = -th * dt * lo, 1 - th * dt * mid, -th * dt * up
        V0, VM = K, 0.0                         # American put: V(0)=K, V(Smax)=0
        rhs = rhs.copy()
        rhs[0] -= a[0] * V0
        rhs[-1] -= c[-1] * VM
        Vin, k, _ = penalty_step(a, b, c, rhs, g[1:-1], old[1:-1], rho * dt)
        iters.append(k)
        res_ = b * Vin - rhs
        res_[1:] += a[1:] * Vin[:-1]; res_[:-1] += c[:-1] * Vin[1:]
        worst_res = min(worst_res, res_.min())
        V = np.concatenate(([V0], Vin, [VM]))
        ex = np.where((g > 0) & (V - g <= 1e-12))[0]     # penalised: V <= g there
        ex = ex[ex > 0]
        bnd.append(S[ex[-1]] if len(ex) else 0.0)
    return {"S": S, "V": V, "g": g, "dt": dt, "iters": np.array(iters),
            "tau": dt * np.arange(1, N + 1), "bnd": np.array(bnd), "min_res": worst_res}


# ---------------- PSOR on the same grid (for comparison) ----------------
def psor_step(a, b, c, rhs, g, start, omega=1.5, tol=1e-10, max_iter=50000):
    V, gl = start.tolist(), g.tolist()
    al, bl, cl, fl = a.tolist(), b.tolist(), c.tolist(), rhs.tolist()
    m = len(V)
    for it in range(1, max_iter + 1):
        err = 0.0
        for k in range(m):
            left = V[k - 1] if k > 0 else 0.0
            right = V[k + 1] if k < m - 1 else 0.0
            y = (fl[k] - al[k] * left - cl[k] * right) / bl[k]
            new = V[k] + omega * (y - V[k])
            if new < gl[k]:
                new = gl[k]
            e = abs(new - V[k])
            if e > err:
                err = e
            V[k] = new
        if err < tol:
            return np.array(V), it
    raise RuntimeError("PSOR did not converge")


def solve_psor(M, N, omega=1.5):
    """Fully implicit PSOR (the exact discrete LCP solution, rho = infinity)."""
    S = np.linspace(0, SMAX, M + 1)
    g = np.maximum(K - S, 0.0)
    dt = T / N
    lo, mid, up = coefficients(M)
    a, b, c = -dt * lo, 1 - dt * mid, -dt * up
    V = g.copy()
    iters = []
    for n in range(N):
        rhs = V[1:-1].copy()
        rhs[0] -= a[0] * K
        Vin, it = psor_step(a, b, c, rhs, g[1:-1], V[1:-1], omega)
        iters.append(it)
        V = np.concatenate(([K], Vin, [0.0]))
    return {"S": S, "V": V, "g": g, "iters": np.array(iters)}


def price(res, s0):
    return float(np.interp(s0, res["S"], res["V"]))


def timed(f, *args, **kw):
    t = time.perf_counter(); out = f(*args, **kw)
    return out, time.perf_counter() - t


if __name__ == "__main__":
    M0, N0 = 600, 100
    tree_ref = 0.5 * (binomial_put(100, 10000) + binomial_put(100, 10001))
    print(f"Binomial reference V(100,0) = {tree_ref:.5f}")

    psor, t_psor = timed(solve_psor, M0, N0)
    p_psor = price(psor, 100)
    print(f"Implicit PSOR, M={M0}, N={N0}: V(100)={p_psor:.6f}  "
          f"iter/step={psor['iters'].mean():.1f}  time={t_psor:.2f}s")

    # ---- [1] effect of the penalty parameter ----
    print(f"\n[1] Penalty parameter study (implicit, M={M0}, N={N0})")
    print("  rho      V(100)     |V-PSOR|   max|V-PSOR| |V-tree|   min(V-g)   rK/rho     "
          "avg it  max it  time")
    rhos = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
    rho_rows = []
    for rho in rhos:
        res, t = timed(solve_penalty, M0, N0, rho)
        v = price(res, 100)
        dpsor = np.max(np.abs(res["V"] - psor["V"]))      # whole-grid penalty error
        viol = np.min(res["V"] - res["g"])
        rho_rows.append((rho, v, abs(v - p_psor), dpsor, abs(v - tree_ref), viol,
                         res["iters"].mean(), res["iters"].max(), t))
        print(f"  {rho:7.0e}  {v:.6f}  {abs(v-p_psor):.2e}  {dpsor:.2e}    {abs(v-tree_ref):.2e}  "
              f"{viol:+.2e}  {r*K/rho:.2e}  {res['iters'].mean():5.2f}  "
              f"{res['iters'].max():5d}  {t:.2f}s")
    rr = np.array([row[0] for row in rho_rows]); ee = np.array([row[3] for row in rho_rows])
    sl = np.polyfit(np.log(rr[1:6]), np.log(ee[1:6]), 1)[0]
    print(f"  fitted slope of max|V_rho - V_PSOR| vs rho (1e2..1e6) = {sl:.2f}")

    RHO = 1e6
    # ---- [2] price table ----
    print(f"\n[2] Price table (implicit penalty rho={RHO:.0e}, PSOR and tree; M={M0}, N={N0})")
    base, _ = timed(solve_penalty, M0, N0, RHO)
    table = []
    for s0 in (80, 90, 100, 110, 120):
        fd, ps, tr = price(base, s0), price(psor, s0), binomial_put(s0, 6400)
        table.append((s0, fd, ps, tr))
        print(f"  S={s0}: penalty={fd:.4f} PSOR={ps:.4f} tree={tr:.4f} "
              f"|pen-PSOR|={abs(fd-ps):.1e} |pen-tree|={abs(fd-tr):.4f}")

    # ---- [3] grid refinement ----
    print(f"\n[3] Grid refinement (rho={RHO:.0e}), error at S=100 vs binomial")
    grid_rows = []
    for M, N in ((75, 25), (150, 50), (300, 100), (600, 200), (1200, 400)):
        for th, nm in ((1.0, "implicit"), (0.5, "CN-Rannacher")):
            res, t = timed(solve_penalty, M, N, RHO, theta=th)
            e = abs(price(res, 100) - tree_ref)
            grid_rows.append((M, N, nm, price(res, 100), e, res["iters"].mean(),
                              res["iters"].max(), t))
            print(f"  M={M:5d} N={N:4d} {nm:13s} V={price(res,100):.5f} err={e:.2e} "
                  f"avg it={res['iters'].mean():.2f} max it={res['iters'].max()} time={t:.2f}s")

    # ---- [4] Newton convergence inside one time step ----
    print("\n[4] Newton iterations in the first time step (implicit, M=600, N=100)")
    S = np.linspace(0, SMAX, M0 + 1); g = np.maximum(K - S, 0.0); dt = T / N0
    lo, mid, up = coefficients(M0)
    a, b, c = -dt * lo, 1 - dt * mid, -dt * up
    rhs = g[1:-1].copy(); rhs[0] -= a[0] * K
    hists = {}
    for rho in (1e2, 1e4, 1e6, 1e8):
        _, k, hists[rho] = penalty_step(a, b, c, rhs, g[1:-1], g[1:-1], rho * dt, history=True)
        print(f"  rho={rho:.0e}: iterations={k}, residual |F(V)| ="
              + ", ".join(f"{h:.1e}" for h in hists[rho]))

    # ---- [5] early-exercise boundary ----
    print("\n[5] Early-exercise boundary")
    big, _ = timed(solve_penalty, 1200, 400, RHO)
    _, tt, tb = binomial_put(100, 6400, boundary=True)
    t_fd, b_fd = T - big["tau"][::-1], big["bnd"][::-1]
    for t in (0.0, 0.05, 0.10, 0.15, 0.20, 0.24):
        tree = f"{np.interp(t, tt, tb):.2f}" if t >= tt[0] else "n/a"
        print(f"  t={t:.2f}: tree={tree} penalty={np.interp(t, t_fd, b_fd):.2f}")

    # ---- [6] time-step refinement with the price grid fixed ----
    print("\n[6] Time-step refinement (M=600, rho=1e6), reference: CN with N=5120")
    ref = price(solve_penalty(600, 5120, 1e8, theta=0.5), 100)
    for th, nm in ((1.0, "implicit"), (0.5, "CN-Rannacher")):
        prev = None
        for N in (20, 40, 80, 160):
            e = abs(price(solve_penalty(600, N, RHO, theta=th), 100) - ref)
            order = "" if prev is None else f"  order={np.log2(prev/e):.2f}"
            print(f"  {nm:13s} N={N:4d} error={e:.3e}{order}")
            prev = e

    # ---- [7] complementarity and M-matrix checks ----
    print("\n[7] Checks (implicit, M=600, N=100, rho=1e6)")
    print(f"  min(V-g) at t=0       = {np.min(base['V']-base['g']):.2e}")
    print(f"  min(AV-rhs), all steps = {base['min_res']:.2e}")
    up_ = solve_penalty(M0, N0, RHO, upwind=True)
    print(f"  upwinding at nodes with positive off-diagonal: V(100)={price(up_,100):.6f} "
          f"change={abs(price(up_,100)-price(base,100)):.1e}, "
          f"max grid change={np.max(np.abs(up_['V']-base['V'])):.1e}")

    # ---- [8] fair timing: PSOR with several omega ----
    print("\n[8] PSOR cost for several omega (M=600, N=100)")
    for w in (1.2, 1.4, 1.5):
        res_, t = timed(solve_psor, M0, N0, w)
        print(f"  omega={w}: sweeps/step={res_['iters'].mean():.1f} time={t:.2f}s")
    _, t = timed(solve_penalty, M0, N0, RHO)
    print(f"  penalty : solves/step={base['iters'].mean():.2f} time={t:.2f}s")

    # ---------------- figures ----------------
    rho_a = np.array([row[0] for row in rho_rows])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ax[0].semilogx(rho_a, [row[1] for row in rho_rows], "o-", label="Penalty")
    ax[0].axhline(p_psor, color="k", ls="--", lw=1, label="PSOR (same grid)")
    ax[0].axhline(tree_ref, color="r", ls=":", lw=1, label="Binomial")
    ax[0].set_xlabel(r"$\rho$"); ax[0].set_ylabel("V(100, 0)"); ax[0].set_title("Price")
    ax[0].legend(fontsize=7)
    ax[1].loglog(rho_a, [row[3] for row in rho_rows], "o-", label=r"max$|V_\rho-V_{PSOR}|$")
    ax[1].loglog(rho_a, [max(row[4], 1e-16) for row in rho_rows], "s--", label="|V-tree| at S=100")
    ax[1].loglog(rho_a, 10 * r * K / rho_a, "k:", label=r"$\propto 1/\rho$")
    ax[1].set_xlabel(r"$\rho$"); ax[1].set_title("Error"); ax[1].legend(fontsize=7)
    ax[2].semilogx(rho_a, [row[6] for row in rho_rows], "o-", label="average")
    ax[2].semilogx(rho_a, [row[7] for row in rho_rows], "s--", label="maximum")
    ax[2].set_xlabel(r"$\rho$"); ax[2].set_ylabel("Newton iterations / step")
    ax[2].set_title("Iterations"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig("figP1_rho_study.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    m = (base["S"] >= 70) & (base["S"] <= 130)
    ax[0].plot(base["S"][m], base["g"][m], "k--", label="Payoff")
    ax[0].plot(base["S"][m], base["V"][m], label=r"Penalty, $\rho=10^6$")
    ax[0].set_xlabel("S"); ax[0].set_ylabel("V(S,0)"); ax[0].legend()
    ax[1].plot(tt, tb, ".", ms=2, label="Binomial")
    ax[1].plot(t_fd, b_fd, label="Penalty")
    ax[1].set_xlabel("t"); ax[1].set_ylabel("S*(t)"); ax[1].legend()
    plt.tight_layout(); plt.savefig("figP2_value_boundary.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for nm, mk in (("implicit", "o-"), ("CN-Rannacher", "^-")):
        rows = [row for row in grid_rows if row[2] == nm]
        ax[0].loglog([SMAX / row[0] for row in rows], [row[4] for row in rows], mk, label=nm)
        ax[1].semilogx([row[0] for row in rows], [row[5] for row in rows], mk, label=nm)
    ax[0].set_xlabel(r"$\Delta S$ (with $\Delta\tau\propto\Delta S$)")
    ax[0].set_ylabel("|V(100)-tree|"); ax[0].legend(fontsize=8)
    ax[0].set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax[0].minorticks_off()
    ax[1].set_xlabel("M"); ax[1].set_ylabel("avg Newton it / step"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("figP3_grid.png", dpi=150); plt.close()

    plt.figure(figsize=(6.5, 3.0))
    for rho, h in hists.items():
        plt.semilogy(np.arange(1, len(h) + 1), np.maximum(h, 1e-16), "o-",
                     label=rf"$\rho=10^{{{int(np.log10(rho))}}}$")
    plt.xticks([1, 2, 3]); plt.xlabel("Newton iteration"); plt.ylabel(r"residual $\|F(V^{(k)})\|_\infty$"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("figP4_newton.png", dpi=150); plt.close()
    print("\nSaved: figP1_rho_study.png, figP2_value_boundary.png, figP3_grid.png, figP4_newton.png")
