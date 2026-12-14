"""
European call/put under Black-Scholes, solved with the fully
implicit finite difference scheme (backward Euler in tau).
Only numpy and math are needed.
"""
import math
import numpy as np


def thomas(sub, diag, sup, rhs):
    """Solve a tridiagonal system (Thomas algorithm).
    sub[k]  : entry in row k, column k-1   (sub[0] unused)
    diag[k] : entry in row k, column k
    sup[k]  : entry in row k, column k+1   (sup[-1] unused)
    """
    m = len(diag)
    c = np.zeros(m)              # modified super-diagonal
    d = np.zeros(m)              # modified right-hand side
    c[0] = sup[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for k in range(1, m):        # forward elimination
        den = diag[k] - sub[k] * c[k - 1]
        c[k] = sup[k] / den if k < m - 1 else 0.0
        d[k] = (rhs[k] - sub[k] * d[k - 1]) / den
    x = np.zeros(m)
    x[-1] = d[-1]
    for k in range(m - 2, -1, -1):   # back substitution
        x[k] = d[k] - c[k] * x[k + 1]
    return x


def implicit_european(K, r, sigma, T, Smax, M, N,
                      option="call"):
    """Return grid S and option values V(S, tau = T)."""
    dS, dt = Smax / M, T / N
    S = np.arange(M + 1) * dS            # S_i = i * dS
    i = np.arange(1, M)                  # interior nodes

    # alpha*V[i-1] + beta*V[i] + gamma*V[i+1] = V_old[i]
    alpha = 0.5 * dt * i * (r - sigma**2 * i)
    beta = 1.0 + dt * (sigma**2 * i**2 + r)
    gamma = -0.5 * dt * i * (sigma**2 * i + r)

    # initial condition (payoff) at tau = 0
    if option == "call":
        V = np.maximum(S - K, 0.0)
    else:
        V = np.maximum(K - S, 0.0)

    for n in range(N):                   # march in tau
        tau = (n + 1) * dt
        if option == "call":
            V0, VM = 0.0, Smax - K * math.exp(-r * tau)
        else:
            V0, VM = K * math.exp(-r * tau), 0.0
        rhs = V[1:M].copy()              # V^n, interior nodes
        rhs[0] -= alpha[0] * V0          # boundary terms
        rhs[-1] -= gamma[-1] * VM
        V[1:M] = thomas(alpha, beta, gamma, rhs)
        V[0], V[M] = V0, VM
    return S, V


def bs_price(S, K, r, sigma, T, option="call"):
    """Closed-form Black-Scholes price (no dividends)."""
    def N(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / sq
    d2 = d1 - sq
    if option == "call":
        return S * N(d1) - K * math.exp(-r * T) * N(d2)
    return K * math.exp(-r * T) * N(-d2) - S * N(-d1)


if __name__ == "__main__":
    K, r, sigma, T, S0 = 100.0, 0.05, 0.20, 1.0, 100.0
    Smax = 4 * K
    print("M     N     call(FD)   call(BS)   put(FD)  put(BS)")
    for M in (100, 200, 400, 800):
        N = M
        args = (K, r, sigma, T, Smax, M, N)
        S, Vc = implicit_european(*args, option="call")
        S, Vp = implicit_european(*args, option="put")
        c_fd = np.interp(S0, S, Vc)
        p_fd = np.interp(S0, S, Vp)
        c_ex = bs_price(S0, K, r, sigma, T, "call")
        p_ex = bs_price(S0, K, r, sigma, T, "put")
        print(f"{M:<5d} {N:<5d} {c_fd:9.5f}  {c_ex:9.5f}  "
              f"{p_fd:9.5f}  {p_ex:9.5f}")