"""口の開きの軌道を、1 コマの変化と加速度の上限つきで解く(2026-12-05 ユーザー指示「かくかく動かさない」「人が目で見て
違和感のない範囲で 1 コマを変える」、Codex ループ15 指摘1)。

    最小化  Σ w_t (g_t - r_t)^2 + lam Σ (Δ²g_t)^2
    制約    |g_t - g_{t-1}| <= V,  |g_{t+1} - 2 g_t + g_{t-1}| <= A,  0 <= g_t <= 1

r は目標(母音の山・子音の谷・閉じ)、w はその重み(閉じは強く)。V・A は実際の話す映像で測った分布から決める。
"""
import numpy as np
from scipy.optimize import minimize
from scipy import sparse


def _diff_mats(n):
    D1 = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)).toarray()
    D2 = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)).toarray()
    return D1, D2


def solve_segment(r, w, V, A, lam=0.5, g0=None):
    n = len(r)
    if n < 3:
        return np.clip(np.asarray(r, float), 0, 1)
    r = np.asarray(r, float); w = np.asarray(w, float)
    D1, D2 = _diff_mats(n)
    Q = 2 * (np.diag(w) + lam * D2.T @ D2)
    c = -2 * w * r

    def f(g):
        return float(g @ (Q @ g) / 2 + c @ g)

    def jac(g):
        return Q @ g + c

    G = np.vstack([D1, -D1, D2, -D2])
    h = np.concatenate([np.full(n - 1, V), np.full(n - 1, V), np.full(n - 2, A), np.full(n - 2, A)])
    cons = [dict(type="ineq", fun=lambda g: h - G @ g, jac=lambda g: -G)]
    x0 = np.clip(r if g0 is None else g0, 0, 1)
    # 初期値を制約の内側へ(移動平均で)
    for _ in range(50):
        if np.all(np.abs(np.diff(x0)) <= V + 1e-9) and np.all(np.abs(np.diff(x0, 2)) <= A + 1e-9):
            break
        x0 = np.convolve(np.pad(x0, 2, mode="edge"), np.ones(5) / 5, "valid")
    res = minimize(f, x0, jac=jac, bounds=[(0, 1)] * n, constraints=cons, method="SLSQP",
                   options=dict(maxiter=500, ftol=1e-9))
    g = np.clip(res.x, 0, 1)
    return g


def solve(r, w, V, A, lam=0.5, seg=160, overlap=20):
    """長い列は重なりつきの区間に分けて解く(SLSQP は密行列なので)。区間の境目は重なりの中央で切り替える"""
    r = np.asarray(r, float); w = np.asarray(w, float); n = len(r)
    if n <= seg:
        return solve_segment(r, w, V, A, lam)
    out = np.zeros(n); start = 0; prev = None
    while start < n:
        end = min(n, start + seg)
        g = solve_segment(r[start:end], w[start:end], V, A, lam)
        if prev is None:
            out[start:end] = g
        else:
            k = overlap // 2
            out[start + k:end] = g[k:]
        if end == n:
            break
        prev = g; start = end - overlap
    return out


def check(g, V, A):
    d1 = np.abs(np.diff(g)); d2 = np.abs(np.diff(g, 2))
    return dict(dmax=round(float(d1.max()), 3), d95=round(float(np.percentile(d1, 95)), 3),
                amax=round(float(d2.max()), 3), over_v=int((d1 > V + 1e-6).sum()), over_a=int((d2 > A + 1e-6).sum()))
