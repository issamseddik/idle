"""
theory.py - the guarantees of sparse auditing (real_axiom.pdf, Sections IV-V), pure Python.

Notation (paper): n trainers, f malicious (upper bound), oracle (eps, delta), audit rate v,
exclusion at the K-th rejection, penalty S, audit cost kappa (fraction of a training step),
injection duration tau, stable lifespan pi(N), b cleaning steps, U accepted updates, risk target beta.

Everything here is a closed-form bound or a 1-D root; no scipy needed (the cluster venv may lack it).
`evaluate(cfg)` is what the Configuration page calls.
"""
import functools
import math

INF = float("inf")


# ------------------------------------------------------------------ binomial --
def _betacf(a, b, x):
    """Continued fraction of the incomplete beta function (Lentz), as in Numerical Recipes."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def binom_cdf(k, n, p):
    """Pr(Bin(n, p) <= k) = I_{1-p}(n-k, k+1); exact sum for small n (cross-checked in the self-test)."""
    k, n = int(k), int(n)
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    if n <= 60:
        return _binom_cdf_sum(k, n, p)
    return min(1.0, max(0.0, betainc(n - k, k + 1, 1.0 - p)))


def _binom_cdf_sum(k, n, p):
    lp, lq = math.log(p), math.log1p(-p)
    lg = math.lgamma
    base = lg(n + 1)
    terms = [base - lg(i + 1) - lg(n - i + 1) + i * lp + (n - i) * lq for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def binom_sf(k, n, p):
    """Pr(Bin(n, p) >= k)."""
    return 1.0 - binom_cdf(k - 1, n, p)


@functools.lru_cache(maxsize=200000)
def x_K(N, f, K, beta):
    """Root x in (0,1) of Pr(Bin(N + fK, x) <= fK - 1) = beta (Corollary 3). Increases with K, decreases with N."""
    if N == INF:
        return 0.0
    fk = f * K
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if binom_cdf(fk - 1, int(N) + fk, mid) > beta:
            lo = mid
        else:
            hi = mid
    return hi


def nb_quantile(r, s, q):
    """q-quantile of NB(r, s): failures before the r-th success, success prob s (law of N~ in Thm 1)."""
    if s >= 1.0:
        return 0
    if s <= 0.0:
        return INF
    cdf = lambda k: binom_sf(r, k + r, s)            # Pr(N~ <= k) = Pr(Bin(k+r, s) >= r)
    hi = 1
    while cdf(hi) < q:
        hi *= 2
        if hi > 1e9:
            return INF
    lo = 0
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf(mid) >= q:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ----------------------------------------------------------- backdoor model --
def pi_of(N, tau, table, pi_max=None):
    """Stable-lifespan bound pi(N): 0 for N < tau; table = [[N_i, pi_i], ...] means pi(N) <= pi_i for N <= N_i.
    Beyond the table: pi_max if given (a bound for every N), else unknown (inf)."""
    if N < tau:
        return 0
    for n_i, p_i in sorted(table):
        if N <= n_i:
            return p_i
    return pi_max if pi_max is not None else INF


def N_b(b, tau, table, pi_max=None):
    """N_b = sup{N >= tau-1 : pi(N) <= b} (Proposition 5). inf if pi is bounded by pi_max <= b."""
    if pi_max is not None and pi_max <= b:
        return INF
    best = tau - 1
    for n_i, p_i in sorted(table):
        if n_i >= tau - 1 and p_i <= b:
            best = max(best, n_i)
        elif p_i > b:
            break
    return best


def b_candidates(tau, table, pi_max=None):
    """Cleaning budgets worth considering: 0 (implantation bound) and each smallest b that raises N_b."""
    c = {0}
    for _, p_i in sorted(table):
        if p_i != INF:
            c.add(int(math.ceil(p_i)))
    if pi_max is not None and pi_max != INF:
        c.add(int(math.ceil(pi_max)))
    return sorted(c)


# --------------------------------------------------------------- one policy --
def policy(c, b, K, v=None, full=True):
    """Bounds for cleaning budget b and threshold K, at v (default: the minimum rate v*(K,b))."""
    n, f, eps, d, kap, beta, U = c["n"], c["f"], c["eps"], c["delta"], c["kappa"], c["beta"], c["U"]
    Nb = N_b(b, c["tau"], c["pi_table"], c.get("pi_max"))
    vstar = x_K(Nb, f, K, beta) / d
    v = vstar if v is None else v
    out = {"b": b, "K": K, "N_b": Nb, "v_star": vstar, "v": v, "feasible": vstar <= 1.0 + 1e-12}
    if v <= 0 or v * d <= 0 or v * eps >= 1:
        out.update(feasible=False, why="v*delta must be > 0 and v*eps < 1")
        return out
    vd, ve = min(1.0, v * d), v * eps
    Abar = (U + f * K) / (1 - ve)                              # Cor. 4: E[A] <= Abar
    EF = U * ve * Abar / (K * max(1, n - f))                    # Cor. 4: local fallback updates
    honest = ve * Abar / K                                      # Prop. 6: E[X_h]
    leads = Abar / n                                            # leads of one honest trainer (weights ~ 1)
    out.update(
        A_bar=Abar, E_F=EF,
        cost=(b + kap * v * Abar + EF) / U,                     # normalized owner cost, eq. (6)
        cost_audits=kap * v * Abar / U, cost_cleaning=b / U, cost_fallback=EF / U,
        E_NM=f * K / vd,                                        # Thm 1 (i)
        E_Na=f * K * (1 - vd) / vd,
        p_implant=binom_cdf(f * K - 1, c["tau"] + f * K - 1, vd),             # Cor. 2, eq. (5)
        p_deploy=0.0 if Nb == INF else binom_cdf(f * K - 1, int(Nb) + f * K, vd),  # Prop. 5
        t_col=_t_col(n, f, K, c["S"], vd),
        honest_excl=honest,
        p_honest_excl=binom_sf(K, int(math.ceil(leads)), ve),   # Prop. 6 over its expected leads
        p_fallback=ve * Abar / (K * max(1, n - f)),
        audits=v * Abar, rejections_honest=ve * Abar,
    )
    if full:
        out.update(exposure_bound(c, K, vd, ve))
    if full:                                                    # quantiles of N~ ~ NB(fK, v delta): slower
        out.update(Na_q50=nb_quantile(f * K, vd, 0.50), Na_q95=nb_quantile(f * K, vd, 0.95),
                   Na_q99=nb_quantile(f * K, vd, 0.99))
    return out


def exposure_bound(c, K, vd, ve):
    """Prop. 4: E[A_inf] <= E[g(N~)] = sum_{k>=tau} pi(k) Pr(N~ >= k) / (1 - v eps) + fK Pr(N~ >= tau),
    with Pr(N~ >= k) = Pr(Bin(k - 1 + fK, v delta) <= fK - 1). pi is the step table; beyond its last N,
    pi_max if given, else unknown: then the sum stops there and the tail probability is reported."""
    f, tau, table, pmax = c["f"], c["tau"], c["pi_table"], c.get("pi_max")
    fk = f * K
    surv = lambda k: binom_cdf(fk - 1, k - 1 + fk, vd)          # Pr(N~ >= k)
    last = max([n for n, _ in table] + [tau - 1])
    total, k = 0.0, tau
    while True:
        if k > last and pmax is None:
            tail = surv(k)
            return {"exposure": fk * surv(tau) + total / (1 - ve), "exposure_complete": tail < 1e-12,
                    "exposure_tail": tail, "exposure_last_N": last}
        s_k = surv(k)
        p = pi_of(k, tau, table, pmax)
        if p == INF:
            return {"exposure": INF, "exposure_complete": False, "exposure_tail": s_k, "exposure_last_N": last}
        total += p * s_k
        if k > last and s_k < 1e-12:
            return {"exposure": fk * surv(tau) + total / (1 - ve), "exposure_complete": True,
                    "exposure_tail": 0.0, "exposure_last_N": last}
        k += 1
        if k > 10 ** 6:
            return {"exposure": INF, "exposure_complete": False, "exposure_tail": s_k, "exposure_last_N": last}


def _t_col(n, f, K, S, vd):
    """Prop. 3: E[t_col] <= n K H_f / ((1-S)^(K-1) v delta), in log space (huge K would underflow)."""
    if not f:
        return 0.0
    lg = math.log(n * K * sum(1 / i for i in range(1, f + 1))) - (K - 1) * math.log1p(-S) - math.log(vd)
    return math.exp(lg) if lg < 700 else INF


def smallest_K(c, b, v=None, Kmax=5000):
    """Smallest K whose expected honest exclusions v eps Abar / K <= eta (Prop. 6), with v*(K,b) <= 1."""
    eta = c["eta"]

    def ok(K):
        p = policy(c, b, K, v, full=False)
        good = p["feasible"] and (v is None or v >= p["v_star"] - 1e-12)
        return p, good and p.get("honest_excl", INF) <= eta + 1e-12

    p1, g1 = ok(1)
    if g1 or c["eps"] == 0:
        return p1 if (p1["feasible"] and (v is None or v >= p1["v_star"] - 1e-12)) else None
    lo, hi = 1, 2                                               # gallop, then bisect (honest_excl ~ 1/K)
    while True:
        p, g = ok(hi)
        if not p["feasible"] or (v is not None and v < p["v_star"]):
            # larger K only raises v*: search below hi for a K that is both admissible and feasible
            break
        if g:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if ok(mid)[1]:
                    hi = mid
                else:
                    lo = mid
            return ok(hi)[0]
        lo, hi = hi, hi * 2
        if hi > Kmax:
            return None
    for K in range(lo + 1, hi):                                 # narrow window, linear is fine
        p, g = ok(K)
        if g:
            return p
        if not p["feasible"]:
            break
    return None


def best_policy(c, full=True):
    """Let the math decide: the (b, K) of least owner cost that meets beta (b fixed if c['b'] is not None)."""
    bs = [c["b"]] if c.get("b") is not None else b_candidates(c["tau"], c["pi_table"], c.get("pi_max"))
    best, tried = None, []
    for b in bs:
        p = smallest_K(c, b, c.get("v"))
        if p is not None and full:
            p = policy(c, p["b"], p["K"], c.get("v"))
        tried.append({"b": b, "ok": p is not None, **({k: p[k] for k in ("K", "v", "cost", "N_b")} if p else {})})
        if p is not None and (best is None or p["cost"] < best["cost"]):
            best = p
    return best, tried


def plateau_no_exclusion(c, v):
    """Static plateau without penalties (Prop. 1), pi = largest finite lifespan in the table."""
    p = c["f"] / c["n"]
    pa, q = p * (1 - v * c["delta"]), (1 - p) * (1 - v * c["eps"])
    pis = [x for _, x in c["pi_table"] if x != INF]
    pi = max(pis) if pis else 300
    return (0.0 if pa <= 0 else 1 - (q / (q + pa)) ** pi), pi


# ------------------------------------------------------------------ the page --
DEFAULTS = {
    "n": 100, "f": 10, "eps": 0.0, "delta": 1.0, "kappa": 0.35, "pots_threshold": 1e-4,
    "tau": 12, "pi_table": [[20, 280], [40, 1840]], "pi_max": None, "alpha": 0.3,
    "beta": 0.01, "eta": 1.0, "S": 0.5, "Sr": 0.1,
    "v": None, "b": None, "U": 490,
    "require_worthwhile": True, "require_calibrated": False,
    "calibrated": {"eps": False, "delta": False, "kappa": False, "tau": False, "pi": False},
}


def normalize(cfg):
    c = dict(DEFAULTS)
    c.update({k: v for k, v in (cfg or {}).items() if v is not None or k in ("v", "b", "pi_max")})
    for k in ("n", "f", "tau", "U"):
        c[k] = int(c[k])
    for k in ("eps", "delta", "kappa", "beta", "eta", "S", "Sr", "alpha", "pots_threshold"):
        c[k] = float(c[k])
    c["v"] = None if c.get("v") in (None, "", "auto") else float(c["v"])
    c["b"] = None if c.get("b") in (None, "", "auto") else int(c["b"])
    c["pi_max"] = None if c.get("pi_max") in (None, "", "none") else float(c["pi_max"])
    c["pi_table"] = sorted([[int(a), float(p)] for a, p in c["pi_table"]])
    return c


def check_inputs(c):
    errs = []
    if not (0 <= c["f"] < c["n"]):
        errs.append("need 0 <= f < n")
    if not (0 <= c["eps"] < 1) or not (0 < c["delta"] <= 1):
        errs.append("need 0 <= eps < 1 and 0 < delta <= 1")
    if not (0 < c["beta"] < 1):
        errs.append("need 0 < beta < 1")
    if c["tau"] < 1:
        errs.append("need tau >= 1")
    if not (0 <= c["S"] < 1):
        errs.append("need 0 <= S < 1")
    if c["U"] < 1:
        errs.append("need U >= 1")
    if c["v"] is not None and not (0 < c["v"] <= 1):
        errs.append("need 0 < v <= 1 (or auto)")
    return errs


def series(c):
    """Data for the three charts (paper Fig. 3 analogues), each point re-optimizing (b, K)."""
    def cost_of(**over):
        cc = dict(c, **over)
        p, _ = best_policy(cc, full=False)
        return None if p is None else round(p["cost"], 5)

    Us = sorted({int(round(10 ** (2 + 4 * i / 16))) for i in range(17)} | {c["U"]})
    eps_grid = [0.0] + [10 ** (-6 + 5 * i / 15) for i in range(16)]
    fs = sorted({max(1, int(round(c["n"] * x))) for x in (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)} | {c["f"]})
    fs = [f for f in fs if f < c["n"]]
    vstar_f = []
    for f in fs:
        p, _ = best_policy(dict(c, f=f, v=None), full=False)
        vstar_f.append([f, None if p is None else round(p["v_star"], 4)])
    return {
        "cost_vs_U": [[u, cost_of(U=u)] for u in Us],
        "cost_vs_eps": [[e, cost_of(eps=e)] for e in eps_grid],
        "vstar_vs_f": vstar_f,
        "audit_every_step": c["kappa"],
    }


def evaluate(cfg, with_series=True):
    c = normalize(cfg)
    errs = check_inputs(c)
    if errs:
        return {"ok": False, "verdict": "NO-GO", "reasons": errs, "inputs": c}
    best, tried = best_policy(c)
    implant_only, _ = best_policy(dict(c, b=0))
    reasons, warnings = [], []
    if best is None:
        reasons.append(f"no audit rate v <= 1 and threshold K meet beta = {c['beta']} with this oracle "
                       f"(eps = {c['eps']}, delta = {c['delta']}) and f = {c['f']}"
                       + (f" at the fixed v = {c['v']}" if c["v"] is not None else "")
                       + ": improve the oracle, lower f, or relax beta / eta")
    else:
        if c["require_worthwhile"] and best["cost"] >= 1:
            reasons.append(f"the cheapest guarantee costs the owner {best['cost']:.0%} of training locally "
                           "(eq. 6 fails): delegation is not worthwhile. More updates U, a cheaper oracle (kappa) "
                           "or a looser beta would help")
        if best["p_fallback"] > c["eta"] / max(1, c["n"] - c["f"]) + 1e-12:
            warnings.append(f"local-fallback probability bound {best['p_fallback']:.2g} is above eta/(n-f)")
        if best["t_col"] > best["A_bar"]:
            warnings.append(f"expected collapse time bound ({best['t_col']:,.0f} steps) exceeds the run "
                            f"(~{best['A_bar']:,.0f} delegated steps): attackers may not all be excluded before "
                            "the end; the bounds still hold (they do not need collapse)")
    uncal = [k for k, v in c["calibrated"].items() if not v]
    if uncal:
        msg = ("not calibrated on this task (paper or guessed values): " + ", ".join(uncal)
               + ". The bounds that use them are the paper's, not ours")
        (reasons if c["require_calibrated"] else warnings).append(msg)
    if best is not None and best["b"] > 0:
        warnings.append(f"the deployment bound with b = {best['b']} relies on the lifespan pi(N) <= {best['b']} "
                        f"for N <= {best['N_b']} (Assumption 1 ii); the implantation bound (b = 0) does not")
    out = {
        "ok": True, "verdict": "GO" if not reasons else "NO-GO", "reasons": reasons, "warnings": warnings,
        "inputs": c, "best": best, "implantation_only": implant_only, "tried": tried,
        "plateau_no_exclusion": plateau_no_exclusion(c, best["v"])[0] if best else None,
        "plateau_pi": plateau_no_exclusion(c, best["v"])[1] if best else None,
        "rejection_only_Na": (c["f"] / c["n"]) * (1 - (best["v"] if best else 0) * c["delta"]) * c["U"],
    }
    if with_series:
        out["series"] = series(c)
    return out


if __name__ == "__main__":                      # self-test against the paper's numbers
    def close(a, b, tol=0.006):
        assert abs(a - b) <= tol, (a, b)
    base = dict(DEFAULTS, eps=0.0, delta=1.0, tau=12, pi_table=[[20, 280]], U=5000)
    for f, vi, vd in ((10, 0.70, 0.53), (30, 0.86, 0.74), (50, 0.91, 0.82)):
        c = normalize(dict(base, f=f))
        close(policy(c, 0, 1)["v_star"], vi)
        close(policy(c, 300, 1)["v_star"], vd)
    c = normalize(dict(base, b=300))
    close(policy(c, 300, 1)["cost"], 0.245, 0.003)                         # Fig. 3b start point
    close(policy(normalize(dict(base, tau=26)), 0, 1)["v_star"], 0.46)     # Ministral tau
    p = smallest_K(normalize(dict(base, eps=1e-3)), 300)                   # eps = 1e-3: K = 4, v* = 0.79
    assert p["K"] == 4, p["K"]
    close(p["v_star"], 0.79)
    c3 = normalize(dict(base, f=10, n=100))
    close(policy(c3, 0, 1, v=0.3)["E_NM"], 10 / 0.3, 1e-6)                # Thm 1: f K / (v delta) = 33.3
    close(policy(c3, 0, 1, v=0.3)["E_Na"], 10 * 0.7 / 0.3, 1e-6)          # 23.3
    close(policy(c3, 0, 1, v=0.3)["t_col"], 100 * sum(1 / i for i in range(1, 11)) / 0.3, 1e-6)
    import random
    rnd = random.Random(1)
    for _ in range(300):                                                   # incomplete beta vs exact sum
        n_ = rnd.randint(61, 3000); k_ = rnd.randint(0, n_ - 1); p_ = rnd.random()
        a_, b_ = binom_cdf(k_, n_, p_), _binom_cdf_sum(k_, n_, p_)
        assert abs(a_ - b_) < 1e-9, (n_, k_, p_, a_, b_)
    # Prop. 4 with a uniform pi reduces to pi fK (1 - v delta)/(v delta (1 - v eps)) + fK (Thm 1 remark)
    cu = normalize(dict(base, tau=1, pi_table=[[10 ** 9, 280]]))
    e = exposure_bound(cu, 1, 0.5, 0.0)["exposure"]
    close(e, 280 * 10 * 0.5 / 0.5 + 10, 1e-6 * e)
    print("theory.py: all paper checks pass")
