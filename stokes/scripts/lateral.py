"""Lateral Borel-Pade sums of the formal mode at phi=0 on the Stokes ray arg sigma=pi/2, and the test of the Stokes operator S^+ beyond the first ring.
Phi_c(sigma) = 1 + int_0^{infty e^{i th}} e^{-sigma t} V_c(t) dt, V_c = sum_i c_{i+1}(c) t^i/i!, m_c = C_beta(c)^2 e^{-i c sigma} sigma^{-kappa c^2} Phi_c.
R: th=-pi/2+theta, U: th=-pi/2-theta.  Prediction: Phi^R_b - Phi^U_b = sum_{m>0} sum_r B_{m,r}(b) d_c^r G_c |_{c=b-m},
G_c = (C(c)^2/C(b)^2) e^{-i(c-b) sigma} sigma^{-kappa(c^2-b^2)} Phi^U_c(sigma).  Coefficients of each index are computed once (cache)."""
import functools
from mpmath import mp
from flint import acb, arb, acb_mat, ctx
from common import C2, limit_coeffs, coef_plus

DPS = 250
def _acb(z): return acb(arb(mp.nstr(mp.re(z), DPS + 10)), arb(mp.nstr(mp.im(z), DPS + 10)))
def _mp(z): return mp.mpc(mp.mpf(z.real.mid().str(DPS, radius=False)), mp.mpf(z.imag.mid().str(DPS, radius=False)))

def coeffs(n, c, N):
    """c_i(kappa,c), i<=N, at phi=0 (D_mode_rh coeffs.fourier, summed)"""
    ctx.dps = DPS
    kap = 2 / _acb(n); b = _acb(c); I = acb(0, 1); a = {0: acb(1)}; kb = kap * b * b; out = [acb(1)]
    for i in range(N):
        g = {m: v * (m - b)**2 for m, v in a.items()}; nx = {}
        for m in range(-i - 1, i + 2):
            if m == 0: continue
            gm = g.get(m, acb(0)); o = gm - (g.get(m - 1, acb(0)) + g.get(m + 1, acb(0))) / 2
            nx[m] = (-(kb + i) * a.get(m, acb(0)) + kap * o) / (I * m)
        nx[0] = -kap * ((1 + b)**2 * nx[-1] + (1 - b)**2 * nx[1]) / (2 * (i + 1))
        a = nx; out.append(sum(a.values(), acb(0)))
    return out

@functools.lru_cache(None)
def pade(nkey, ckey, L):
    n = mp.mpf(nkey) if not isinstance(nkey, tuple) else mp.mpf(nkey[0]) / nkey[1]
    c = mp.mpc(*map(mp.mpf, ckey.split('|')))
    cs = coeffs(n, c, 2 * L + 1); ctx.dps = DPS
    f = arb(1); v = []
    for i in range(2 * L):
        if i: f *= i
        v.append(cs[i + 1] / f)
    q = acb_mat([[v[L + r - 1 - k] for k in range(L)] for r in range(L)]).solve(acb_mat([[-v[L + r]] for r in range(L)]), algorithm="approx")
    Q = [acb(1)] + [q[k, 0].mid() for k in range(L)]
    P = [sum((Q[k] * v[r - k] for k in range(r + 1)), acb(0)) for r in range(L)]
    return P, Q

def _gl(k):
    x, w = mp.gauss_legendre_nodes(k) if hasattr(mp, 'gauss_legendre_nodes') else (None, None)
    return x, w
@functools.lru_cache(None)
def gauss(k):
    with mp.workdps(DPS):
        import mpmath
        nodes = []
        # Gauss-Legendre on [-1,1] via mpmath's quadrature object
        gl = mpmath.calculus.quadrature.GaussLegendre(mp)
        pts = gl.calc_nodes(5, int(DPS*3.4))   # 48 points
        return [(_acb(x), _acb(w)) for x, w in pts]

def laplace(PQ, sig, th, R=None):
    """int_0^{infty e^{i th}} e^{-sig t} P/Q dt, piecewise Gauss-Legendre (flint)"""
    ctx.dps = DPS
    P, Q = PQ; e = _acb(mp.exp(1j * th)); s = _acb(sig)
    a = float(mp.re(sig * mp.exp(1j * th)))
    R = R or 100.0 / a
    edges = [0.0]; r = 0.05
    while r < R: edges.append(r); r += min(max(r * 0.5, 0.05), 2.0)
    edges.append(R)
    tot = acb(0)
    for A, B in zip(edges[:-1], edges[1:]):
        aA = arb(A); aB = arb(B); h = (aB - aA) / 2; cc = (aB + aA) / 2; seg = acb(0)
        for x, w in gauss(0):
            t = (e * (cc + h * x)).mid()
            pp = acb(0)
            for co in reversed(P): pp = pp * t + co
            qq = acb(0)
            for co in reversed(Q): qq = qq * t + co
            seg += w * (-s * t).exp() * pp / qq
        tot += (seg * h * e).mid()
    return 1 + _mp(tot)

def key(n): return n if isinstance(n, tuple) else mp.nstr(n, DPS)
def Phi(n, c, sig, side, L, theta=0.35):
    th = {'R': -mp.pi / 2 + theta, 'U': -mp.pi / 2 - theta, 'Rd': mp.pi / 2 - theta, 'D': mp.pi / 2 + theta}[side]
    ck = mp.nstr(mp.re(c), DPS) + '|' + mp.nstr(mp.im(c), DPS)
    return laplace(pade(key(n), ck, L), sig, th)

def nval(n): return mp.mpf(n[0]) / n[1] if isinstance(n, tuple) else n

def G(n, b, c, sig, L, C2b, side='U'):
    nn = nval(n); kap = 2 / nn
    return C2(nn, c) / C2b * mp.exp(-1j * (c - b) * sig) * sig**(-kap * (c * c - b * b)) * Phi(n, c, sig, side, L)

def dG(n, b, c, sig, L, C2b, r, rho=mp.mpf('0.002'), K=10):
    if r == 0: return G(n, b, c, sig, L, C2b)
    vals = [G(n, b, c + rho * mp.exp(2j * mp.pi * k / K), sig, L, C2b) for k in range(K)]
    return mp.factorial(r) * mp.fsum(vals[k] * mp.exp(-2j * mp.pi * k * r / K) for k in range(K)) / K / rho**r
