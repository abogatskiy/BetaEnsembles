"""F_beta(x; s) for even beta = 2n, from the RH problem of the thinned sine kernel at length n x.

With lam = pi n x and k = (1-s)/pi, the coefficients of the Lax pair are given by U and h:
  h' = -U^2,  (lam U)'' = 2 lam U^3 - 2 h U - lam U,  U(0) = h(0) = -k,
  a = C11 = lam U^2 - h,  q = C21 = -C12 = (lam U)',  b = B12 = B21 = lam U.
The row vector r = (r1, r2) of polynomials in y, deg r1 <= max(n-3, 0), deg r2 <= max(n-2, 0), solves
  n r_lam = [((1+y^2) r')' + 2 r'(yB + C)]/lam + (1+y^2)(-r1', r2') + r[h + (2-n) y E + (1-n) U].
We store r in powers of t = lam y. Then the solution with r(0) = (1, 0) is analytic at lam = 0, for every n.
F is the limit of r1 Psi_11 + r2 Psi_21 as y -> +infinity.
"""
import sys
from fractions import Fraction
import numpy as np
from scipy.integrate import solve_ivp


def _operators(n):
    """Integer matrices A0, ..., with n lam d' = (A0 + lam^2 A2 + lam h + lam U AU + a lam Aa + q lam Aq) d."""
    m1, m2 = max(n - 3, 0) + 1, max(n - 2, 0) + 1
    size = m1 + m2
    ops = {name: np.zeros((size, size), dtype=int) for name in ("A0", "A2", "AU", "Aa", "Aq")}

    def add(name, comp, power, col, value):
        if 0 <= power < (m1, m2)[comp]:
            ops[name][comp * m1 + power, col] += value

    for comp, count, sign in ((0, m1, -1), (1, m2, 1)):
        for m in range(count):
            col = comp * m1 + m
            add("A0", comp, m, col, m * (m + 1) - n * m)          # (y^2 r')' and the change of variable
            add("A0", comp, m + 1, col, sign * m)                 # +- y^2 r'
            if comp == 1:
                add("A0", 1, m + 1, col, 2 - n)
            add("A2", comp, m - 1, col, sign * m)                 # +- r'
            add("A2", comp, m - 2, col, m * (m - 1))              # r''
            add("AU", 1 - comp, m, col, 2 * m + 1 - n)            # 2 y r' U + (1-n) r U
            add("Aa", comp, m - 1, col, -2 * sign * m)            # 2 r' C, diagonal part
            add("Aq", 1 - comp, m - 1, col, 2 * sign * m)         # 2 r' C, off-diagonal part (C21 = q, C12 = -q)
    return m1, m2, ops


def plain_powers(n):
    """The same system for coefficients of powers of y: n lam c' = (B0 + lam B1 + lam h + lam U AU + a Aa + q Aq) c.

    Powers of lam y are natural at lam = 0, but badly scaled once lam is large."""
    m1, m2, ops = _operators(n)
    degree = np.r_[np.arange(m1), np.arange(m2)]
    shift = degree[:, None] - degree
    B0 = np.where(shift == 0, ops["A0"], 0) + n * np.diag(degree) + np.where(shift == -2, ops["A2"], 0)
    B1 = np.where(shift == 1, ops["A0"], 0) + np.where(shift == -1, ops["A2"], 0)
    return m1, m2, degree, B0, B1, ops["AU"], ops["Aa"], ops["Aq"]


def _conv(a, b, m):
    return sum((a[i] * b[m - i] for i in range(m + 1)), 0 * a[0])


def series(n, k, order):
    """Power series in lam of U, h, r and F; exact if k is a Fraction."""
    one = k / k
    U, h = [-k], [-k]
    U2 = []
    for m in range(order):
        U2.append(_conv(U, U, m))
        h.append(-U2[m] / (m + 1))
        # coefficient of lam^m in (lam U)'' : (m+2)(m+1) U_{m+1}
        rhs = -2 * _conv(h, U, m) + ((2 * _conv(U2, U, m - 1) - U[m - 1]) if m else 0)
        U.append(rhs / ((m + 2) * (m + 1)))
    U2.append(_conv(U, U, order))
    a = [(U2[m - 1] if m else 0) - h[m] for m in range(order + 1)]
    q = [(m + 1) * U[m] for m in range(order + 1)]
    m1, m2, ops = _operators(n)
    exact = isinstance(k, Fraction)
    mats = {key: v.astype(object if exact else float) for key, v in ops.items()}
    size = m1 + m2
    d = [np.array([one] + [0 * one] * (size - 1), dtype=object if exact else float)]
    for m in range(1, order + 1):
        known = mats["A2"] @ d[m - 2] if m > 1 else 0 * d[0]
        for j in range(m):
            v = d[m - 1 - j]
            known = known + h[j] * v + U[j] * (mats["AU"] @ v) + a[j] * (mats["Aa"] @ v) + q[j] * (mats["Aq"] @ v)
        # n m - A0 is lower triangular in each block, with diagonal n m + i(n - 1 - i) > 0
        x = 0 * known
        for i in range(size):
            x[i] = (known[i] + (mats["A0"][i, :i] @ x[:i] if i else 0)) / (n * m - mats["A0"][i, i])
        d.append(x)
    # Psi_11, Psi_21 at infinity: coefficients of t^-j as series in lam
    get = lambda s, m: s[m] if 0 <= m <= order else 0 * one
    f, g = [[one] + [0 * one] * order], [[0 * one] * (order + 1)]
    zero = [0 * one] * (order + 1)
    b = [0 * one] + U[:order]
    at = lambda L, j: L[j] if j >= 0 else zero
    for j in range(1, m2):
        g.append([-(get(at(g, j - 2), m - 2) + _conv(b, f[j - 1], m) + (_conv(q, at(f, j - 2), m - 1) - _conv(a, at(g, j - 2), m - 1) if m else 0)
                    + (j - 1) * g[j - 1][m] + (j - 3) * get(at(g, j - 3), m - 2)) for m in range(order + 1)])
        f.append([-((j - 2) * get(at(f, j - 2), m - 2) + _conv(b, g[j], m)
                    + (_conv(a, f[j - 1], m - 1) - _conv(q, g[j - 1], m - 1) if m else 0)) / j for m in range(order + 1)])
    F = [sum((_conv([v[i] for v in d], f[i], m) for i in range(m1)), 0) + sum((_conv([v[m1 + i] for v in d], g[i], m) for i in range(m2)), 0)
         for m in range(order + 1)]
    return U, h, q, d, F


def generating_function(x, s, n, start=0.1):
    """F_{2n}(x; s) at increasing lengths x, for 0 <= s < 1.

    Rounding errors leave the invariant subspace of Proposition 3.2 and then grow like exp(pi x (n - 3))."""
    x = np.atleast_1d(np.asarray(x, float))
    if np.pi * x[-1] * (n - 3) > 16:
        raise ValueError("too long an interval for double precision: use continuation.even_value")
    U, h, q, d, _ = series(n, (1 - s) / np.pi, 16)
    m1, m2, degree, *mats = plain_powers(n)
    B0, B1, AU, Aa, Aq = (m.astype(float) for m in mats)
    lam = np.pi * n * x
    lam0 = min(start, lam[0])
    p = lam0 ** np.arange(17)
    z0 = np.concatenate([[lam0 * (p @ U), p @ h, p @ q], lam0**degree * (p @ np.array(d))])

    def rhs(l, z):
        U, h, q = z[0] / l, z[1], z[2]
        a = l * U * U - h
        mat = (B0 + a * Aa + q * Aq) / l + B1 + U * AU
        return np.concatenate([[q, -U * U, 2 * a * U - z[0]], (mat @ z[3:] + h * z[3:]) / n])

    z = solve_ivp(rhs, (lam0, lam[-1]), z0, t_eval=lam, method="DOP853", rtol=1e-12, atol=1e-15).y
    b, h, q = z[:3]
    a = b * b / lam - h
    f, g = [1 + 0 * lam], [0 * lam]
    at = lambda L, j: L[j] if j >= 0 else 0 * lam
    for j in range(1, m2):
        g.append(-(lam**2 * (at(g, j - 2) + (j - 3) * at(g, j - 3)) + b * f[j - 1] + lam * (q * at(f, j - 2) - a * at(g, j - 2)) + (j - 1) * g[j - 1]))
        f.append(-((j - 2) * lam**2 * at(f, j - 2) + b * g[j] + lam * (a * f[j - 1] - q * g[j - 1])) / j)
    c = z[3:] / lam ** degree[:, None]
    return sum(c[i] * f[i] for i in range(m1)) + sum(c[m1 + i] * g[i] for i in range(m2))


def repulsion_coefficient(n, k):
    """Coefficient of lam^(2n+2) in F: E[X] = x, and rho_2(r) ~ c (2 pi r)^beta, c = n^(2n) n!^3/((2n)!(3n)!)."""
    from math import factorial as fac
    c = Fraction(n ** (2 * n) * fac(n) ** 3, fac(2 * n) * fac(3 * n))
    return k * k * c * Fraction(2, n) ** (2 * n) / (n * n * (2 * n + 1) * (2 * n + 2))


if __name__ == "__main__":
    k = Fraction(2, 7)
    for n in range(1, 10):
        F = series(n, k, 2 * n + 2)[-1]
        ok = F[0] == 1 and F[1] == -k / n and not any(F[2 : 2 * n + 2]) and F[2 * n + 2] == repulsion_coefficient(n, k)
        print("beta=%2d exact small-x expansion:" % (2 * n), ok, flush=True)
    from direct_solver import generating_function as direct

    x = np.array([0.3, 0.7, 1.2, 2.0])
    for n in range(1, 6):
        for s in (0.4, 0.0):
            A, B = generating_function(x, s, n), direct(x, 1 - s, 2 * n, step=0.04, time_step=0.02)
            print("beta=%2d s=%.1f" % (2 * n, s), A, " max diff %.1e" % abs(A - B).max(), flush=True)
