"""Long intervals at beta = 4 and 6, 0 < s < 1, against
  F ~ sum_k s^x e^{-2 pi i k x} (2 pi x)^{-4(b+k)^2/beta} C_beta(b+k)^2 (1 + O(1/x)),   s = e^{-2 pi i b}.
The amplitudes are fitted linearly, with a power series in 1/x for each k."""
import os
import sys
import numpy as np
import mpmath as mp
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '01_even_beta', 'scripts'))


def C(beta, b):
    """lim N^(2b^2/beta) prod_{j<N} Gamma(1+beta j/2)^2 / (Gamma(1+beta j/2+b) Gamma(1+beta j/2-b)), beta = 2n, by Barnes G."""
    n = beta // 2
    G = lambda z: mp.barnesg(z)
    return mp.fprod(G(mp.mpf(i) / n + b / n) * G(mp.mpf(i) / n - b / n) / G(mp.mpf(i) / n) ** 2 for i in range(1, n + 1))


def solve(s, stop, points):
    """lam, U, h, ln F_2(lam/pi), int U, and f, g0, g1 of the beta = 6 system."""
    k, e = (1 - s) / np.pi, 1e-3
    from even_beta import series
    U, h, q, d, _ = series(3, k, 8)
    p = e ** np.arange(9)
    d = p @ np.array(d) * np.array([1, 1, e])      # r = F_2^(1/3) (f, g0, g1)
    lnF, I = (p @ (np.array(c) / np.arange(1, 10)) * e for c in (h, U))
    z0 = np.r_[e * (p @ U), p @ q, p @ h, lnF, I, d * np.exp(-lnF / 3)]

    def rhs(l, z):
        b, q, h, _, _, f, g0, g1 = z
        U = b / l
        return [q, 2 * b**3 / l**2 - 2 * h * U - b, -U * U, h, U, (-2 * U * g0 + 2 * q / l * g1) / 3,
                (-2 * U * f + (1 + 2 * h / l - 2 * U * U) * g1) / 3, (2 / l * g1 - g0) / 3]

    lam = np.linspace(stop / 12, stop, points)
    return lam, solve_ivp(rhs, (e, stop), z0, t_eval=lam, method="DOP853", rtol=3e-14, atol=1e-16).y


def fit(x, ratio, beta, b, shifts):
    """ratio = F s^-x (2 pi x)^(4 b^2/beta) as a sum over k of amplitudes times series in 1/x."""
    X, columns, first = 2 * np.pi * x, [], []
    for k, terms in shifts:
        first.append(len(columns))
        base = np.exp(-1j * k * X) * X ** complex(-4 * (2 * b * k + k * k) / beta)
        columns += [base / (X / X[0]) ** j for j in range(terms)]
    A = np.array(columns).T
    c, *_ = np.linalg.lstsq(A, ratio.astype(complex), rcond=None)
    return {k: c[i] for (k, _), i in zip(shifts, first)}, c[1] * X[0] / c[0], abs(A @ c - ratio).max()


if __name__ == "__main__":
    for s in (0.7, 0.4, 0.1):
        b = 1j * np.log(s) / (2 * np.pi)
        lam, z = solve(s, 400.0, 3000)
        lnF, I, f, g1, U = z[3], z[4], z[5], z[7], z[0] / lam
        print("s=%.1f  int_0^inf U - ln(s)/2 ~ %.1e (tail O(1/lam))" % (s, I[-1] - np.log(s) / 2))
        for beta, F in ((2, np.exp(lnF)), (4, np.exp(lnF / 2) * np.cosh(I / 2)), (6, np.exp(lnF / 3) * (f - U * g1))):
            x = lam / (np.pi * beta / 2)
            ratio = np.exp(-x * np.log(s)) * F * (2 * np.pi * x) ** (4 * b * b / beta).real
            amp, e1, res = fit(x, ratio, beta, b, [(0, 9), (1, 7), (-1, 7), (2, 4), (-2, 4)])
            out = []
            for k in (0, 1, -1, 2):
                exact = complex(C(beta, mp.mpc(b + k)) ** 2)
                out.append("k=%+d %.1e" % (k, abs(amp[k] - exact) / abs(exact)))
            print("  beta=%d C^2=%.12f  relative errors: %s; 1/(2 pi x) coefficient / (i b^3) = %.6f (16/beta^2 = %.6f); residual %.0e"
                  % (beta, complex(C(beta, mp.mpc(b)) ** 2).real, "  ".join(out), (e1 / (1j * b**3)).real, 16 / beta**2, res), flush=True)
