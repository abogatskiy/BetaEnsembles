"""Theorem 3 (beta = 6 system) and the closed formula for beta = 4, against the direct solution of the backward equation."""
import numpy as np
from scipy.integrate import solve_ivp
from direct_solver import generating_function as direct
from even_beta import series


def rhs(l, y):
    b, h, q, I4, J6, f, g0, g1 = y          # b = lam U, q = (lam U)', I4 = int U, J6 = ln F_2
    U = b / l
    a = l * U * U - h
    return [q, -U * U, 2 * a * U - b, U, h,
            (-2 * U * g0 + 2 * q / l * g1) / 3,
            (-2 * U * f + (1 + 2 * h / l - 2 * U * U) * g1) / 3,
            (2 * g1 / l - g0) / 3]


def solve(lam, s, lam0=1e-4):
    k = (1 - s) / np.pi
    U, h, q, _, _ = series(1, k, 8)
    p = lam0 ** np.arange(9)
    U0 = p @ U
    y0 = [lam0 * U0, p @ h, p @ q, -k * lam0, -k * lam0, 1.0, 2 * k * lam0 / 3, -k * lam0**2 / 6]
    return solve_ivp(rhs, (lam0, lam[-1]), y0, t_eval=lam, method="DOP853", rtol=1e-12, atol=1e-15).y


def F2(x, s):
    """F_2(x; s) from J6 = ln F_2 at lam = pi x."""
    return np.exp(solve(np.pi * x, s)[4])


if __name__ == "__main__":
    x = np.array([0.3, 0.7, 1.2])
    for s in (0.4, 0.0):
        four = np.sqrt(F2(2 * x, s)) * np.cosh(solve(2 * np.pi * x, s)[3] / 2)
        y = solve(3 * np.pi * x, s)
        lam = 3 * np.pi * x
        six = np.cbrt(F2(3 * x, s)) * (y[5] - y[0] / lam * y[7])
        for beta, val in ((4, four), (6, six)):
            ref = direct(x, 1 - s, beta, step=0.04, time_step=0.02)
            print("beta=%d s=%.1f  max difference %.1e" % (beta, s, abs(val - ref).max()))
