"""Corollary (even beta, one arc): decimation from beta = 2/k to beta = 2k on the circle.

1. The probabilities P(X = m) for an arc, beta = 4, N = 2 are compared with the
   triangular averages of those for beta = 1, N = 4 (formula for P(Y = n)).
2. The zeros of E[s^Y] are real for beta = 4, 6, 8, N = 4 and several arcs.
The densities are integrated over ordered configurations by Gauss-Legendre quadrature."""
import numpy as np


def ordered(k, a, b, n):
    """Nodes and weights for a < x_1 < ... < x_k < b."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = (x + 1) / 2, w / 2
    P, W, lo = np.zeros((1, 0)), np.ones(1), np.full(1, a)
    for _ in range(k):
        L = b - lo
        new = lo[:, None] + L[:, None] * x
        W = (W[:, None] * w * L[:, None]).ravel()
        P = np.concatenate([np.repeat(P, n, 0), new.reshape(-1, 1)], 1)
        lo = P[:, -1]
    return P, W


def chord(x, y):
    return np.abs(2 * np.sin((x - y) / 2))


def inner(P, beta):
    r = np.ones(len(P))
    for i in range(P.shape[1]):
        for j in range(i):
            r *= chord(P[:, i], P[:, j])
    return r ** beta


def law(N, beta, theta, n):
    """P(X = m), m = 0..N, for the arc (0, theta)."""
    p = []
    for k in range(N + 1):
        A, wa = ordered(k, 0.0, theta, n)
        B, wb = ordered(N - k, theta, 2 * np.pi, n)
        fa, fb, tot = inner(A, beta) * wa, inner(B, beta) * wb, 0.0
        for s in range(0, len(A), 200):
            M = np.ones((len(A[s:s + 200]), len(B)))
            for i in range(k):
                for j in range(N - k):
                    M *= chord(A[s:s + 200, i][:, None], B[:, j][None])
            tot += fa[s:s + 200] @ M ** beta @ fb
        p.append(tot)
    p = np.array(p)
    return p / p.sum()


def decimate(p, k, N):
    return np.array([sum(p[m] * max(k - abs(m - k * n), 0) for m in range(len(p))) / k
                     for n in range(N + 1)])


if __name__ == "__main__":
    for theta in (1.0, 2.5, 4.0):
        d, q = decimate(law(4, 1, theta, 12), 2, 2), law(2, 4, theta, 24)
        print(f"theta = {theta}: max difference {abs(d - q).max():.1e}")
    for beta in (4, 6, 8):
        for theta in (0.7, 1.6, 3.1, 4.5):
            z = np.roots(law(4, beta, theta, 13)[::-1])
            print(f"beta = {beta}, theta = {theta}: max |Im z|/|z| = {np.max(abs(z.imag) / abs(z)):.1e}, "
                  f"max Re z = {z.real.max():.2e}")
