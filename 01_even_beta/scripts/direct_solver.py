"""The thinned generating function of Sine_beta and its beta-derivative at beta = 2.

F_beta(s, gamma) = E_beta[prod_i (1 - gamma 1_[0, s](x_i))] = E_beta[(1 - gamma)^N(s)],

for the bulk point process of density 1, with N(s) the number of points in [0, s].

``generating_function`` computes F for every beta > 0. The counting function is
N = alpha(infinity) / (2 pi), where alpha solves the stochastic sine equation of
Killip-Stoiciu and Valko-Virag. The backward equation, in terms of the running
length sigma = 2 pi s exp(-beta t / 4), is

    d_sigma u = d_alpha u + 8 / (beta sigma) sin^2(alpha / 2) d_alpha^2 u,

with u(alpha + 2 pi) = (1 - gamma) u(alpha), u linear on [0, 2 pi] at sigma = 0, and
F = u(2 pi s, alpha = 0).

``log_derivative`` uses the determinantal ensemble only. For N points on a circle,

    d ln F / d beta = E_f[sum_{i<j} ln|e^{i x_i} - e^{i x_j}|] - (the same at f = 1),

where E_f is the determinantal measure deformed by f = 1 - gamma 1_J. Its kernel is
the resolvent R = K (1 - gamma 1_J K)^(-1). Corrections to N -> infinity are powers
of 1 / N^2.
"""

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

# Every beta: the backward equation --------------------------------------------


def _first_and_second_derivative(n, h):
    """Eighth-order central differences on n points, constant beyond the ends."""
    first = np.array([1 / 280, -4 / 105, 1 / 5, -4 / 5, 0, 4 / 5, -1 / 5, 4 / 105, -1 / 280]) / h
    second = np.array(
        [-1 / 560, 8 / 315, -1 / 5, 8 / 5, -205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560]
    )
    rows = np.repeat(np.arange(n), 9)
    columns = np.clip(rows + np.tile(np.arange(-4, 5), n), 0, n - 1)

    def matrix(stencil):
        return sparse.csr_matrix((np.tile(stencil, n), (rows, columns)), shape=(n, n))

    return matrix(first), matrix(second / h**2)


def _time_intervals(start, stop, step):
    """Steps in ln sigma: uniform at first, then uniform in sigma once sigma > 1."""
    fine = np.linspace(start, stop, 20001)
    clock = fine + np.exp(fine)
    count = max(1, int(np.ceil((clock[-1] - clock[0]) / step)))
    times = np.interp(np.linspace(clock[0], clock[-1], count + 1), clock, fine)
    return zip(times[:-1], times[1:], strict=True)


def generating_function(s, gamma, beta, step=0.05, time_step=0.05, start=1e-13):
    """F_beta(s, gamma) at the increasing lengths s, for any beta > 0.

    The coordinate y = ln tan(alpha / 4) resolves both ends of [0, 2 pi], and ln sigma
    is the time variable. Time stepping is the two-stage Gauss method of order 4.
    Errors are absolute, so results are meaningless once F is below about 1e-9.
    """
    s = np.atleast_1d(np.asarray(s, float))
    weight = 1 - gamma
    reach = -np.log(start) + 6
    n = 2 * int(np.ceil(reach / step)) + 1
    y = np.linspace(-reach, reach, n)
    sine = 1 / np.cosh(y)  # sin(alpha / 2)
    d1, d2 = _first_and_second_derivative(n, y[1] - y[0])
    diffusion = (2 / beta) * (d2 + sparse.diags(np.tanh(y)) @ d1)
    drift = sparse.diags(0.5 / sine) @ d1
    # u at alpha = 2 pi equals weight * u at alpha = 0.
    keep = sparse.identity(n, format="lil")
    keep[n - 1, n - 1] = 0
    keep[n - 1, 0] = weight
    keep = keep.tocsr()
    mask = np.ones(n)
    mask[-1] = 0
    mask = sparse.diags(mask)
    diffusion, drift = mask @ diffusion @ keep, mask @ drift @ keep
    u = 1 - gamma * (2 / np.pi) * np.arctan(np.exp(y))
    identity = sparse.identity(n, format="csc")
    nodes = 0.5 + np.array([-1, 1]) * np.sqrt(3) / 6
    tableau = np.array([[0.25, 0.25 - np.sqrt(3) / 6], [0.25 + np.sqrt(3) / 6, 0.25]])
    time, out = np.log(start), []
    for target in np.log(2 * np.pi * s):
        for left, right in _time_intervals(time, target, time_step):
            h = right - left
            stages = [diffusion + np.exp(left + c * h) * drift for c in nodes]
            system = sparse.bmat(
                [
                    [identity * (a == b) - h * tableau[a, b] * stages[a] for b in (0, 1)]
                    for a in (0, 1)
                ],
                format="csc",
            )
            k = splu(system).solve(np.concatenate([stage @ u for stage in stages]))
            u = u + h / 2 * (k[:n] + k[n:])
            u[-1] = weight * u[0]
        time = target
        out.append(u[0])
    return np.array(out)


# beta = 2: the resolvent --------------------------------------------------------

_ORDER = 16
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(_ORDER)
# Values at the nodes -> Legendre coefficients.
_TO_LEGENDRE = (
    np.polynomial.legendre.legvander(_NODES, _ORDER - 1).T
    * _WEIGHTS
    * (np.arange(_ORDER) + 0.5)[:, None]
)


def _legendre_q(z, count):
    """Legendre functions Q_0, ..., Q_{count - 1} on the real line, z != +-1."""
    q = np.empty((count, len(z)))
    q[0] = 0.5 * np.log(np.abs((1 + z) / (1 - z)))
    q[1] = z * q[0] - 1
    for m in range(1, count - 1):
        q[m + 1] = ((2 * m + 1) * z * q[m] - m * q[m - 1]) / (m + 1)
    far = np.abs(z) > 1.01  # forward recurrence is unstable there
    if far.any():
        x = z[far]
        top = count + 250
        ratio = np.zeros_like(x)  # Q_{m+1} / Q_m
        ratios = np.empty((top, len(x)))
        for m in range(top - 1, -1, -1):
            ratio = (m + 1) / ((2 * m + 3) * x - (m + 2) * ratio)
            ratios[m] = ratio
        for m in range(1, count):
            q[m, far] = q[m - 1, far] * ratios[m - 1]
    return q


def _log_moments(z):
    """Integrals over [-1, 1] of P_m(t) ln|t - z|, m < _ORDER."""
    q = _legendre_q(z, _ORDER + 1)
    out = np.empty((_ORDER, len(z)))
    out[0] = (1 + z) * np.log(np.abs(1 + z)) + (1 - z) * np.log(np.abs(1 - z)) - 2
    m = np.arange(1, _ORDER)[:, None]
    out[1:] = 2 * (q[2:] - q[:-2]) / (2 * m + 1)
    return out


def _panels(N, angle, levels=14):
    """Panel edges on the circle, refined geometrically towards the jumps 0 and angle."""

    def refine(lo, hi):
        count = max(2, int(np.ceil((hi - lo) * max(N / (2 * np.pi), 2))))
        edges = np.linspace(lo, hi, count + 1)
        width = edges[1] - edges[0]
        grade = 0.25 ** np.arange(levels, 0, -1)
        return np.concatenate(
            [[lo], lo + width * grade, edges[1:-1], hi - width * grade[::-1], [hi]]
        )

    return refine(0, angle), refine(angle, 2 * np.pi)


def _log_weights(edges, x, w):
    """Matrix L with sum_j L[i, j] g(x_j) = integral of g(y) ln|2 sin((x_i - y)/2)|."""
    d = x[:, None] - x
    d -= 2 * np.pi * np.round(d / (2 * np.pi))
    with np.errstate(divide="ignore", invalid="ignore"):
        smooth = np.where(d == 0, 0.0, np.log(np.abs(2 * np.sin(d / 2) / np.where(d == 0, 1, d))))
        L = w * np.where(d == 0, 0.0, np.log(np.abs(np.where(d == 0, 1, d))) + smooth)
    for p, (lo, hi) in enumerate(edges):
        half, columns = (hi - lo) / 2, slice(p * _ORDER, (p + 1) * _ORDER)
        z = (x - (hi + lo) / 2 + np.pi) % (2 * np.pi) - np.pi
        near = np.flatnonzero(np.abs(z / half) < 4)
        moments = _log_moments(z[near] / half)
        exact = (moments.T @ _TO_LEGENDRE + np.log(half) * _WEIGHTS) * half
        L[near, columns] = exact + w[columns] * smooth[near, columns]
    return L


def circle_log_derivative(N, angle, gamma):
    """d ln F / d beta at beta = 2 for N points on the circle and an arc of this angle.

    ``gamma`` is a sequence; one set of matrices serves all its values.
    """
    inside, outside = _panels(N, angle)
    edges = np.concatenate([np.stack([part[:-1], part[1:]], 1) for part in (inside, outside)])
    half = np.diff(edges, axis=1) / 2
    x = (edges.mean(1)[:, None] + half * _NODES).ravel()
    w = (half * _WEIGHTS).ravel()
    n_in = (len(inside) - 1) * _ORDER
    d = x[:, None] - x
    np.fill_diagonal(d, 1)
    K = np.sin(N * d / 2) / (2 * np.pi * np.sin(d / 2))
    np.fill_diagonal(K, N / (2 * np.pi))
    L = w[:, None] * _log_weights(edges, x, w)
    out = []
    for g in np.atleast_1d(gamma):
        f = np.ones(len(x))
        f[:n_in] = 1 - g
        solved = np.linalg.solve(np.eye(n_in) - g * K[:n_in, :n_in] * w[:n_in], K[:n_in])
        change = g * (K[:, :n_in] * w[:n_in]) @ solved  # R - K
        excess = f * (K.diagonal() + change.diagonal()) - K.diagonal()
        jump = np.outer(f, f)
        pair = (jump - 1) * K**2 + jump * change * (2 * K + change)
        out.append(0.5 * (excess @ L @ excess) - 0.5 * np.sum(L * pair))
    return np.array(out)


def log_derivative(s, gamma, sizes=(24, 32, 44, 60)):
    """d ln F / d beta at beta = 2, for one length s and a sequence gamma."""
    sizes = [int(np.ceil(N + 4 * s)) for N in sizes]
    values = np.array([circle_log_derivative(N, 2 * np.pi * s / N, gamma) for N in sizes])
    powers = np.array(sizes, float)[:, None] ** (-2.0 * np.arange(len(sizes)))
    return np.linalg.solve(powers, values)[0]
