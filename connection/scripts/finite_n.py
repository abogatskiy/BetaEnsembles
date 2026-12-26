"""Theorem (circular ensemble): F_N(e^{i pi} t0) = sum_m P_{N,m}(t0) W_m.
Left side: the contour integral of the paper (w = 2 pi) at theta = t0 e^{i(pi - eps)}, principal branches, no phase rule
put in by hand.  Right side: probabilities at theta = t0 and the q-multinomial polynomials.
The unnormalized integrals are compared (the factor N!/Z_N is common)."""
from itertools import product
import numpy as np
from mpmath import mp, mpf, mpc, expj, sin, quad, pi

def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2

def simplex(k, a, b, n):
    """nodes, weights for a < u_1 < ... < u_k < b"""
    if k == 0: return np.zeros((1, 0)), np.ones(1)
    x, w = gauss(n)
    U, V = np.zeros((1, 0)), np.ones(1); low = np.full(1, a)
    for _ in range(k):                         # u_next uniform on (previous, b)
        span = b - low
        nxt = low[:, None] + span[:, None]*x
        V = (V[:, None]*span[:, None]*w).ravel()
        U = np.hstack([np.repeat(U, n, axis=0), nxt.reshape(-1, 1)])
        low = nxt.ravel()
    return U, V

def integral(theta, t0, N, m, beta, n):
    """integer beta: (2 sin(D/2))^beta is entire and no branch arises"""
    A, wa = simplex(m, 0, t0, n); B, wb = simplex(N-m, t0, 2*np.pi, n)
    za = A*theta/t0
    zb = theta + (B-t0)*(2*np.pi-theta)/(2*np.pi-t0)
    Z = np.hstack([np.repeat(za, len(wb), axis=0), np.tile(zb, (len(wa), 1))])
    f = np.ones(len(Z), dtype=complex)
    for i in range(N):
        for j in range(i+1, N): f *= (2*np.sin((Z[:, j]-Z[:, i])/2))**beta
    jac = (theta/t0)**m * ((2*np.pi-theta)/(2*np.pi-t0))**(N-m)
    return jac * np.dot(np.outer(wa, wb).ravel(), f)

def W(m, q, s):
    W_ = lambda m, s: 1 if m == 0 else (W_(m-1, s) - (1-s)**2*W_(m-1, q*s))/s
    return W_(m, s)

s = 0.37 + 0.21j
print('integer beta (Gauss quadrature)')
for beta, N, n in product((1, 3), (2, 3, 4), (16,)):
    t0, q = 1.1, (-1)**beta
    lhs = sum(s**m * integral(-t0, t0, N, m, beta, n) for m in range(N+1))
    P = [integral(t0, t0, N, m, beta, n) for m in range(N+1)]
    rhs = sum(P[m]*W(m, q, s) for m in range(N+1))
    bad = sum(P[m]*W(m, -q, s) for m in range(N+1))
    print(f'  beta={beta} N={N}: relative difference {abs(lhs-rhs)/abs(rhs):.1e}   control q -> -q: {abs(lhs-bad)/abs(rhs):.1e}')

print('non-integer beta, N = 2 (tanh-sinh with principal powers)')
mp.dps = 20
def pair(d, beta):                       # (2 sin(d/2))^beta, continued as in the paper
    if d == 0 or d == 2*pi: return mpc(0)
    h = 2*sin(d/2)/(d*(2*pi-d))
    return d**beta * (2*pi-d)**beta * h**beta
def two(theta, t0, m, beta):
    zc = lambda u: u*theta/t0
    zr = lambda u: theta + (u-t0)*(2*pi-theta)/(2*pi-t0)
    jc, jr = theta/t0, (2*pi-theta)/(2*pi-t0)
    # where the difference of two points crosses 0 or 2 pi on the negative axis
    def cuts(y, lo, hi):
        pts = [t0 + (v+t0)*(2*pi-t0)/(2*pi+t0) for v in (y, y+2*pi)]
        return [lo] + sorted(p for p in pts if lo < p < hi) + [hi]
    if m == 2:
        return jc**2 * quad(lambda a: quad(lambda b: pair(zc(b)-zc(a), beta), [a, t0]), [0, t0])
    if m == 1:
        return jc*jr * quad(lambda a: quad(lambda b: pair(zr(b)-zc(a), beta), cuts(-a, t0, 2*pi)), [0, t0])
    kink = t0 + (2*pi - t0)*t0*2/(2*pi+t0)      # images of the arc [-t0, 0]
    def inner(a):
        ya = -t0 + (a-t0)*(2*pi+t0)/(2*pi-t0)
        return quad(lambda b: pair(zr(b)-zr(a), beta), cuts(ya, a, 2*pi))
    return jr**2 * quad(inner, sorted([t0, kink, 2*pi-(kink-t0), 2*pi]))
for beta in (mpf('1.3'),):
    t0 = mpf('1.1'); q = expj(pi*beta); ms = mpc('0.37', '0.21')
    near = t0*expj(pi - mpf('1e-14'))
    lhs = sum(ms**m * two(near, t0, m, beta) for m in range(3))
    P = [two(t0, t0, m, beta) for m in range(3)]
    rhs = sum(P[m]*W(m, q, ms) for m in range(3))
    bad = sum(P[m]*W(m, 1/q, ms) for m in range(3))
    print(f'  beta={beta}: relative difference {float(abs(lhs-rhs)/abs(rhs)):.1e}   control q -> 1/q: {float(abs(lhs-bad)/abs(rhs)):.1e}')
