"""Faddeev's quantum dilogarithm Phi_b for real b>0 (b^2 = n), and the gauge function D.
Convention: Phi_b(z - i b^{+-1}/2) / Phi_b(z + i b^{+-1}/2) = 1 + exp(2 pi b^{+-1} z),  Phi_b -> 1 as Re z -> -inf,
  log Phi_b(z) = int_{R+i0} exp(-2izw) / (4 sinh(bw) sinh(w/b)) dw/w ,  |Im z| < c = (b+1/b)/2.
Implemented:
  logphi_int(z,b)  : integral representation, folded to (0,inf):
       int_0^inf [ i z/w^2 - i sin(2zw)/(2 w sinh(bw) sinh(w/b)) ] dw + i pi z^2/2 + i pi (b^2+b^-2)/24
  logphi_ser(z,b)  : sum_{m>=1} (-1)^m/(2 i m) [ e^{2 pi m b z}/sin(pi m b^2) + e^{2 pi m z/b}/sin(pi m/b^2) ],  Re z<0, b^2 irrational
  phi(z,b)         : any z (functional equations move Im z into the strip; integral there)
  Dgauge(c,n)      : D(c) = Phi_b(-i (c-(1-n)/2)/b),  D(c)/D(c-n) = 1-e^{-2 pi i c},  D(c)/D(c-1) = 1-e^{2 pi i/n} e^{-2 pi i c/n}
"""
from mpmath import mp, mpf, mpc, pi, exp, log, sin, sinh, quad, inf, sqrt

def logphi_int(z, b):
    z = mpc(z); b = mpf(b)
    B = b * b + 1 / b**2
    def full(w):
        return 1j * (z / w**2 - sin(2 * z * w) / (2 * w * sinh(b * w) * sinh(w / b)))
    def osc(w):
        return -1j * sin(2 * z * w) / (2 * w * sinh(b * w) * sinh(w / b))
    W = mpf(2)
    with mp.workdps(mp.dps + 25):
        a = quad(full, [0, mpf(1) / 8], method='gauss-legendre')
    rz = abs(z.real) + 1
    pts = [mpf(1) / 8] + [mpf(1) / 8 + k * (W - mpf(1) / 8) / int(4 * rz) for k in range(1, int(4 * rz) + 1)]
    a += quad(full, pts)
    a += quad(osc, [W, 2 * W, 4 * W, 8 * W, 16 * W, inf]) + 1j * z / W
    return a + 1j * pi * z**2 / 2 + 1j * pi * B / 24

def logphi_ser(z, b, tol=None):
    z = mpc(z); b = mpf(b); n = b * b
    tol = tol or mpf(10)**(-mp.dps - 3)
    X = exp(2 * pi * b * z); Xt = exp(2 * pi * z / b)
    s = mpc(0); m = 1; Xm = X; Xtm = Xt
    while True:
        t = (-1)**m / (2j * m) * (Xm / sin(pi * m * n) + Xtm / sin(pi * m / n))
        s += t
        if abs(Xm) + abs(Xtm) < tol and m > 5: break
        m += 1; Xm *= X; Xtm *= Xt
    return s

def phi(z, b, margin=None):
    """Phi_b(z) for any z away from poles: move Im z into |Im z| <= h - margin by the two functional equations."""
    z = mpc(z); b = mpf(b); h = (b + 1 / b) / 2
    margin = margin if margin is not None else min(b, 1 / b) / 2
    fac = mpc(1)
    # Phi(w + i e) = Phi(w) / (1 + e^{i pi e^2} e^{2 pi e w}),  e in {b, 1/b}   (e^{2pi e (w + i e/2)} = e^{i pi e^2} e^{2 pi e w})
    while z.imag > h - margin:
        e = b if b >= 1 / b else 1 / b
        if z.imag - e < -(h - margin): e = 1 / e
        w = z - 1j * e                      # Phi(z) = Phi(w)/(1+e^{i pi e^2} e^{2 pi e w})
        fac /= (1 + exp(1j * pi * e * e) * exp(2 * pi * e * w)); z = w
    while z.imag < -(h - margin):
        e = b if b >= 1 / b else 1 / b
        if z.imag + e > h - margin: e = 1 / e
        w = z + 1j * e                      # Phi(z) = Phi(w) (1 + e^{i pi e^2} e^{2 pi e z})  [Phi(w)=Phi(z)/(1+..e^{2pi e z})]
        fac *= (1 + exp(1j * pi * e * e) * exp(2 * pi * e * z)); z = w
    return fac * exp(logphi_int(z, b))

def Dgauge(c, n):
    b = sqrt(mpf(n))
    return phi(-1j * (mpc(c) - (1 - mpf(n)) / 2) / b, b)
