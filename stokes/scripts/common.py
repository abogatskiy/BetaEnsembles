"""Shared definitions: the Stokes operator S^+ = S_n S_1 on functions of the mode index c (modes with amplitude C_beta(c)^2, D_mode_rh normalisation).
(S^+ f)(c) = sum_{l,j>=0} f_l(c) g_j(c) f(c - l n - j),
  f_l(c) = prod_{i=0}^{l-1} (1-w^i s)^2 / (q;q)_l,             s=e^{-2 pi i c}, w=e^{2 pi i n}, q=1/w      (n-family, e_q((1-s)^2 T_n))
  g_j(c) = w1^{-j} prod_{i=1}^{j} (1-w1^i Q)^2 / (q1;q1)_j,     Q=e^{-2 pi i c/n}, w1=e^{2 pi i/n}, q1=1/w1 (1-family, e_{q1}(w1^{-1}(1-w1 Q)^2 T_1))
g_j(c-ln)=g_j(c) because Q has period n.  S^- = P^{-1}(S^+)^{-1}P (P = reflection with Gaussian), given in closed form by stokes_minus().
Barnes-type amplitude C_beta(c)^2 and its ratios as in D_mode_rh."""
from mpmath import mp

def poch(x, q, k):
    r = mp.mpf(1)
    for i in range(k): r *= (1 - x * q**i)
    return r

def f_n(c, n, l):
    s = mp.exp(-2j * mp.pi * c); w = mp.exp(2j * mp.pi * n); q = 1 / w
    num = mp.mpf(1)
    for i in range(l): num *= (1 - w**i * s)**2
    return num / poch(q, q, l)

def g_1(c, n, j):
    Q = mp.exp(-2j * mp.pi * c / n); w1 = mp.exp(2j * mp.pi / n); q1 = 1 / w1
    num = mp.mpf(1)
    for i in range(1, j + 1): num *= (1 - w1**i * Q)**2
    return w1**(-j) * num / poch(q1, q1, j)

def coef_plus(c, n, j, l):
    """coefficient of m_{c-j-l n} in S^+ m (upper Stokes ray)"""
    return f_n(c, n, l) * g_1(c, n, j)

def coef_minus(c, n, j, l):
    """coefficient of m_{c+j+l n} in S^- m (lower ray); S^- = P^{-1}(S^+)^{-1}P, (S^+)^{-1} = (Z;q)_inf (Z1;q1)_inf.
    (Z;q)_inf = sum_l (-1)^l q^{l(l-1)/2} Z^l/(q;q)_l; conjugation by P maps s->1/s, T_n -> w^{-1} s^2 T_n^{-1}, Q->1/Q, T_1 -> w1^{-1} Q^2 T_1^{-1}."""
    # (P^{-1} h(s) T^l P) f (c) = h(1/s) (w^{-1} s^2 T^{-1})^l f;  (w^{-1}s^2T^{-1})^l = w^{-l} prod_{i=0}^{l-1} (w^{-i}s)^2 ... computed directly:
    s = mp.exp(-2j * mp.pi * c); w = mp.exp(2j * mp.pi * n); q = 1 / w
    Q = mp.exp(-2j * mp.pi * c / n); w1 = mp.exp(2j * mp.pi / n); q1 = 1 / w1
    # Z^l = prod_{i<l}(1-w^i s)^2 T^l ; after conjugation: prod_{i<l}(1-w^i/s')^2 evaluated with s'->1/s inside, times (w^{-1}s^2T^{-1})^l
    # (w^{-1} s^2 T^{-1})^l = w^{-l} s^2 (T^{-1} s^2 T) ... = w^{-l} prod_{i=0}^{l-1} (w^{-i} s)^2 T^{-l}
    A = (-1)**l * q**(l * (l - 1) // 2) / poch(q, q, l)
    hs = mp.mpf(1)
    for i in range(l): hs *= (1 - w**i / s)**2
    tw = w**(-l)
    for i in range(l): tw *= (w**(-i) * s)**2
    B = (-1)**j * q1**(j * (j - 1) // 2) / poch(q1, q1, j)
    # Z1 = w1^{-1}(1-w1 Q)^2 T_1, Z1^j = w1^{-j} prod_{i=1}^{j}(1-w1^i Q)^2 T_1^j ; conjugated: Q->1/Q, T_1 -> w1^{-1} Q^2 T_1^{-1}
    hq = w1**(-j)
    for i in range(1, j + 1): hq *= (1 - w1**i / Q)**2
    tq = w1**(-j)
    for i in range(j): tq *= (w1**(-i) * Q)**2
    # ordering: P^{-1}[(Z;q)(Z1;q1)]P = sum A h(1/s) twist_n  *  B h1(1/Q) twist_1 ; twist_n T^{-l} passes through functions of Q freely (Q has period n)
    # and the T_1^{-j} part passes through functions of s freely (s has period 1).  Result: coefficient of f(c + l n + j).
    return A * hs * tw * B * hq * tq

def C2(n, c):
    """C_beta(c)^2, n=beta/2, product formula of the paper with the tail by Richardson (as in X_referee_R/scripts/common.py)"""
    def f(j): return 2*mp.loggamma(1+n*j)-mp.loggamma(1+n*j+c)-mp.loggamma(1+n*j-c)+c*c/(n*(j+1))
    J=int(abs(c)/float(n))+4
    head=mp.mpc(1)
    for j in range(J):
        head*=mp.gamma(1+n*j)**2*mp.rgamma(1+n*j+c)*mp.rgamma(1+n*j-c)*mp.exp(c*c/(n*(j+1)))
    tail=mp.nsum(f,[J,mp.inf],method='richardson')
    return (head*mp.exp(tail-mp.euler*c*c/n))**2

def limit_coeffs(c, n0, m, kind='plus', eps_exp=45, dps=450, control=None):
    """B_{m,r}(c), r=0..rmax: the operator S^{+-} at rational n0 acting on d^r f(c-m) (or c+m for 'minus'),
    as the limit n -> n0 of sum_{j+l n0 = m} coef(c, n0+eps, j, l) f(c -+ j -+ l n), expanded in eps.  Returns list over r."""
    from fractions import Fraction
    with mp.workdps(dps):
        eps = mp.mpf(10)**(-eps_exp); n = mp.mpf(n0.numerator)/n0.denominator + eps if isinstance(n0, Fraction) else n0 + eps
        n0f = mp.mpf(n0.numerator)/n0.denominator if isinstance(n0, Fraction) else mp.mpf(n0)
        terms = [(j, l) for l in range(0, 64) for j in range(0, 64) if Fraction(j) + l*Fraction(n0) == Fraction(m)]
        co = coef_plus if kind == 'plus' else coef_minus
        sg = -1 if kind == 'plus' else 1
        out = []
        for r in range(len(terms)):
            v = 0
            for (j, l) in terms:
                x = co(c, n, j, l)
                if control: x *= control(c, n, j, l)
                v += x * (sg*l*eps)**r / mp.factorial(r)
            out.append(+v)
        return out, terms
