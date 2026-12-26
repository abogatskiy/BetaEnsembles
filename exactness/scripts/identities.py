"""Identities used in Section "Rational beta" of exactness.tex.
(1) Kummer matrices K_c at i and at -i: jumps, determinant and first coefficient, numerically, 30 digits.
(2) Lemma lem:system: action of the backward operator on rho*omega_v and on g e^{lam z} omega_R P; eigenvalues 2i(b-1-a), symbolically.
(3) The gauge factors close up to Q = F e^{-2iq lam} lam^{-4 sum c_j}; degrees of the outer factors.
(4) Lemma lem:ode: divisors (k'-k)-p*l vanish only for k=k', l=0.
Run: python identities.py     (a few seconds)
Expected: first column of (1) below 1e-20, control 0.1 or larger; K_1 errors about 1e-10 (they are O(1/r), r=1e11); True elsewhere."""
import mpmath as mp, sympy as sp, itertools
mp.mp.dps = 30; I = mp.mpc(0, 1)
def U(a, r, th):
    """U(a,1,r e^{i th}) on the universal cover"""
    m = 0
    while th > mp.pi: th -= 2*mp.pi; m += 1
    while th <= -mp.pi: th += 2*mp.pi; m -= 1
    x = r*mp.expj(th)
    return mp.hyperu(a, 1, x)-2*mp.pi*I*m*mp.rgamma(a)*mp.hyp1f1(a, 1, x)
pw = lambda r, th, a: mp.exp(a*(mp.log(r)+I*th))
def rows(c, sg):
    """v- and R-functions (without e^zeta in R) of both rows; sg=+1 at i, sg=-1 at -i; arguments (r,th) on the cover"""
    s = mp.exp(-2*mp.pi*I*c); e = (1-s)**2
    if sg > 0:
        k1 = -2*mp.pi*I*mp.exp(-I*mp.pi*c)*mp.rgamma(-c)**2/e; k2 = -mp.gamma(1-c)**2*e*mp.exp(I*mp.pi*(c-1))/(2*mp.pi*I)
        v = (lambda r, t: U(-c, r, t), lambda r, t: k2*U(1-c, r, t)); R = (lambda r, t: k1*U(1+c, r, t+mp.pi), lambda r, t: U(c, r, t+mp.pi))
    else:
        k1 = 2*mp.pi*I*mp.exp(-I*mp.pi*c)*mp.rgamma(c)**2/e; k2 = mp.gamma(1+c)**2*e*mp.exp(I*mp.pi*(c+1))/(2*mp.pi*I)
        v = (lambda r, t: U(c, r, t), lambda r, t: k2*U(1+c, r, t)); R = (lambda r, t: k1*U(1-c, r, t-mp.pi), lambda r, t: U(-c, r, t-mp.pi))
    return s, e, v, R, k1, k2
for c in (mp.mpc('0.23', '-0.31'), mp.mpc('-1.4', '0.2')):
    for sg in (1, -1):
        s, e, v, R, k1, k2 = rows(c, sg); err = 0; ctl = 0
        for r, t in ((mp.mpf('1.3'), mp.mpf('-0.4')*sg), (mp.mpf('4.1'), mp.mpf('-2.7')*sg)):
            z = r*mp.expj(t)
            for i in range(2):                       # v - s M v = (1-s)^2 R,  M: arg -> arg + 2 pi sg
                err = max(err, abs((v[i](r, t)-s*v[i](r, t+2*mp.pi*sg))/(e*mp.exp(z)*R[i](r, t))-1))
                ctl = max(ctl, abs((v[i](r, t)-s*1.1*v[i](r, t+2*mp.pi*sg))/(e*mp.exp(z)*R[i](r, t))-1))
            K = mp.matrix(2, 2)
            for i in range(2): K[i, 0] = v[i](r, t)*pw(r, t, -sg*c); K[i, 1] = R[i](r, t)*pw(r, t+sg*mp.pi, sg*c)
            err = max(err, abs(mp.det(K)-1))
        # first coefficients
        r = mp.mpf(10)**11; t = mp.mpf('-1')*sg; z = r*mp.expj(t)
        K1 = [z*(v[0](r, t)*pw(r, t, -sg*c)-1), z*R[0](r, t)*pw(r, t+sg*mp.pi, sg*c), z*v[1](r, t)*pw(r, t, -sg*c), z*(R[1](r, t)*pw(r, t+sg*mp.pi, sg*c)-1)]
        print('(1) c=%s sign %+d: jumps and det %.0e  control %.0e; K_1 - [-c^2, -k1, k2, c^2]: %.0e' % (mp.nstr(c), sg, err, ctl, max(abs(x-y) for x, y in zip(K1, (-c*c, -k1, k2, c*c)))))
# (2)
z, lam, b, n, p, a = sp.symbols('z lam b n p a'); w = 1+z**2; i = sp.I
ld = lambda *t: sum(e/(z-r) for r, e in t)          # logarithmic z-derivative of prod (z-r)^e
A = lam*w*ld((i, b), (-i, -b))                       # lam w omega'/omega for v
lz = lam+ld((i, -b+a), (-i, b-p+n+p-2-a)); llam = z-i-2*b/lam     # log-derivatives of g e^{lam z} omega_R P
q = sp.simplify(n*lam*llam-(w*(lz**2+sp.diff(lz, z))+2*z*lz)+lam*w*lz)
co = [sp.simplify(sp.expand(sp.simplify(q)).coeff(lam, m)) for m in range(3)]
print('(2)', sp.simplify(A-2*i*b*lam) == 0, co[2] == 0, sp.simplify(co[1]-2*i*(b-1-a)) == 0)
# (3)
ok = True
for P_, q_ in ((1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (5, 3), (4, 5)):
    N = sp.Rational(P_, q_); c = [b-j*N for j in range(q_)]
    gv = [(0, 0)]                                   # exponents (of e^{i lam}, of lam); F enters only at the closure
    for j in range(1, q_): gv.append((gv[-1][0]+2, gv[-1][1]+2*c[j-1]+2*c[j]))
    gR0 = (-1, -2*c[0]); cl = (1+gv[-1][0]-gR0[0], 2*c[-1]+gv[-1][1]-gR0[1])     # = F/Q
    ok &= cl[0] == 2*q_ and sp.expand(cl[1]-4*sum(c)) == 0 and sp.expand(sum(c)-q_*b+sp.Rational(P_*(q_-1), 2)) == 0
    ok &= all(sp.expand(c[j-1]-c[j]-N) == 0 for j in range(1, q_)) and sp.expand(c[-1]-c[0]-N+P_) == 0
print('(3)', ok)
print('(4)', all((k2-k1-P_*l != 0) or (k1 == k2 and l == 0) for P_ in range(1, 9) for k1 in range(P_) for k2 in range(P_) for l in range(-5, 6)))
