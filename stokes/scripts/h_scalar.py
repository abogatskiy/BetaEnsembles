"""H for single modes at rational n = p/q, hence for all F. Modes are Borel-Pade sums, sigma = 2 pi x.
Left:  M(c; r e^{i(pi-d)}), Laplace direction -pi/2+e, e<d (the first Borel ray is not crossed from the positive axis).
Right: S(c; r e^{-id}) = sum_{m in Z+nZ, m>=0} sum_r B_{m,r}(c) d^r (PM)(c-m), (PM)(c) = e^{-2 pi i c^2/n} M(-c), B = n0 -> n limits of S_n S_1.
A scalar h(s^q,F) = 1 + sum_{j>=1} h_j(s^q) F^j would add h_j S(c-pj). Residuals of three c with equal s^q give h_1 separately; a true
scalar needs the same h_1 at each."""
import sys; from fractions import Fraction; from multiprocessing import Pool
import lateral as La; La.DPS=110
from mpmath import mp; mp.dps=60
from common import C2,limit_coeffs
r0,d,e=mp.mpf(4),mp.mpf('0.55'),mp.mpf('0.27'); K=20; rho=mp.mpf('0.1')
def mode(a):
    n0,c,left,L=a; mp.dps=60; n=mp.mpf(n0.numerator)/n0.denominator
    lg=mp.log(r0)+1j*((mp.pi-d) if left else -d); th=(-mp.pi/2+e) if left else d
    Ph=La.laplace(La.pade((n0.numerator,n0.denominator),mp.nstr(mp.re(c),50)+'|'+mp.nstr(mp.im(c),50),L),mp.exp(lg),th)
    return C2(n,c)*mp.exp(-1j*c*mp.exp(lg)-2*c*c/n*lg)*Ph
def run(pool,n0,cs,mmax,L):
    n=mp.mpf(n0.numerator)/n0.denominator; q=n0.denominator; p=n0.numerator
    ms=sorted({Fraction(j)+l*n0 for j in range(20) for l in range(40) if j+l*n0<=mmax})
    jobs=[(n0,-(c-mp.mpf(m.numerator)/m.denominator+rho*mp.expjpi(mp.mpf(2*k)/K)),False,L) for c in cs for m in ms for k in range(K)]
    V=pool.map(mode,jobs,chunksize=2); M=pool.map(mode,[(n0,c,True,L) for c in cs]); i=0
    for c,lhs in zip(cs,M):
        T={}; T0={}
        for m in ms:
            f=[]
            for k in range(K):
                cp=-jobs[i][1]; f.append(mp.exp(-2j*mp.pi*cp*cp/n)*V[i]); i+=1
            B,_=limit_coeffs(c,n0,m)
            t=[B[r]*mp.factorial(r)/rho**r*mp.fsum(f[k]*mp.expjpi(-mp.mpf(2*k*r)/K) for k in range(K))/K for r in range(len(B))]
            T[m]=mp.fsum(t); T0[m]=t[0]
        S=mp.fsum(T.values()); N=lambda z:mp.nstr(abs(z)/abs(lhs),3)
        print(f'n={n0} L={L} c={mp.nstr(c,4)}: |M-S|/|M| = {N(lhs-S)} | last m={ms[-1]}: {N(T[ms[-1]])} | term m=p: {N(T[p])} | controls: no derivative terms {N(lhs-sum(T0.values()))}, only PM {N(lhs-T[0])}',flush=True)
if __name__=='__main__':
    with Pool(9) as pool:
        for L in (40,56):
            for n0 in (Fraction(2),Fraction(2,3)):
                n=mp.mpf(n0.numerator)/n0.denominator
                run(pool,n0,[mp.mpc('0.31','0.07')-j*n for j in range(2)]+[mp.mpc('-0.4','0')],7 if n0==2 else 5,L)
