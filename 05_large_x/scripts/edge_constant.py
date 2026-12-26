"""Soft edge conjecture of large_x.tex (Section 1.4). s=exp(-2 pi i b), X = number of points of Airy_beta in (t,oo):
   E[s^X] = s^{(2/3pi)(-t)^{3/2}+(2/beta-1)/4} (8(-t)^{3/2})^{-2b^2/beta} (C_beta(b)+o(1)),   t -> -oo.
1. The relations C_1(b)^2=C_2(2b)/cos(pi b), C_4(b)^2=2^{-b^2} C_2(b) cos(pi b/2), and the constants of
   Theorems 1.2, 1.3 of Bothner-Buckingham (arXiv:1702.04462) at beta=1,2,4 (their GSE variable is 2^{2/3}t).
2. Monte Carlo at beta=1,2,3,4: Sturm counts for the tridiagonal model of the Gaussian beta-ensemble of N=10^8
   points, of which only the first ~20 N^{1/3} rows matter. Compared with the leading term and with the sum of
   the same expression over b, b+1, b-1.
Run time about 2 minutes on 10 cores."""
import os
for v in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="1"
import numpy as np
from multiprocessing import Pool
from mpmath import mp, mpf, mpc, pi, log, exp, sqrt, cos, fsum, loggamma, barnesg, re, nstr
mp.dps=20

def C(beta,b):
    """C_beta(b), Richardson extrapolation of the defining product in 1/J."""
    f=lambda x: 2*loggamma(x)-loggamma(x+b)-loggamma(x-b)
    a=[]; S=mpc(0); j=0
    for k in range(6):
        J=200*2**k; S+=fsum(f(1+mpf(beta)*i/2) for i in range(j,J)); j=J
        a.append(2*b*b/beta*log(J)+S)
    for m in range(1,6): a=[(2**m*a[i+1]-a[i])/(2**m-1) for i in range(len(a)-1)]
    return exp(a[0])

def exact():
    G=lambda b: barnesg(1+b)*barnesg(1-b)
    print("largest relative error of the relations and of the constants at beta=1,2,4")
    for s in ('0.7','0.4','0.2','0.05'):
        v=-log(mpf(s)); b=-1j*v/(2*pi); r=sqrt(1-exp(-v)); c={n:C(n,b) for n in (1,2,4)}
        e1=max(abs(c[1]**2*cos(pi*b)/C(2,2*b)-1),abs(c[4]**2*2**(b*b)/(c[2]*cos(pi*b/2))-1))
        bb={1:sqrt(G(2*b))*sqrt(2/(1+exp(v))),2:G(b),
            4:sqrt(G(b))*2**(v*v/(8*pi**2))*(((1+r)/(1-r))**.25+((1-r)/(1+r))**.25)/2}
        e2=max(abs(c[n]*exp(-(mpf(2)/n-1)/4*v)/bb[n]-1) for n in bb)
        print(f"  s={s}: {nstr(e1,3)}  {nstr(e2,3)}")

N=10**8; T=np.array([-3.,-6.,-9.,-12.]); S=np.array([.7,.4,.2]); M=20000; BATCH=60
def run(a):
    beta,seed=a; g=np.random.Generator(np.random.SFC64(seed))
    mu=2*np.sqrt(N)+T[:,None]*N**(-1/6); X=np.zeros((len(T),M),np.int16); d=None
    for i in range(int(N**(1/3)*(8-T.min()))):
        x=g.standard_normal(M)*np.sqrt(2/beta)-mu
        if i:                                           # chi^2_k with k=beta(N-i) is Gaussian to this accuracy
            x-=(1+g.standard_normal(M)*np.sqrt(2/(beta*(N-i))))*(N-i)/d
        d=x; X+=d>0
    return np.array([[np.mean(s**X[j].astype(float)) for s in S] for j in range(len(T))])

if __name__=="__main__":
    exact()
    ph=2/(3*np.pi)*(-T)**1.5; L=8*(-T)**1.5
    print("simulation / formula at t =",T)
    with Pool(os.cpu_count()) as p:
        for beta in (1,2,3,4):
            E=np.array(p.map(run,[(beta,7000*beta+k) for k in range(BATCH)])); m=E.mean(0); e=E.std(0)/BATCH**.5
            for l,s in enumerate(S):
                P=[np.exp(-2j*np.pi*b*(ph+(2/beta-1)/4))*L**(-2*b*b/beta)*complex(C(beta,b)) for b in (1j*np.log(s)/(2*np.pi)+k for k in (0,1,-1))]
                print(f"  beta={beta} s={s}: leading term",np.round(m[:,l]/P[0].real,4)," three branches",np.round(m[:,l]/sum(P).real,4)," +-",np.round(e[:,l]/P[0].real,4),flush=True)
