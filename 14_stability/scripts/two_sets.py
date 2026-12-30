"""Section 1.3: the form E[s_0^X_0 s_1^X_1 s_2^X_2] for 8 sites on the circle, divided at random into three sets, N=4 particles, random weights,
is hyperbolic: number of cases with non-real zeros on random lines in the direction (1,1,1), for beta<=2 and for beta>2 as a control.
Cases which are not clear in double precision are repeated with 60 digits (multiple zeros occur if a set contains more than 4 sites)."""
import numpy as np, mpmath as mp
from itertools import combinations as comb
from multiprocessing import Pool
mp.mp.dps=60
def poly(x,w,g,u,b,N,num,sin):                    # coefficients in t of the form at (u_0+t,u_1+t,u_2+t)
    p=[num(0)]*(N+1); x,w,u=[[num(float(v)) for v in a] for a in (x,w,u)]; K={(i,j):abs(2*sin((x[i]-x[j])/2))**num(b) for i,j in comb(range(len(x)),2)}
    for A in comb(range(len(x)),N):
        q=[num(1)]
        for i in A: q=[(q[t] if t<len(q) else 0)+(q[t-1]*u[g[i]] if t else 0) for t in range(len(q)+1)]
        v=num(1)
        for i in A: v*=w[i]
        for e in comb(A,2): v*=K[e]
        p=[a+v*c for a,c in zip(p,q)]
    return p
def job(a):
    b,seed=a; r=np.random.default_rng(seed); m,N=8,4; d=(np.sort(r.uniform(0,2*np.pi,m)),np.exp(2*r.normal(size=m)),r.integers(0,3,m),r.normal(size=3),b,N)
    if abs(np.roots(poly(*d,float,np.sin)).imag).max()<1e-6: return False
    return max(abs(mp.im(z)) for z in mp.polyroots(poly(*d,mp.mpf,mp.sin),maxsteps=2000,extraprec=800))>1e-12
if __name__=='__main__':
    with Pool() as p:
        for b in (.5,1.,1.5,1.9,2.,3.,6.): print(f'beta={b}: non-real zeros in',sum(p.imap_unordered(job,[(b,s) for s in range(3000)],chunksize=50)),'of 3000')
