"""Sites in the plane (Theorem 1): minimum of the normalized (d_iP d_jP - P d_i d_jP) for P_N with sites in the plane,
local minimization over sites and real variables from random starts. Negative values below beta=2 are recomputed with 50 digits."""
import numpy as np, mpmath as mp
from itertools import combinations as comb
from scipy.optimize import minimize
from multiprocessing import Pool
mp.mp.dps=50
def ray(v,b,N,m,plane=True):
    x=v[:m]+1j*(v[m:2*m] if plane else 0); f=v[2*m:]
    D=np.abs(x[:,None]-x[None])+1e-300; K=D**b; o=range(2,m)       # i,j = 0,1
    def E(n,g):                                                      # P_n on sites 2..m-1 with weights g, and sum of absolute values
        t=q=0.
        for A in comb(o,n):
            w=1.
            for i in A: w*=g[i]
            for i,j in comb(A,2): w*=K[i,j]
            t+=w; q+=abs(w)
        return t,q
    a,A=E(N,f); b0,B0=E(N-1,f*K[0]); b1,B1=E(N-1,f*K[1]); c,C=E(N-2,f*K[0]*K[1]); c*=K[0,1]; C*=K[0,1]
    return (b0*b1-a*c)/(B0*B1+A*C)
def exact(v,b,N,m):
    x=[mp.mpc(p,q) for p,q in zip(v[:m],v[m:2*m])]; f=[mp.mpf(t) for t in v[2*m:]]; K=lambda i,j:abs(x[i]-x[j])**mp.mpf(b)
    def E(n,g): return mp.fsum(mp.fprod(g[i] for i in A)*mp.fprod(K(i,j) for i,j in comb(A,2)) for A in comb(range(2,m),n))
    g0=[f[i]*K(0,i) if i>1 else 0 for i in range(m)]; g1=[f[i]*K(1,i) if i>1 else 0 for i in range(m)]; g2=[f[i]*K(0,i)*K(1,i) if i>1 else 0 for i in range(m)]
    return E(N-1,g0)*E(N-1,g1)-E(N,f)*K(0,1)*E(N-2,g2)
def job(a):
    b,N,m,seed=a; r=np.random.default_rng(seed); v=r.normal(size=3*m); v[2*m:]*=np.exp(r.normal(size=m))
    s=minimize(ray,v,args=(b,N,m),method='BFGS',options=dict(maxiter=300)); val=s.fun
    if val<0 and b<=2 and exact(s.x,b,N,m)>=0: val=0.
    return val
if __name__=='__main__':
    with Pool() as p:
        for N,m in ((3,7),(4,8)):
            for b in (.5,1.,1.5,1.9,2.,2.1,2.5):
                w=p.map(job,[(b,N,m,s) for s in range(300 if N==3 else 150)],chunksize=5); print(N,m,b,f'min {min(w):.2e}, negative: {sum(t<-1e-12 for t in w)} of {len(w)}',flush=True)
