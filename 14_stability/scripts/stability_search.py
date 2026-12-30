"""Theorem 1: minimum over sites x and real f of the Rayleigh difference
   Delta = (d_i P_N d_j P_N - P_N d_i d_j P_N) / (the same with |f|, first product),   sites i,j = 0,1, N+3 sites on the circle.
Real stability for all sites is equivalent to Delta >= 0 (Branden).  BFGS from random starts; the infimum is 0, so rounding errors of about 1e-9 remain."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import numpy as np, itertools, sys
from scipy.optimize import minimize
from multiprocessing import Pool
IDX={}
def tables(N,L):                                   # subsets of the sites 2..L-1 of size N-2, N-1, N
    if (N,L) not in IDX: IDX[N,L]=[(np.array(c:=list(itertools.combinations(range(2,L),k)),int).reshape(len(c),k),list(itertools.combinations(range(k),2))) for k in (N-2,N-1,N)]
    return IDX[N,L]
def parts(K,f,N,L):                                # P_N = A + B f_0 + C f_1 + D f_0 f_1;  Delta = BC - AD
    out=[]
    for S,pairs in tables(N,L):
        w=np.ones(len(S))
        for a,b in pairs: w=w*K[S[:,a],S[:,b]]
        out.append((S,w))
    e=lambda n,g: (out[n][1]*g[out[n][0]].prod(1)).sum()
    return e(2,f),e(1,f*K[0]),e(1,f*K[1]),K[0,1]*e(0,f*K[0]*K[1])
def F(v,b,N,L):
    x=v[:L]; f=np.r_[0,0,v[L:]]; K=abs(2*np.sin((x[:,None]-x)/2))**b
    A,B,C,D=parts(K,f,N,L); a=parts(K,abs(f),N,L); return (B*C-A*D)/(a[1]*a[2]+a[0]*a[3]+1e-300)
def job(a):
    N,b,s=a; r=np.random.default_rng(s); L=N+3
    return minimize(F,np.r_[r.uniform(0,2*np.pi,L),r.normal(size=L-2)],args=(b,N,L),method='BFGS',options=dict(maxiter=200)).fun
if __name__=='__main__':
    with Pool() as p:
        for N in (2,3,4,5):
            for b in (.3,.7,1.,1.3,1.6,1.9,2.,2.1,2.5):
                print(f'N={N} beta={b}: min {min(p.imap_unordered(job,[(N,b,s) for s in range(80)])):+.1e}',flush=True)
