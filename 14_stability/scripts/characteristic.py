"""Average characteristic polynomials p_N(t)=E prod(t-x_i) for random discrete weights on the line (Section 1.3).
Counts of weights for which p_N has nonreal zeros, or p_N and p_{N-1} do not interlace. N=2,3,4, 7 sites."""
import numpy as np
from itertools import combinations as C
R=np.random.default_rng(1); m=7
S={N:np.array(list(C(range(m),N))) for N in (1,2,3,4)}
def zeros(x,w,N,b):
    A=S[N]; X=x[A]; k=np.prod(w[A],axis=1)
    for i,j in C(range(N),2): k=k*abs(X[:,i]-X[:,j])**b
    p=np.zeros((len(A),N+1)); p[:,0]=1
    for i in range(N): p[:,1:]-=X[:,i:i+1]*p[:,:-1].copy()
    return np.roots(k@p/k.sum())
if __name__=='__main__':
    for b in (.3,1.,1.7,2.,3.,4.,8.,20.):
        bad=np.zeros(2,int); n=0
        for _ in range(4000):
            x=np.sort(R.normal(size=m)*np.exp(R.normal(size=m))); x/=abs(x).max(); w=np.exp(3*R.normal(size=m))
            for N in (2,3,4):
                r,q=zeros(x,w,N,b),zeros(x,w,N-1,b); n+=1
                if abs(r.imag).max()>1e-6: bad[0]+=1; continue
                r,q=np.sort(r.real),np.sort(q.real); bad[1]+=not (np.all(r[:-1]<=q+1e-7) and np.all(q<=r[1:]+1e-7))
        print(f'beta={b}: nonreal {bad[0]}, not interlacing {bad[1]}, of {n}',flush=True)
