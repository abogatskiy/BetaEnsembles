"""F_beta(x;s) = det(1+(s-1)B) on L^2(0,x), B(t,t') = 1 - p(t,t') 1_{t'<t}, for every beta>0.
p(t,t') = 2 pi w(2 pi t, 0), where w is the 2pi-periodic solution of
  d_sigma w = d_alpha w + 8/(beta sigma) d_alpha( sin^2(alpha/2) d_alpha w ),   w = delta(alpha) at sigma = 2 pi t'.
Fourier modes in alpha, their number proportional to 1/sigma; two-stage Radau in ln sigma; all columns t' marched at once.
Lengths below eps are cut off (error O(eps), removed by extrapolation). p is set to 0 for t-t' < gap*t, where it is negligible."""
import sys,numpy as np
from pathlib import Path
from scipy.linalg import solve_banded
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'06_exactness/scripts'))
def density(x,beta,n=40,eps=.02,C=400,rel=.006,gap=.05):
    r,w=np.polynomial.legendre.leggauss(n); r=(r+1)/2; w=w*r*(x-eps); t=eps+(x-eps)*r*r
    a=np.array([[5/12,-1/12],[3/4,1/4]]); c=np.array([1/3,1.]); stops=2*np.pi*np.append(t,x); m=np.zeros((n+1,n)); sg=stops[0]
    modes=lambda s:int(C/s)+60
    def delta(K): k=np.arange(-K,K+1); return np.exp(-36*(np.abs(k)/K)**4)/(2*np.pi)
    K=modes(sg); V=delta(K)[:,None].astype(complex)
    for i in range(1,n+1):
        K1=modes(sg); V=V[K-K1:K+K1+1]; K=K1; k=np.arange(-K,K+1); k2=k.astype(float)**2; L=2*K+1
        def app(V,g): Q=k[:,None]*V; R=-Q; R[1:]+=Q[:-1]/2; R[:-1]+=Q[1:]/2; return 1j*k[:,None]*V+g*k[:,None]*R
        N=int(np.ceil(np.log(stops[i]/sg)/rel)); grid=sg*(stops[i]/sg)**(np.arange(N+1)/N)
        for lo,hi in zip(grid,grid[1:]):
            h=hi-lo; g=4/beta/(lo+c*h); ab=np.zeros((7,2*L),complex); rhs=np.empty((2*L,i),complex)
            for p in (0,1):
                rhs[p::2]=app(V,g[p])
                for q in (0,1):
                    f=-h*a[p,q]; ab[3+p-q,q::2]=f*(1j*k-g[p]*k2)+(p==q)
                    ab[1+p-q,q::2][1:]+=f*g[p]*k[1:]*(k[1:]-1)/2; ab[5+p-q,q::2][:-1]+=f*g[p]*k[:-1]*(k[:-1]+1)/2
            z=solve_banded((3,3),ab,rhs,overwrite_ab=True,overwrite_b=True,check_finite=False); V=V+h*(a[1,0]*z[::2]+a[1,1]*z[1::2])
        sg=stops[i]; v=2*np.pi*V.sum(0).real; v[t[:i]>(1-gap)*sg/2/np.pi]=0; m[i,:i]=v
        if i<n: V=np.hstack([V,delta(K)[:,None]])
    return t,w,m
def operator(x,beta,**o):
    t,w,m=density(x,beta,**o); return t,w,(1-m[:-1])*w
if __name__=="__main__":
    import time
    from multiprocessing import Pool
    from backward import generating_function as F
    P=[(b,x) for b in (1.,2.,2.7,4.,6.) for x in (1.,1.7)]; S=(0.,-1.,-3.); E=(.02,.01)
    T=time.time()
    with Pool(10) as pool:
        R=[pool.apply_async(operator,(x,b),dict(eps=e)) for b,x in P for e in E]; Fs=pool.starmap(F,[(x,s,b,.04,.04) for b,x in P for s in S],chunksize=1); R=[r.get() for r in R]
    for i,(b,x) in enumerate(P):
        A=[r[2] for r in R[2*i:2*i+2]]; ex=lambda f:2*f(A[1])-f(A[0])
        print(f"beta={b} x={x} trace {ex(np.trace):.5f}  "+'  '.join(f"s={s}: {ex(lambda B:np.linalg.det(np.eye(len(B))+(s-1)*B)):.5f} | {Fs[3*i+j][0]:.5f}" for j,s in enumerate(S)))
        e=np.linalg.eigvals(A[1]); print("   eigenvalues",np.round(e[np.argsort(-abs(e))][:6],5))
    print(f"{time.time()-T:.0f}s")
