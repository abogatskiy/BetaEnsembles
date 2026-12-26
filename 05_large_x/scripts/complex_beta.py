"""Complex beta and |s|>1 in large_x.tex. s=exp(-2 pi i b), kappa=4/beta, sigma=2 pi x.
Direct solution of the backward equation: u=sum_k q_k(sigma) nu_k^{-2} e^{i nu_k alpha}, nu_k=k-b, where
   sigma q_k' = i sigma nu_k q_k + kappa nu_k^2 ((q_{k+1}+q_{k-1})/2-q_k),   q_k(0) = -(1-s)^2/(4 pi^2 s).
1. The coefficients P_beta(X=j) of s^j at complex beta, from values on |s|=1: decay in j (Lemma 5(c)).
2. The entire function sum_j P_beta(X=j) s^j at |s|>1 against the direct solution with this s.
3. The direct solution against the expansion of Theorem 1.
Run time about 1 minute."""
import os
for v in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="1"
import numpy as np
from scipy.linalg import solve_banded
from scipy.special import loggamma

def direct(beta,b,xs,K=400,h=0.004,sig0=1e-9):
    """F_beta(x;s) at the points xs. Gauss-Legendre two-stage method, order 4, in tau=ln sigma, step min(h, h/sigma)."""
    kap=4/beta; nu=np.arange(-K,K+1)-b; s=np.exp(-2j*np.pi*b); D=kap*nu**2
    lo=np.append(D[1:]/2,0); up=np.insert(D[:-1]/2,0,0); d0=-D.astype(complex); d0[0]+=D[0]/2; d0[-1]+=D[-1]/2   # q_{K+1}=q_K
    q=np.full(2*K+1,-(1-s)**2/(4*np.pi**2*s),complex); sig=sig0; out=[]
    r=3+1j*np.sqrt(3)                                      # Pade(2,2): (1+z/2+z^2/12)/(1-z/2+z^2/12)=prod (r_i+z)/(r_i-z)
    for x in xs:
        T=2*np.pi*x
        while sig<T*(1-1e-13):
            dt=min(h,h*3/sig,np.log(T/sig)); m=sig*(np.expm1(dt)/dt)      # average of sigma over the step
            d=dt*(1j*m*nu+d0)
            for z in (r,r.conjugate()):
                y=(z+d)*q; y[:-1]+=dt*up[1:]*q[1:]; y[1:]+=dt*lo[:-1]*q[:-1]
                q=solve_banded((1,1),np.vstack((np.insert(-dt*up[1:],0,0),z-d,np.append(-dt*lo[:-1],0))),y,check_finite=False)
            sig*=np.exp(dt)
        out.append((q/nu**2).sum())
    return np.array(out)

def richardson(beta,b,xs,h=.016):
    """The step leaves an error of order h^2, the truncation errors of order 1/K, 1/K^2."""
    f=lambda h,K: direct(beta,b,xs,K=K,h=h)
    a=[f(h,K) for K in (50,100,200,400)]; dh=(f(h/2,100)-a[1])*4/3
    for m in (1,2,3): a=[(2**m*a[i+1]-a[i])/(2**m-1) for i in range(len(a)-1)]
    return a[0]+dh

def C(beta,b):
    a=[]; j=np.arange(6400)
    f=2*loggamma(1+beta*j/2+0j)-loggamma(1+beta*j/2+b+0j)-loggamma(1+beta*j/2-b+0j)
    a=[2*b*b/beta*np.log(N)+f[:N].sum() for N in (200,400,800,1600,3200,6400)]
    for m in range(1,6): a=[(2**m*a[i+1]-a[i])/(2**m-1) for i in range(len(a)-1)]
    return np.exp(a[0])

def c(kap,b,J):
    v={0:1.0}; out=[1.0]
    for i in range(J):
        g=lambda m:v.get(m,0); D=lambda m:-(m-b)**2; w={}
        for m in range(-i-1,i+2):
            if m: w[m]=(-(kap*b*b+i)*g(m)-kap*(D(m)*g(m)-(D(m-1)*g(m-1)+D(m+1)*g(m+1))/2))/(1j*m)
        w[0]=kap*(D(1)*w[1]+D(-1)*w[-1])/2/(i+1); v=w; out.append(sum(v.values()))
    return np.array(out)

def expansion(beta,b,xs,J,L=3):
    sg=2*np.pi*xs; tot=0
    for k in range(-L,L+1):
        a=b+k; tot=tot+np.exp(-1j*a*sg-4*a*a/beta*np.log(sg))*C(beta,a)**2*(c(4/beta,a,J)[:,None]*sg[None]**-np.arange(J+1.)[:,None]).sum(0)
    return tot

if __name__=="__main__":
    x0=np.array([1.0]); N=16
    for beta in (3.0,3+2j,1.5+1.5j):
        p=np.fft.fft([richardson(beta,-m/N,x0)[0] if m else 1 for m in range(N)])/N       # s=exp(2 pi i m/N)
        print("beta =",beta,"  |P(X=j)|, x=1:"," ".join("%.1e"%abs(t) for t in p[:8]))
        for s in (3.0,-2+1j):
            b=1j*np.log(s+0j)/(2*np.pi); d=richardson(beta,b,x0)[0]
            print("   s=%-7s sum_j P s^j - direct, relative: %.1e"%(s,abs((p[:9]*s**np.arange(9)).sum()/d-1)))
    xs=np.array([3.,6.,12.])
    print("relative error of the expansion with J corrections, x = 3, 6, 12")
    for beta in (3+2j,1.5+1.5j,2.0):
        for s in (3.0,-2+1j,.3+0j):
            b=1j*np.log(s+0j)/(2*np.pi); d=richardson(beta,b,xs)
            for J in (0,2,5): print("beta=%-10s s=%-8s J=%d "%(beta,s,J)," ".join("%.1e"%e for e in abs(expansion(beta,b,xs,J)/d-1)))
