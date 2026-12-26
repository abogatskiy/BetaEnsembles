"""beta=4 (n=2): P(X=M;x)/(gamma_M x^{2M^2-M}) -> exp(-pi^2 x^2/8) as M->infinity at fixed x.
P is the mean of the count laws of the even and of the odd eigenvalues of the sine kernel on length 2x (Mehta).
gamma_1=1, and gamma_M/gamma_{M-1} is the product of Gamma functions used in the lemma on gamma_u."""
import mpmath as mp, numpy as np
mp.mp.dps=100; pi=mp.pi; n=mp.mpf(2)
def step(M):
    v=n*(M-1); G=mp.gamma
    return (pi*n)**(2*v+1)*G(v+n)*G(v+2-n)*G(v+1)**2/(G(2*v+n+1)*G(2*v+2-n)*(2*v+1)*4**v*G(v+mp.mpf(1)/2)**2)
def probs(x,K,m=28):
    X=[mp.mpf(float(t)) for t in np.polynomial.legendre.leggauss(m)[0]]
    for _ in range(5): X=[t-mp.legendre(m,t)*(1-t*t)/(m*(mp.legendre(m-1,t)-t*mp.legendre(m,t))) for t in X]
    r=[mp.sqrt(x*(1-t*t))/(m*mp.legendre(m-1,t)) for t in X]; X=[(t+1)*x/2 for t in X]; out=[]     # nodes on (0,x)
    for s in (1,-1):
        A=mp.matrix(m,m)
        for i in range(m):
            for j in range(i+1): A[i,j]=A[j,i]=r[i]*r[j]*(mp.sincpi(X[i]-X[j])+s*mp.sincpi(X[i]+X[j]))
        p=[mp.mpf(1)]
        for l in mp.eigsy(A,eigvals_only=True): p=[(p[i]*(1-l) if i<len(p) else 0)+(p[i-1]*l if i else 0) for i in range(min(len(p)+1,K+1))]
        out.append(p)
    return [(a+b)/2 for a,b in zip(*out)]
if __name__=="__main__":
    g={1:mp.mpf(1)}
    for M in range(2,11): g[M]=g[M-1]*step(M)
    for x in (mp.mpf(1)/2,mp.mpf(1),mp.mpf(2)):
        P=probs(x,13); print("x=%s: mean %s; P_M/(gamma_M x^{2M^2-M})*exp(pi^2x^2/8)-1:"%(mp.nstr(x,3),mp.nstr(sum(M*p for M,p in enumerate(P)),12)),*("M=%d %s"%(M,mp.nstr(P[M]/g[M]/x**(2*M*M-M)*mp.exp((pi*x)**2/8)-1,3)) for M in (1,3,6,10)),flush=True)
