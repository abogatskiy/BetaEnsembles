"""beta=2 (n=1). (1) P(X=M;x)/(gamma_M x^{M^2}) -> exp(-lambda^2/16), lambda=pi x, as M->infinity at fixed x."""
import mpmath as mp, numpy as np, sys, time
mp.mp.dps=60
I=mp.mpc(0,1); pi=mp.pi
def lg(M): return (M*(M-1)+M)*mp.log(2*pi)-mp.loggamma(M+1)-M*mp.log(2*pi)+5*mp.log(mp.barnesg(1+M))+mp.log(mp.barnesg(2+M))-2*mp.log(mp.barnesg(1+2*M))
def gam(u): return (2*pi)**(u*u-u)/mp.gamma(u+1)*mp.barnesg(1+u)**5*mp.barnesg(2+u)/mp.barnesg(1+2*u)**2
def probs(x,K,m=40):
    """P(X=M), M<=K, from the eigenvalues of the sine kernel (Gauss-Legendre)"""
    X,W=np.polynomial.legendre.leggauss(m); X=[mp.mpf(float(t)) for t in X]
    for _ in range(4):                       # refine the nodes to full precision
        X=[t-mp.legendre(m,t)*(1-t*t)/(m*(mp.legendre(m-1,t)-t*mp.legendre(m,t))) for t in X]
    W=[2*(1-t*t)/(m*mp.legendre(m-1,t))**2 for t in X]
    A=mp.matrix(m,m)
    for i in range(m):
        for j in range(i+1): A[i,j]=A[j,i]=mp.sqrt(W[i]*W[j])*x/2*mp.sincpi((X[i]-X[j])*x/2)
    ev=mp.eigsy(A,eigvals_only=True); p=[mp.mpf(1)]
    for l in ev: p=[(p[i] if i<len(p) else 0)*(1-l)+(p[i-1]*l if i else 0) for i in range(min(len(p)+1,K+1))]
    return p
if __name__=="__main__":
    for x in (mp.mpf(1)/2,mp.mpf(1),mp.mpf(2)):
        P=probs(x,14); print("x=%s: P_M/(gamma_M x^{M^2})*exp(lambda^2/16)-1:"%mp.nstr(x,3),*(mp.nstr(P[M]/gam(M)/x**(M*M)*mp.exp((pi*x)**2/16)-1,3) for M in (1,2,3,5,8,12)),flush=True)
