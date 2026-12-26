"""beta=4 (n=2), c=1,-1, where m_c=0. mt_c=m_c sin^2(pi c/n)/sin^2(pi c) is regular there, and by the paper
mt_c-mt_c^up = -4R_c,  mt_c-mt_c^dn = -4R_{c-2},  R_{-1}=const*exp(lambda z),  mt_c=0 for other odd c.
So mt_{-1}=K_- + a f_+ and mt_1=K_+ + b f_-, f_pm(z)=int_{-inf}^0 exp(lambda(t+-i))/(t+-i-z)dt, with b=-a (R_{-1} in both).
Prints the fitted a, b, the residual of the fit, and the size of mt_c for c=3,-3, relative to c=1."""
import numpy as np
from generators import modes, al
n=2; sig=40.; lam=n*sig/2; h=1e-4
def mt(c):
    c=np.asarray(c,float); s=0
    for d in (h,-h): x=c+d; s=s+.5*(modes(x,n,sig)[0])*((np.sin(np.pi*x/n)/np.sin(np.pi*x))**2)[:,None]
    return s
z=1/np.tan(al[1:]/2); x,w=np.polynomial.laguerre.laggauss(60)
f=lambda e:np.exp(1j*e*lam)/lam*(w/(-x/lam+1j*e-z[:,None])).sum(1)
A=np.stack([np.ones_like(z),f(1),f(-1)],1)
def fit(V,A): X=np.linalg.lstsq(A,V.T,rcond=None)[0]; return X,np.linalg.norm(A@X-V.T,axis=0)/np.linalg.norm(V,axis=1)
for c in (-1,1):
    X,r=fit(mt([c])[:,1:],A); print(f"c={c}: residual {r[0]:.0e}, a={X[1,0]:.6f}, b={X[2,0]:.6f}")
V=np.abs(mt([1,3,-3])).max(1); print("|mt_3|/|mt_1| = %.0e, |mt_-3|/|mt_1| = %.0e"%tuple(V[1:]/V[0]))
