"""Theorem (sine process) at beta=1, q=-1, where F_1 is entire in x. Exact Fredholm determinants:
F_1(x;s)=(D_+(xi)+s D_-(xi))/(1+s), xi=1-s^2.  P_m(x) = coefficient of s^m by a Cauchy integral on |s|=1.
Test: F_1(-x;s) = sum_m P_m(x) W_m(s), with W_{m+1}(s) = (W_m(s) - (1-s)^2 W_m(qs))/s.  Controls use a wrong q or recursion."""
import numpy as np
G,WG=np.polynomial.legendre.leggauss(60)
def D(x,xi):
    h=x/2; y=h*(G+1)/2; W=h*WG/2
    a=np.sinc(y[:,None]-y); b=np.sinc(y[:,None]+y); I=np.eye(len(G))
    return [np.linalg.det(I-xi*(a+e*b)*W) for e in (1,-1)]   # valid for x of either sign (kernel is even in x up to scaling)
def F1(x,s):
    xi=1-s*s; p,m=D(x,xi); return (p+s*m)/(1+s)
def Pk(x,K=40,M=128):
    th=2*np.pi*(np.arange(M)+.5)/M; ss=np.exp(1j*th); vals=np.array([F1(x,s) for s in ss])
    return np.array([ (vals*ss**(-k)).mean() for k in range(K)])
def Wpolys(om,K,mode='U'):
    # coefficient arrays of phi^k 1 ; phi p = (p(s) - (1-s)^2 p(om s))/s
    P=[np.array([1.0+0j])]
    for k in range(K-1):
        p=P[-1]; q=p*om**np.arange(len(p))
        if mode=='noT': q=p
        num=np.polysub(p[::-1],np.polymul([1,-2,1],q[::-1]))[::-1]   # ascending
        num=np.array(num); assert abs(num[0])<1e-9*max(1,abs(num).max()), num[0]
        P.append(num[1:])
    return P
def evalpoly(c,s): return sum(ci*s**i for i,ci in enumerate(c))
if __name__=="__main__":
    s0=np.array([0.4,0.9,-0.6+0.3j,1.3,0.2+0.8j])
    for x in (0.3,0.8,1.5,2.5):
        p=Pk(x,40); K=int(np.argmax(np.abs(p)<1e-15*(1+np.arange(40)*0)) if (np.abs(p)<1e-15).any() else 40); p=p[:K]  # truncate where P_k reaches the quadrature noise
        # check: Cauchy reproduces F
        print('x=%.1f  K=%d max|P_k imag|=%.1e  sum P_k=%.12f'%(x,K,abs(p.imag).max(),p.real.sum()))
        for name,om,mode in (('q=-1',-1,'U'),('control q=+1',1,'U'),('control no shift',-1,'noT'),('control q=+i',1j,'U')):
            Wp=Wpolys(om,K,mode)
            err=max(abs(F1(-x,s)-sum(p[k]*evalpoly(Wp[k],s) for k in range(K))) for s in s0)
            print('    %-18s max over s of |F(-x;s) - (U F)(s)| = %.2e'%(name,err))
