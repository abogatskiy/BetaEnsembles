"""Contour kernel k(mu) of 1/Phi(c), Phi(c)=Phi_b((i/b)(c-(1-n)/2)), b^2=n:
1/Phi(c) = 1 + int_{Gamma_h} k(mu) e^{2 pi i c mu} dmu for Im c>Y, also at rational n.  Double precision, all integrals vectorized:
trapezoid rule for ln Phi_b on R+ia, a below the first pole (so 1/Phi-1 keeps its relative accuracy as Im c grows), Gauss-Legendre on unit segments elsewhere."""
import numpy as np
pi=np.pi; X,W=np.polynomial.legendre.leggauss(24)
XS,WS=np.polynomial.legendre.leggauss(120)      # the short side passes between the poles at 0 and min(1,1/n)
def seg(a,b):                                   # nodes, weights on [a,b], unit segments
    e=np.arange(a,b); return (e[:,None]+(X+1)/2).ravel(),np.tile(W/2,len(e))
def ln(c,n):                                    # -ln Phi(c)
    b=np.sqrt(n); T=np.arange(-60,60,.04)+.75j*pi*min(b,1/b)
    return -.04*(np.exp(-2j*np.outer(1j/b*(c-(1-n)/2),T))@(1/(4*np.sinh(b*T)*np.sinh(T/b)*T)))
def F(c,n):                                     # 1/Phi(c), using 1/Phi(c+n)=(1-e^{2 pi i(c+n)})/Phi(c)
    d=(1-n)/2; m=np.rint((c.real-d)/n).astype(int); c0=c-m*n
    f=np.exp(ln(c0,n))
    for j in range(1,abs(m).max()+1):
        f=np.where(m>=j,f*(1-np.exp(2j*pi*(c0+j*n))),f); f=np.where(m<=-j,f/(1-np.exp(2j*pi*(c0-(j-1)*n))),f)
    return f
def test(n,Y=.45,h=.6,L=10,R=12):
    E=lambda mu,c:np.exp(-2j*pi*np.outer(mu,c)); m0=min(1,1/n)/2; tv,wv=seg(0,40)
    t,w=seg(0,L); p=t+1j*Y; q=-t+1j*Y; v=1j*(Y+tv); fp,fq,fv=F(p,n)*w,F(q,n)*w,np.expm1(ln(v,n))*wv*1j
    kp=lambda mu:E(mu,p)@fp; km=lambda mu:-E(mu,q)@fq; kv=lambda mu:E(mu,v)@fv+np.exp(2*pi*Y*mu)/(2j*pi*mu)
    lo=np.array([m0-1j*h]); up=lo.conj()
    a,wa=seg(0,R); lower=m0+a-1j*h; side=m0+1j*h*XS
    mu=np.concatenate([lower,lower.conj(),side]); K=np.concatenate([wa*kp(lower),-wa*km(lower.conj()),-1j*h*WS*kv(side)])
    c=np.array([.2+1.2j,-.3+1.5j,3.1+1.1j]); f=F(c,n); I=1+np.exp(2j*pi*np.outer(c,mu))@K
    print("n=%.5f  corners: %.1e %.1e  (1/Phi-1) relative error:"%(n,abs(kp(lo)/kv(lo)-1)[0],abs(km(up)/kv(up)-1)[0]),*("%.1e"%e for e in abs(I-f)/abs(f-1)))
if __name__=="__main__":
    c=np.array([.7+.6j]); n=3**.5; g=np.exp(sum((np.exp(2j*pi*(c+n))**m/(m*(1-np.exp(2j*pi*n*m)))+np.exp(2j*pi*c/n)**m/(m*(1-np.exp(2j*pi*m/n)))) for m in range(1,60)))
    print("1/Phi against the series (irrational n): %.1e"%abs(F(c,n)/g-1)[0])
    for n in (1.,2/3,1.5,3.,2**-.5,3**.5): test(n)
