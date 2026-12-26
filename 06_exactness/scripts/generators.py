"""Lower and upper bound of  psi -> G_k(c)=sum_l m_{c+l}(z) psi(c+l+kn)  on L^2(R+iy), for n=p/q near an irrational number.
For n=p/q the map splits into matrices with p columns v_j=p^{-1/2} sum_m e^{2 pi i m(eta+l/p)} m_{b-jn+m}, j mod q, l=0..p-1 (Theorem 2);
the bounds are the extreme singular values over (b,eta). The modes are taken from their large-sigma expansion (large_x).
Only the first component is used here, not R. Prediction: lower bound>0, stable along p/q -> irrational; it vanishes for n=3, y=0, b=1 (mod 3), where all C_beta(b-3k)=0."""
import numpy as np
from scipy.special import loggamma
Na=48; al=2*np.pi*np.arange(Na)/Na; M=16; mm=np.arange(-M,M+1)
def modes(c,n,sig):
    """m_c(sigma,alpha) e^{-sigma Im c}, array c x alpha; v'_{i+1}=-(kc^2+i)v_i-k(1-cos)(d-ic)^2 v_i, coefficients in e^{i m alpha}"""
    k=2/n; c=np.asarray(c,complex).ravel(); v=np.zeros((len(c),2*M+1),complex); v[:,M]=1; tot=v.copy(); last=np.full(len(c),np.inf); on=np.ones(len(c),bool); d2=-(mm[None]-c[:,None])**2
    for i in range(M-1):
        w=d2*v; r=-(k*c*c+i)[:,None]*v-k*(w-.5*np.roll(w,1,1)-.5*np.roll(w,-1,1))
        nv=np.zeros_like(v); nz=mm!=0; nv[:,nz]=r[:,nz]/(1j*mm[nz])
        # mean from solvability of the next equation: mean of [-(k c^2+i+1)v -k(1-cos)(d-ic)^2 v]=0
        w=d2*nv; a=lambda w:w[:,M]-.5*(w[:,M-1]+w[:,M+1]); nv[:,M]=-(k*a(w))/(k*c*c+(i+1)+k*(-(c*c)))
        size=np.abs(nv).sum(1)*sig**-(i+1.); on&=size<last; last=np.where(on,size,last); tot+=np.where(on[:,None],nv*sig**-(i+1.),0); v=nv
    N=4000; j=np.arange(N); lnC=(2*c*c/n)/2*np.log(N)+np.array([(2*loggamma(1+n*j)-loggamma(1+n*j+x)-loggamma(1+n*j-x)).sum() for x in c])
    # u=e^{-ic(alpha+sigma)} sigma^{-kc^2} sum_i v_i(alpha) sigma^{-i}, without the factor e^{sigma Im c}
    return np.exp(2*lnC-k*c*c*np.log(sig))[:,None]*np.exp(-1j*c.real[:,None]*sig-1j*c[:,None]*al)*(tot@np.exp(1j*np.outer(mm,al))), last
def bounds(p,q,y,sig,nb=12,ne=6,bs=None):
    n=p/q; L=7; l=np.arange(-L,L+1); lo,hi,err=np.inf,0,0
    bs=(np.arange(nb)+.5)/nb/q if bs is None else bs
    for b in bs:
        c=b-np.arange(q)*n; c=c-np.round(c); sh=np.round(b-np.arange(q)*n-c).astype(int)      # m counts from b-jn
        V,e=modes(c[:,None]+l+1j*y,n,sig); V=V.reshape(q,2*L+1,Na); big=np.abs(V).max(2); err=max(err,(big.ravel()*e).max()/big.max())
        for eta in (np.arange(ne)+.5)/ne/p:
            ph=np.exp(2j*np.pi*(l[None,:]-sh[:,None])[...,None]*(eta+np.arange(p)/p))
            G=np.einsum('jma,jml->jal',V,ph).reshape(-1,p)/np.sqrt(p*Na); s=np.linalg.svd(G,compute_uv=False); lo=min(lo,s[p-1]); hi=max(hi,s[0])
    return lo,hi,err
if __name__=="__main__":
    sig=40.
    for name,seq in (("golden ratio, beta=3.236",((3,2),(5,3),(8,5),(13,8),(21,13))),("1/sqrt 2, beta=1.414",((2,3),(5,7),(12,17),(17,24)))):
        for y in (.3,0.): print(name,f"y={y}:",*(f"{p}/{q}: {a:.4f},{b:.3f} (err {e:.0e})" for p,q in seq for a,b,e in [bounds(p,q,y,sig)]),sep="\n   ")
    for y in (.3,.1,.03,0.): print(f"n=3, b=0 (mod 1), y={y}: lower, upper",*(f"{v:.2e}" for v in bounds(3,1,y,sig,bs=[1e-9])[:2]))
