"""M/(g G J) at Im c=y of either sign and at rational beta.
beta=2: M from the Borel sum (beta2_borel), J by quadrature; G=Phi_1^{-2} by the integral (1.4) of 08_stokes."""
import mpmath as mp
from beta2 import gam
mp.mp.dps=30
pi=mp.pi; I=mp.mpc(0,1)
def lnPhi(y,b):                      # |Im y|<(b+1/b)/2
    f=lambda t:mp.exp(-2j*y*t)/(4*mp.sinh(b*t)*mp.sinh(t/b)*t); a=mp.mpc(0,'.5')
    return mp.quad(lambda r:f(r+a),mp.linspace(-24,24,49))
def G(c,n):
    b=mp.sqrt(n); s=mp.mpc(0); f=mp.mpf(1)   # G(c+n)=(1-e^{2 pi i(c+n)})^2 G(c)
    while mp.re(c)-(1-n)/2>n/2: f*=(1-mp.expjpi(2*c))**2; c=c-n
    return f*mp.exp(-2*lnPhi(I/b*(c-(1-n)/2),b))
def coeffs(c,kap,N):
    v={0:mp.mpc(1)}; out=[mp.mpc(1)]
    for i in range(N):
        L=i+1; g=lambda m:v.get(m,0); d=lambda m:-(m-c)**2; nv={}
        for m in range(-L,L+1):
            if m: nv[m]=(-(kap*c*c+i)*g(m)-kap*(d(m)*g(m)-(d(m-1)*g(m-1)+d(m+1)*g(m+1))/2))/(I*m)
        nv[0]=kap*(d(1)*nv[1]+d(-1)*nv[-1])/2/(i+1); v=nv; out.append(mp.fsum(v.values()))
    return out
def M2(c,x,N=70):                    # beta=2, optimal truncation is enough at large x; Borel-Pade
    sig=2*pi*x; a=coeffs(c,mp.mpf(2),N); V=[a[i]/mp.factorial(i-1) for i in range(1,N+1)]
    old=mp.mp.dps; mp.mp.dps=60; p,q=mp.pade(V,N//2-1,N//2-1); mp.mp.dps=old
    val=1+mp.quad(lambda t:mp.exp(-sig*t)*mp.polyval(p[::-1],t)/mp.polyval(q[::-1],t),[0,.5,1,2,4,8,16])
    C=mp.barnesg(1+c)*mp.barnesg(1-c); return C*C*mp.exp(-I*c*sig)*sig**(-2*c*c)*val
def J2(c,x,h=None,st=mp.mpf(1)/16):   # trapezoid rule on Im u=-h: exponentially accurate, relative to the integrand
    old=mp.mp.dps; mp.mp.dps=60; h=h or mp.re(c); s=mp.mpc(0)
    for i in range(int(-10/st),int(18/st)+1):
        u=mp.mpc(i*st,-h); s+=gam(u)*mp.exp(u*u*mp.log(x)-2j*mp.pi*c*u)
    mp.mp.dps=old; return s*st
if __name__=="__main__":
    b=mp.sqrt(mp.sqrt(3)); n=b*b; c=mp.mpc('.7','.6'); q,q1=mp.expjpi(2*n),mp.expjpi(2/n); t,t1=mp.expjpi(2*c),mp.expjpi(2*c/n)
    print("G by integral / by series -1 (n=sqrt3):",mp.nstr(G(c,n)/mp.exp(mp.fsum(2*(t*q)**m/(m*(1-q**m))+2*t1**m/(m*(1-q1**m)) for m in range(1,60)))-1,3))
    for x in (mp.mpf(1),mp.mpf(2)):
        for c in (mp.mpc(1.4,.5),mp.mpc(2.4,.5),mp.mpc(3.4,.5),mp.mpc(1.4,0),mp.mpc(2.4,0),mp.mpc(3.4,0),mp.mpc(1.4,-.5),mp.mpc(2.4,-.5),mp.mpc(3.4,-.5)):
            r=M2(c,x)/(G(c,mp.mpf(1))*J2(c,x)*mp.exp(-(pi*x)**2/16)); r0=M2(c,x,60)/M2(c,x)-1
            print("beta=2 x=%s c=%s  M/(gGJ)=%s   (errors of M, J %s %s)"%(mp.nstr(x,2),mp.nstr(c,3),mp.nstr(r,6),mp.nstr(abs(r0),1),mp.nstr(abs(J2(c,x,mp.re(c)+.7)/J2(c,x)-1),1)),flush=True)
