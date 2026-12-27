"""s=e^{-kappa lam}, c=-i kappa lam/(2 pi).  Outer model on the elliptic curve; m from kappa=E-(1-m)K, a^2=1-m, r=sqrt((z^2+a^2)/(z^2+1)),
  u(z)=K-int_z^inf dz/((z^2+1) r), z=a sn/cn(u);  ln v_c=lam^2 G/n+lam(A1+h)+A2+Phi1+Phi2/lam+..., A1=(1-1/n)kappa/2, h_z=(1-r)/2,
  G'=-(E'-mK')/pi, Phi1=ln Psi(u)-ln Psi(K), Psi=theta4(pi(u-K)/2K,p^2)^{2-n} theta4(pi u/K,p^2)^{-1/2}, p=exp(-pi K'/K).
Checks: (1) h_kappa=(u-K)/2K at fixed z; (2) transport equation for Phi1; (3) shift relation v_{c-n}(u+4iK')=v_c(u) at order lam,
(4) at order 1; (5) A2' from the real period of Phi2 [backward equation], (6) from the shift relation at order 1/lam, against
the closed form A2=chi ln m-ln(K)/2-(n+1/n)/24 ln(1-m), chi=(n+1/n-3)/3."""
import mpmath as mp
mp.mp.dps=40; pi=mp.pi; e=mp.mpf(10)**-9
def gl(f,a,b,N,cache={}):                         # Gauss-Legendre
    if N not in cache: cache[N]=mp.calculus.quadrature.GaussLegendre(mp.mp).calc_nodes(N,mp.mp.prec)
    return (b-a)/2*sum(w*f((a+b)/2+(b-a)/2*x) for x,w in cache[N])
class P:
    def __init__(s,kappa,m0): s.k=kappa; s.m=mp.findroot(lambda m:mp.ellipe(m)-(1-m)*mp.ellipk(m)-kappa,m0); s.K=mp.ellipk(s.m); s.K1=mp.ellipk(1-s.m); s.th=mp.ellipe(1-s.m)-s.m*s.K1; s.q=mp.exp(-2*pi*s.K1/s.K)
    def z(s,u): return mp.sqrt(1-s.m)*mp.ellipfun('sn',u,m=s.m)/mp.ellipfun('cn',u,m=s.m)
    def zu(s,u): return mp.sqrt(1-s.m)*mp.ellipfun('dn',u,m=s.m)/mp.ellipfun('cn',u,m=s.m)**2
    def L(s,x,k=1): return mp.jtheta(4,x,s.q,1)/mp.jtheta(4,x,s.q)
    def D(s,u,n): return (2-n)*pi/(2*s.K)*s.L(pi*(u-s.K)/(2*s.K))-pi/(2*s.K)*s.L(pi*u/s.K)      # Phi1_u
def lnratio(x0,x1,q,N=200):
    t=mp.mpc(0); old=mp.jtheta(4,x0,q)
    for j in range(1,N+1): new=mp.jtheta(4,x0+(x1-x0)*j/N,q); t+=mp.log(new/old); old=new
    return t
if __name__=="__main__":
  for kap in (mp.mpf('.2'),mp.mpf('.45'),mp.mpf('.8')):
    o=P(kap,min(mp.mpf('.95'),4*kap/pi)); a,b=P(kap-e,o.m),P(kap+e,o.m); dk=lambda f:(f(b)-f(a))/(2*e)
    m,K,K1=o.m,o.K,o.K1; uk=lambda u:-dk(lambda q:q.z(u))/o.zu(u)                    # du/dkappa at fixed z
    u0=K*mp.mpf('.45'); u1=u0+4j*K1; z0=o.z(u0); r=lambda u:o.zu(u)/(1+o.z(u)**2)
    H=lambda q:-mp.quad(lambda t:q.m/(t*t+1)/(2*(1+mp.sqrt((t*t+1-q.m)/(t*t+1)))),[z0,z0+1,z0+10,mp.inf])
    hK=lambda u:dk(lambda q:(u-q.K)/(2*q.K))+uk(u)/(2*K)                              # h_kappakappa at fixed z
    per=gl(lambda u:(1-r(u))/2*o.zu(u),u0,u1,6)
    print("kappa=%s m=%s  (1) %s  (3) h period+2i theta %s; G''' check of G'=-theta/pi: %s"%(mp.nstr(kap,3),mp.nstr(m,8),mp.nstr(abs(dk(H)-(u0-K)/(2*K)),2),mp.nstr(abs(per+2j*o.th),2),mp.nstr(abs(-dk(lambda q:q.th)/pi-K1/(pi*K)),2)))
    for n in (mp.mpf(1)/2,mp.sqrt(2),mp.mpf(3)):
        D=lambda u:o.D(u,n); chi=(n+1/n-3)/3; hk=lambda u:(u-K)/(2*K)
        h0=H(o); w=1+z0**2
        tr=n*(h0-kap*hk(u0))-mp.diff(lambda t:(1+t*t)*(1-mp.sqrt((t*t+1-m)/(1+t*t)))/2,z0)+D(u0)
        j1=(2-n)*lnratio(pi*(u0-K)/(2*K),pi*(u1-K)/(2*K),o.q)-lnratio(pi*u0/K,pi*u1/K,o.q)/2
        sh=-2*pi*n*K1/K-1j*pi*(n-1)-2j*pi*n*hk(u1)+j1
        # Phi1_kappa at fixed z: d/dkappa[Psi(u)/Psi(K)] by q-derivatives of ln theta (real base point) and continuation
        def F(q,u): return (2-n)*(mp.log(mp.jtheta(4,pi*(u-q.K)/(2*q.K),q.q)/mp.jtheta(4,0,q.q)))-mp.log(mp.jtheta(4,pi*u/q.K,q.q)/mp.jtheta(4,pi,q.q))/2
        def dF(u):  # avoids branch jumps of log
            t=lambda q:[mp.jtheta(4,pi*(u-q.K)/(2*q.K),q.q)/mp.jtheta(4,0,q.q),mp.jtheta(4,pi*u/q.K,q.q)/mp.jtheta(4,pi,q.q)]
            A,B,C=t(a),t(b),t(o); return ((2-n)*(B[0]-A[0])/C[0]-(B[1]-A[1])/C[1]/2)/(2*e)+D(u)*uk(u)
        S=lambda u:n*(chi-kap*dF(u))-mp.diff(lambda x:D(x)/r(x),u,h=mp.mpf(10)**-12)/o.zu(u)-(1+o.z(u)**2)*D(u)**2/o.zu(u)**2   # Phi2_u=-(S-n kappa A2')
        eps=mp.mpf(10)**-7
        A2r=gl(S,-K+eps,K-eps,6)/(2*(K-eps)*n*kap)
        V=gl(S,u0,u1,6); G3=dk(lambda q:q.K1/(pi*q.K)); d=-2j*pi*n
        # shift: d^3 G3/(6n)+d^2 hK/2+d(A2'+dF(u1))-V+4iK' n kappa A2'=0
        A2s=-(d**3*G3/(6*n)+d**2*hK(u1)/2+d*dF(u1)-V)/(d+4j*K1*n*kap)
        cl=dk(lambda q:chi*mp.log(q.m)-mp.log(q.K)/2-(n+1/n)/24*mp.log(1-q.m))
        print("   n=%-7s (2) %s (4) %s  A2': real period %s  shift %s  closed form %s"%(mp.nstr(n,5),mp.nstr(abs(tr),2),mp.nstr(abs(sh),2),mp.nstr(A2r,10),mp.nstr(A2s,10),mp.nstr(cl,10)))
