"""The local columns at +-i satisfy y_right = A y_left, A=[[1/s,-(1-s)^2/s],[1/s,2-1/s]], s=e^{-2 pi i c}, on the vertical half-line,
and their large-zeta behavior, with the outer model, gives the amplitude equation."""
import mpmath as mp
mp.mp.dps=50; pi=mp.pi; I=mp.mpc(0,1); G=mp.gamma
def U(a,r,th):                                   # U(a,1,r e^{i th}) on the cover: U(z e^{2 pi i m})=U(z)-2 pi i m M(a,1,z)/Gamma(a)
    m=mp.ceil(th/(2*pi)-mp.mpf(1)/2-mp.mpf(10)**-30); w=th-2*pi*m     # w in (-pi,pi]; on the cut use the value from above
    z=mp.mpc(-r,mp.mpf(10)**-(2*mp.mp.dps)) if abs(w-pi)<mp.mpf(10)**-30 else r*mp.expj(w); return mp.hyperu(a,1,z)-2j*pi*m*mp.hyp1f1(a,1,z)/G(a)
def F(sg,c,r,th):                                # arg zeta=th; the left real half-line is th=-pi for sg=1 and th=pi for sg=-1
    return U(-sg*c,r,th), sg*I/(2*pi)*mp.expj(pi*c)*G(1+sg*c)**2*mp.exp(r*mp.expj(th))*U(1+sg*c,r,th+sg*pi)
if __name__=="__main__":
    for c in (mp.mpc('.31','.2'),mp.mpc('-1.7','-.45')):
        s=mp.expj(-2*pi*c)
        for sg in (1,-1):
            r=mp.mpf('1.3'); vr,Rr=F(sg,c,r,sg*pi/2); vl,Rl=F(sg,c,r,-sg*3*pi/2)
            print("c=%s at %+di: residuals"%(mp.nstr(c,4),sg),mp.nstr(abs(vr-(vl-(1-s)**2*Rl)/s),3),mp.nstr(abs(Rr-(vl/s+(2-1/s)*Rl)),3))
        # K(c)/N(c) at i and K(c-n)/N(c) at -i from the exact columns at a finite large zeta on the left ray, Richardson in 1/r
        n=mp.sqrt(2); lam=mp.mpf(3)
        def ratio(sg,r):
            th=-sg*pi; v,R=F(sg,c,r,th); vo=mp.exp(sg*c*(mp.log(r/lam)+I*th))*mp.exp(-sg*c*(mp.log(2)+I*sg*pi/2))   # ((z-i)/(z+i))^c
            cc=c if sg==1 else c-n; p,q=(-cc-1,cc+n-1) if sg==1 else (cc+n-1,-cc-1)
            Ro=mp.exp(-r+sg*I*lam+p*mp.log(r/lam)+q*(mp.log(2)-sg*I*pi/2)); return (R/Ro)/(v/vo)
        lim=lambda f:mp.richardson([f(mp.mpf(4*j)) for j in range(1,31)])[0]
        kp=lambda c_:I/(2*pi)*mp.expj(pi*(2*c_+n-1)/2)*G(1+c_)**2*mp.exp(-I*lam)*(2*lam)**(-1-2*c_)*2**(2-n)
        km=-I/(2*pi)*mp.expj(pi*(2*c+1-n)/2)*G(1-c)**2*mp.exp(I*lam)*(2*lam)**(2*c-1)*2**(2-n)
        print("   matching constants: at i",mp.nstr(abs(lim(lambda r:ratio(1,r))/kp(c)-1),3)," at -i",mp.nstr(abs(lim(lambda r:ratio(-1,r))/km-1),3),
              " N(c)/N(c-n) from them, relative error",mp.nstr(abs(kp(c-n)/km/((G(1+c-n)/G(1-c))**2*mp.exp(-2*I*lam)*(2*lam)**(2*n-4*c))-1),3))
