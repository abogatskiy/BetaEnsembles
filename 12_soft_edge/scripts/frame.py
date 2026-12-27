"""The frame of the RH problem for large lam: sup|P-1| on the circles about +-i, over an orbit, in the gauge of the paper.
Exponents nu_+=al+sig_j at i, nu_-=al+1-sig_j at -i, sig_j in [0,1), block (v_j,R_j) at i, (v_j,R_{j+1}) at -i."""
import mpmath as mp, math
mp.mp.dps=25; J=mp.mpc(0,1); RAD=mp.mpf('.5')
def block(n,lam,nu,al,e,sg):
    """P-1 at sg*i for exponent nu, conjugated by the gauge lam^{Re al+1/2} and lam^{e}"""
    I=sg*J; best=mp.mpf(0); a=lam**(mp.mpf(1)/3); g=lam**(mp.re(al)+.5-e)
    for m in range(24):
        th=2*mp.pi*(m+.5)/24; x=RAD*mp.expj(th); xi=I+x
        ze=mp.sqrt(lam)*mp.sqrt(2*I*n)*x*mp.sqrt(1-I*x/3)
        w=-ze if abs(mp.arg(ze))>mp.pi/2 else ze                                       # P_+ or v: the algebraic function of the sector
        h=mp.exp(w*w/4)*mp.pcfd(nu,w)*mp.exp(-nu*mp.log(w)); h1=nu*mp.exp(w*w/4)*mp.pcfd(nu-1,w)*mp.exp(-(nu-1)*mp.log(w))
        y=J*w if mp.im(w)<=0 else -J*w
        r=mp.exp(y*y/4)*mp.pcfd(-nu-1,y)*mp.exp((nu+1)*mp.log(y)); r1=mp.exp(y*y/4)*mp.pcfd(-nu,y)*mp.exp(nu*mp.log(y))
        ga=mp.gamma(1+nu)
        up=abs(h1/ze*lam**nu/ga); lo=abs(r/ze*ga*lam**(-nu))
        best=max(best,abs(h-1),abs(r1-1),up/abs(g),lo*abs(g))
    return best
def orbit(n,b,al,lam,Jn=60):
    d=min(n%1,1-n%1)/5; sig=[(b-j*n)%1 for j in range(Jn+1)]; e=[0]*(Jn+2)
    for j,s in enumerate(sig):
        if s<2*d: e[j]+=d; e[j+1]-=d
        elif s>1-2*d: e[j]-=d; e[j+1]+=d
    return max(max(block(n,lam,al+s,al,e[j],1),block(n,lam,al+1-s,al,e[j+1],-1)) for j,s in enumerate(sig[:Jn])),d
if __name__=="__main__":
    for n,b,al,Jn in ((.5,0,0,2),(.5,.1,1.3,2),(1/3,0,0,3),(1/3,.02,2.2,3),(math.sqrt(2)-1,0,0,12),(math.sqrt(2)-1,.013,-.3,12),(1.4,0,.8,5)):
        r=[orbit(mp.mpf(n),mp.mpf(b),mp.mpf(al),mp.mpf(10)**k,Jn) for k in (4,8,12)]
        print("n=%.4f b=%s alpha=%s: delta=%.3f  sup|P-1| at lam=1e4,1e8,1e12: %s  exponents %s"%(n,b,al,r[0][1],[mp.nstr(x[0],2) for x in r],[mp.nstr(mp.log10(r[i][0]/r[i+1][0])/4,3) for i in (0,1)]))
