"""Asymptotics on a horizontal line, c=t+iy, t->+infinity, irrational n:
  M(c;x) = exp(-lambda^2/16n) G(c) rho(c;x)(1+o(1)),  rho=int gamma_u x^{E_u} e^{-2 pi i c u}du over Im u=-H,
  G(c)=e_w(w e^{2 pi i c})^2 e_w1(e^{2 pi i c/n})^2 = Phi_b((i/b)(c-(1-n)/2))^{-2},  w=e^{2 pi i n}, w1=e^{2 pi i/n}.
M is computed from the convergent series at x=0 (09_small_x/scripts/small_x.py) on the line Im u=-H through the saddle point.
Also: size of (x d/dx)M/M against |u*|^2;  control: G=1."""
import sys,time
sys.path.insert(0,"../../09_small_x/scripts")
from small_x import *
from multiprocessing import Pool
ctx.prec=400
NS={"1/sqrt2":lambda:1/arb(2).sqrt(),"sqrt3":lambda:arb(3).sqrt()}
D=6; W=4                                    # nodes u=r0+i/D, |u-r0|<=W
def lnG(c,n):                               # ln G from the logarithmic series
    s=acb(0); q,q1=e(n),e(1/n); t,t1=e(c),e(c/n)
    for m in range(1,400): s+=2*(t*q)**m/(m*(1-q**m))+2*t1**m/(m*(1-q1**m))
    return s
def slope(r,H,n,x):                         # d/du ln(gamma_u x^{E_u}) by a central difference of the shift ratios
    u=acb(r,-H); f=lambda v:(r1(v-arb(1)/2,n)*((E(v+arb(1)/2,n)-E(v-arb(1)/2,n))*x.log()).exp())
    return f(u)
def job(a):
    name,xs,ys,H=a; n=NS[name](); x=arb(xs); y=arb(ys); l2=(PI*n*x)**2; H=arb(H)
    lo,hi=-10.,40.                          # |h(u+1/2)/h(u-1/2)| e^{2 pi y}=1 fixes the real part of the saddle
    g=lambda r:float((abs(slope(arb(r),H,n,x))*(2*PI*y).exp()).log().mid())
    for _ in range(40):
        mid=(lo+hi)/2
        if g(mid)>0: lo=mid
        else: hi=mid
    r0=arb(round(lo*D)/D); import math; nn=float(n)
    # t=Im of ln h(u+1/2)-ln h(u-1/2) over 2 pi, continuous branch from ln Gamma
    v=acb(lo,-H)-arb(1)/2; X=n*v; lg_=lambda z:acb(z).lgamma()
    ln=(2*PI*n).log()*2*X+4*lg_(1+X)+lg_(1+X+n)+lg_(2+X-n)-(v+1).log()-lg_(1+2*X)-lg_(2+2*X)-lg_(1+2*X+n)-lg_(2+2*X-n)+(E(v+1,n)-E(v,n))*x.log()
    t=float(ln.imag.mid())/(2*math.pi)
    M=acb(0);M1=acb(0);rho=acb(0)
    rows=[]
    for i in range(D):
        base=acb(r0-W+arb(i)/D,-H); k=kappa(base,n); vm=W+5; L=int((W+vm)*nn)+1; J=W+vm
        cache={}; kl=k; ks=[]
        for l in range(L+1):
            q=kl; v=base+l/n
            for j in range(J+1):
                if j+l/nn<=J: 
                    h=acb(0);h1=acb(0)
                    B=block(v,n,8)
                    for m,g_ in enumerate(B): h+=g_*l2**m; h1+=g_*l2**m*(E(v,n)+2*m)
                    f=q*(E(v,n)*x.log()).exp(); cache[j,l]=(f*h,f*h1)
                    if l==0: ks.append(f)
                q*=r1(v,n); v=v+1
            kl*=rh(base+l/n,n)
        for m in range(2*W):
            u=base+m; A=row(u,n,J-m,0); Bb=row(u,n,L,1); p=acb(0);p1=acb(0)
            for j in range(J-m+1):
                for l in range(L+1):
                    if (j+m,l) in cache: w=A[j]*Bb[l]; p+=w*cache[j+m,l][0]; p1+=w*cache[j+m,l][1]
            rows.append((u,p,p1,ks[m]))
    c=acb(arb(t),y)
    M,M1,rho=[sum((r[k]*e(-c*r[0]) for r in rows),acb(0))/D for k in (1,2,3)]
    q=M/(rho*(-l2/(16*n)).exp()); G=lnG(c,n).exp(); f=lambda z:complex(float(z.real.mid()),float(z.imag.mid()))
    return name,xs,ys,float(H),lo,f(c),f(q/G),f(q),f(M1/M/(n*acb(arb(lo),-H)**2))
if __name__=="__main__":
    J=[(a,x,y,H) for a in NS for x,y in (("0.5","0.6"),("1.0","0.4")) for H in (4,8,16,32,64)]
    t=time.time()
    with Pool(8) as p:
        for r in p.imap(job,J): print("n=%-7s x=%s y=%s u*=%.2f-%gi c=%.3f%+.1fi  M/(g G rho)=%.5f%+.5fi  control G=1: %.3f%+.3fi  xM'/(n u*^2 M)=%.3f%+.3fi"%(r[0],r[1],r[2],r[4],r[3],r[5].real,r[5].imag,r[6].real,r[6].imag,r[7].real,r[7].imag,r[8].real,r[8].imag),flush=True)
    print("%.0fs"%(time.time()-t))
