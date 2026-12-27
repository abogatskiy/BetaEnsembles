"""The series solution of the RH problem at t -> -infinity (p=2 alpha, n=beta/2, nu=nu_+=alpha+c, nu'=nu_-=alpha-c, lam=(-t)^{3/2}, xi=z/sqrt(-t)).
1. Connection formulas for h(x)=e^{x^2/4}D_nu(x), used at z=ia; those at -ia are the complex conjugate ones.
2. Leading terms: the two expressions for K(c) agree for B(c) of the paper.
3. Orders 1..KMAX: with V_k(c,xi) from the backward equation and W_k(c,xi)=V_k(c+n/2,-xi) at alpha -> n/2-1-alpha,
   the matching at xi=i of (v_c,R_c) and at xi=-i of (v_c,R_{c-n}) has analytic E_1,E_2, i.e. all principal parts vanish."""
import mpmath as mp
from modes import expansion_full, lnC
mp.mp.dps=40; J=mp.mpc(0,1); KMAX=4          # Laurent series in x=xi-+i: coefficients of x^{-O},x^{1-O},...
def ser(f,m): return mp.taylor(f,0,m)
def mul(a,b,L): return [mp.fsum(a[i]*b[k-i] for i in range(k+1)) for k in range(L)]
def check(n,al,c,sg):
    cj=mp.conj; I=sg*J; nu=al+sg*c; nup=al-sg*c; cR=c if sg>0 else c-n       # index of R
    L=8*KMAX+10; O=3*KMAX+2                                                 # x^{-O} ... x^{L-O-1}
    fac=lambda x:mp.sqrt(1-I*x/3); g=mp.sqrt(2*I*n)                           # phi=g x fac(x)
    r1=ser(lambda x:(1+x/(2*I))**nup*fac(x)**(-nu),L); r2=ser(lambda x:(1+x/(2*I))**(n-1-nup)*fac(x)**(nu+1),L)
    def ph(m): s=ser(lambda x:g**m*fac(x)**m,L); return s,m                   # phi^m = x^m * series
    def lau(d):                                                              # {(s,j):coef} of (xi-s i)^-j -> x^{-O}..., x=xi-I
        out=[mp.mpc(0)]*L
        for (s,j),v in d.items():
            if j==0: out[O]+=v
            elif s==sg: out[O-j]+=v
            else:
                for k in range(L-O): out[O+k]+=v*mp.binomial(-j,k)*(2*I)**(-j-k)
        return out
    V=[lau(d) for d in expansion_full(c,n,2*al,KMAX)]
    Wd=expansion_full(cR+n/2,n,n-2-2*al,KMAX); W=[lau({(-s if j else s,j):v*(-1)**j for (s,j),v in d.items()}) for d in Wd]
    A=lambda s,a: mul(s,a,L)                                                 # analytic series times Laurent list (index shifted by O)
    def shift(a,m): return [a[i-m] if 0<=i-m<L else mp.mpc(0) for i in range(L)]
    def P(m,a): s,_=ph(m); return shift(mul(s,a,L),m)
    f=[(-1)**j*mp.rf(-nu,2*j)/(mp.factorial(j)*2**j) for j in range(KMAX+1)]; r=[mp.rf(nu+1,2*j)/(mp.factorial(j)*2**j) for j in range(KMAX+1)]
    E1=[];E2=[];bad=[]; zero=[mp.mpc(0)]*L
    for k in range(KMAX+1):
        a=mul(r1,V[k],L); b=mul(r2,W[k],L); e2=lambda i:E2[i] if i>=0 else zero
        for j in range(0,k+1):
            if j: a=[x-f[j]*y for x,y in zip(a,P(-2*j,E1[k-j]))]; b=[x-r[j]*y for x,y in zip(b,P(-2*j,E1[k-j]))]; b=[x-r[j]*y for x,y in zip(b,P(1-2*j,e2(k-j)))]
            a=[x-f[j]*(nu-2*j)*y for x,y in zip(a,P(-1-2*j,e2(k-1-j)))]; b=[x+r[j]*(1+nu+2*j)*y for x,y in zip(b,P(-1-2*j,e2(k-1-j)))]
        d=[y-x for x,y in zip(a,b)]                                          # phi E_{2,k}
        bad.append(max([abs(x) for x in a[:O]]+[abs(x) for x in d[:O+1]])/max(1,max(abs(x) for x in V[k]+W[k])))
        a[:O]=[mp.mpc(0)]*O; d[:O+1]=[mp.mpc(0)]*(O+1); E1.append(a); E2.append(P(-1,d))
    return bad
if __name__=="__main__":
    n,al,c=mp.mpf('.7'),mp.mpf('.3'),mp.mpc('.31','.17'); D=lambda v,x:mp.pcfd(v,x); nu=al+c
    for x in (mp.mpc(1.1,.4),mp.mpc(-.7,-1.3)):
        a=D(nu,x)-mp.expjpi(nu)*D(nu,-x)-mp.sqrt(2*mp.pi)/mp.gamma(-nu)*mp.expjpi((nu+1)/2)*D(-nu-1,-J*x)
        b=D(nu,x)-mp.expjpi(-nu)*D(nu,-x)-mp.sqrt(2*mp.pi)/mp.gamma(-nu)*mp.expjpi(-(nu+1)/2)*D(-nu-1,J*x); print("connection formulas",mp.nstr(abs(a),2),mp.nstr(abs(b),2))
    for n,al,c in ((.7,.3,mp.mpc(.31,.17)),(mp.sqrt(3),-.2,mp.mpc(-.8,.4)),(1,.45,mp.mpc(.2,-.3)),(.5,0,mp.mpc(1.3,.1))):
        n,al=mp.mpf(n),mp.mpf(al); lam=mp.mpf('1.7'); a=lam**(mp.mpf(1)/3)
        lB=lambda c:-4*J*c*lam/3+J*mp.pi*c*(2*al+n-1)/(2*n)-c*c/n*mp.log(8*lam)+lnC(c,n,2*al)
        K1=lambda c:mp.exp(lB(c)-(al+c+.5)*mp.log(2*n*a)+(2*al-2*c+1-n)*mp.log(2*a)-2*J*n*lam/3+J*mp.pi*(al+mp.mpf(1)/4+(n-1-al+c)/2))*mp.gamma(1+al+c)/mp.sqrt(2*mp.pi)
        K2=lambda c:mp.exp(lB(c)-(al-c+.5)*mp.log(2*n*a)+(2*al+2*c+1-n)*mp.log(2*a)+2*J*n*lam/3-J*mp.pi*(al+mp.mpf(1)/4+(n-1-al-c)/2))*mp.gamma(1+al-c)/mp.sqrt(2*mp.pi)   # K(c-n)
        print("n=%s alpha=%s c=%s: K(c-n) %s; orders 0..%d at i: %s at -i: %s"%(mp.nstr(n,4),mp.nstr(al,3),mp.nstr(c,3),mp.nstr(abs(K1(c-n)/K2(c)-1),2),KMAX,[mp.nstr(x,1) for x in check(n,al,c,1)],[mp.nstr(x,1) for x in check(n,al,c,-1)]))
