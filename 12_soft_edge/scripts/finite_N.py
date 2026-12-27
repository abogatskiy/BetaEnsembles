"""Section 1.2. (1) For N=2 the averages <prod (w-l_j)^{-n}|l_j-E|^{2a} s^{1(l_j>E)}> satisfy the equation in (w,E), and
v_N(c,E)=c^{1-nN}e^{-nc^2/2} int e^{ncw}<...>dw satisfies v_E+(c/n)v_cc+(c^2-Ec+N)v_c-2 a c v=0.
(2) With c=N^{1/2}-N^{1/6}z, E=2N^{1/2}+N^{-1/6}t it becomes the equation of the soft edge."""
import numpy as np, sympy as sp
from scipy.special import hyp1f1
from numpy.polynomial.legendre import leggauss
X,W=leggauss(60); L=9.
def grid(E):                                       # composite Gauss rule split at E, l=E+-u^4 removes the root singularity
    p=[]; w=[]
    for sg,R in ((-1,L+E),(1,L-E)):
        b=np.linspace(0,R**.25,4)
        for i in range(3):
            u=(b[i]+b[i+1])/2+(b[i+1]-b[i])/2*X; p.append(E+sg*u**4); w.append((b[i+1]-b[i])/2*W*4*u**3)
    return np.concatenate(p),np.concatenate(w)
def av(E,n,a,s,g):                                 # l1<l2 by symmetry: integrate over sum and ordered pairs with a smooth substitution
    l,w=grid(E); f=lambda x:abs(x-E)**(2*a)*np.where(x>E,s,1)*np.exp(-n*x*x/2)
    d,dw=[],[]; b=np.linspace(0,(2*L)**.25,5)
    for i in range(4): u=(b[i]+b[i+1])/2+(b[i+1]-b[i])/2*X; d.append(u**4); dw.append((b[i+1]-b[i])/2*W*4*u**3)
    d=np.concatenate(d); dw=np.concatenate(dw); tot=0
    for x,wx in zip(l,w):                          # l2=x+d; split d at E-x if x<E
        if x<E:
            q=E-x; y=[];yw=[]
            for A,B,m in ((0,q/2,0),(q/2,q,1)):    # singular ends d=0 and d=q
                u=(1+X)/2; h=(B-A)*u**4; y.append(A+h if m==0 else B-h); yw.append((B-A)*4*u**3*W/2)
            r=np.linspace(0,max(L-E,1)**.25,4)
            for i in range(3): u=(r[i]+r[i+1])/2+(r[i+1]-r[i])/2*X; y.append(q+u**4); yw.append((r[i+1]-r[i])/2*W*4*u**3)
            D=np.concatenate(y); DW=np.concatenate(yw)
        else: D,DW=d,dw
        tot+=wx*f(x)*np.sum(DW*D**(2*n)*f(x+D)*g(x,x+D))
    return tot
def eqs(n,a,s,E=.4,c=.9,w0=.7+1.1j,h=2e-2):
    G=lambda w:lambda x,y:((w-x)*(w-y))**0*(w-x)**(-n)*(w-y)**(-n)
    V=lambda c:lambda x,y:np.exp(n*c*x-n*c*c/2)*hyp1f1(n,2*n,n*c*(y-x))
    st=np.array([1,-8,0,8,-1])/12/h; s2=np.array([-1,16,-30,16,-1])/12/h**2; k=np.arange(-2,3)*h; N=2
    a1=[av(E,n,a,s,G(w0+q)) for q in k]; aE=[av(E+q,n,a,s,G(w0)) for q in k]
    T=[s2@a1/n, w0*(st@a1), n*N*a1[2], -(2*a/n*(st@a1)+st@aE)/(w0-E)]
    b=[av(E,n,a,s,V(c+q)) for q in k]; bE=[av(E+q,n,a,s,V(c)) for q in k]
    U=[st@bE, c/n*(s2@b), (c*c-E*c+N)*(st@b), -2*a*c*b[2]]
    return abs(sum(T))/max(map(abs,T)),abs(sum(U))/max(map(abs,U))
for n,a,s in ((.5,.3,.4),(.8,0,.3+.2j),(1.7,.6,0)): print("n=%.1f alpha=%.1f: relative residuals in (w,E) and (c,E): %.0e %.0e"%((n,a)+eqs(n,a,s)))
N,n,al,z,t,m=sp.symbols('N n alpha z t m',positive=True); f=sp.Function('v')(z,t)   # N=m^6; v_N=e^{2 al m^3 E} v
c=m**3-m*z; E=2*m**3+t/m; ve=m*sp.diff(f,t)+2*al*m**3*f; vc=-sp.diff(f,z)/m; vcc=sp.diff(f,z,2)/m**2
q=sp.expand((ve+c/n*vcc+(c*c-E*c+m**6)*vc-2*al*c*f)/m)
print("limit:",sp.limit(q.subs({sp.diff(f,z,2):sp.Symbol('vzz'),sp.diff(f,z):sp.Symbol('vz'),sp.diff(f,t):sp.Symbol('vt'),f:sp.Symbol('v')}),m,sp.oo))
