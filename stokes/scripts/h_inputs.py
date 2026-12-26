"""Checks for stokes.tex.  (1) S_n = sum Z^l/(q;q)_l, Z=(1-s)^2 T, q=1/w: S_n s^{-1} = N S_n and (wZ) S_n T^P = (1-N)^2 S_n, T^P = w s^{-2} T^{-1},
order by order in T at irrational n (operators sum a_l(c) T^l stored as lists of functions). (2) g_n(c)/g_{1/n}(c/n) = sin(pi c)/sin(pi c/n).
(3) coefficient of u in the resonant terms of log Phi_b(-i b u) at n=p/q: sum = (u/q) log(1-(-1)^{p+q} X), X=e^{-2 pi i p u}.
(4) the integral (1.4) against (1.5) and, at n=1, the dilogarithm; g(c+p)^2 = eps (1-S)^2 g(c)^2; f* = F'."""
from mpmath import mp; mp.dps=30
from faddeev import Dgauge
n=mp.sqrt(2)-mp.mpf(1)/3; w=mp.expjpi(2*n); s=lambda c:mp.expjpi(-2*c); L=7
def mul(A,B): # (a T^i)(b T^j) = a(c) b(c-i n) T^{i+j}; dict shift->function
    out={}
    for i,a in A.items():
        for j,b in B.items(): out.setdefault(i+j,[]).append((a,b,i))
    return {k:(lambda c,t=t:mp.fsum(a(c)*b(c-i*n) for a,b,i in t)) for k,t in out.items()}
def dev(A,B,cut,c=mp.mpc('0.23','0.11')):
    z=lambda D,k:D[k](c) if k in D else mp.mpf(0)
    return max(abs(z(A,k)-z(B,k))/(1+abs(z(A,k))) for k in set(A)|set(B) if k<=cut)
def Sn(q):
    S={0:lambda c:mp.mpf(1)}
    for l in range(1,L+1):
        S[l]=lambda c,l=l:mp.fprod((1-s(c-i*n))**2 for i in range(l))/mp.fprod(1-q**i for i in range(1,l+1))
    return S
Z={1:lambda c:(1-s(c))**2}; N={0:lambda c:1/s(c),1:lambda c:-(1-s(c))**2/s(c)}
M1={0:lambda c:1-1/s(c),1:lambda c:(1-s(c))**2/s(c)}; TP={-1:lambda c:w/s(c)**2}
for name,q in(('q=1/w',1/w),('control q=w',w)):
    S=Sn(q); wZ={1:lambda c:w*(1-s(c))**2}
    print('(1)',name,mp.nstr(dev(mul(S,{0:lambda c:1/s(c)}),mul(N,S),L-1),3),mp.nstr(dev(mul(mul(wZ,S),TP),mul(mul(M1,M1),S),L-1),3))
g=lambda c,n:mp.expjpi((n-1)*c/(2*n))*Dgauge(c,n)
for m in(mp.mpf(3)/2,n,mp.mpf(2)/5):
    c=mp.mpc('0.31','0.2'); print('(2) n=%s'%mp.nstr(m,5),mp.nstr(abs(g(c,m)/g(c/m,1/m)*mp.sin(mp.pi*c/m)/mp.sin(mp.pi*c)-1),3))
mp.dps=50
for p,q in((3,2),(2,3),(5,3)):
    e=mp.mpf(10)**-25; m=mp.mpf(p)/q+e; f=lambda j,u:(-1)**(q*j)/(2j*q*j)*mp.expjpi(-2*q*j*m*u)/mp.sin(mp.pi*q*j*m)+(-1)**(p*j)/(2j*p*j)*mp.expjpi(-2*p*j*u)/mp.sin(mp.pi*p*j/m)
    r=0
    for j in(1,2,3):
        h=lambda u:f(j,u)*mp.expjpi(2*p*j*u); r=max(r,abs((h(mp.mpf('.7'))-h(mp.mpf('.2')))/mp.mpf('.5')+mp.mpf((-1)**((p+q)*j))/(q*j)))
    print('(3)',p,q,mp.nstr(r,3))
mp.dps=30
def Phi(y,b): # contour R+i0 replaced by R+i h, below the first pole
    h=mp.mpf('.4')*mp.pi*min(b,1/b); k=lambda t:mp.exp(-2j*y*(t+1j*h))/(4*mp.sinh(b*(t+1j*h))*mp.sinh((t+1j*h)/b)*(t+1j*h))
    return mp.exp(mp.quad(k,[-60,-20,-5,-1,0,1,5,20,60]))
b=mp.sqrt(mp.mpf('1.7')); y=mp.mpc('-.3','.1'); print('(4) functional equation',mp.nstr(abs(Phi(y-.5j*b,b)/Phi(y+.5j*b,b)/(1+mp.exp(2*mp.pi*b*y))-1),3))
X=mp.exp(2*mp.pi*y); print('(4) n=1',mp.nstr(abs(mp.log(Phi(y,mp.mpf(1)))-1j/(2*mp.pi)*(mp.polylog(2,X)+2*mp.pi*y*mp.log(1-X))),3))
for p,q in((3,2),(2,3),(5,3)):
    m=mp.mpf(p)/q; c=mp.mpc('.31','.2'); S=mp.expjpi(-2*q*c); f=mp.mpc('.02','.01'); Zc=(1-S)**2*f; cs=c-1j/(2*mp.pi*q)*mp.log(1-Zc); Ss=mp.expjpi(-2*q*cs)
    print('(4)',p,q,mp.nstr(abs((g(c+p,m)/g(c,m))**2/((-1)**(p+q)*(1-S)**2)-1),3),mp.nstr(abs((1-Ss)**2/(Zc*Ss**2)/((1-Zc-S)**2/(Zc*S**2))-1),3))
