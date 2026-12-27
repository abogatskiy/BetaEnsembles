# (ln F)' from the prediction at n=1 vs Wu-Xu-Zhao (1.19) with coefficient m in 2i(m b^2-al^2)
import mpmath as mp
mp.mp.dps=30; J=mp.mpc(0,1)
def lB(c,al,t):
    lam=(-t)**mp.mpf(1.5); G=mp.barnesg
    lC=mp.log(G(1+al+c)*G(1+al-c)/G(1+al)**2)
    return -2*mp.pi*J*c*(2*lam/(3*mp.pi)-al/2)-c*c*mp.log(8*lam)+lC
def lF(al,b,t): return al**2/2*mp.log(-t)+mp.log(sum(mp.exp(lB(b+k,al,t)-lB(b,al,t)) for k in (-1,0,1)))+lB(b,al,t)
def wxz(al,b,s,m):
    th=mp.mpf(4)/3*abs(s)**mp.mpf(1.5)-al*mp.pi-6*J*b*mp.log(2)-3*J*b*mp.log(abs(s)); g=mp.gamma
    return 2*b*J*mp.sqrt(-s)+J/(4*s)*(2*J*(m*b*b-al*al)+g(1+al-b)/g(al+b)*mp.exp(J*th)-g(1+al+b)/g(al-b)*mp.exp(-J*th))
for al,b in ((mp.mpf('.3'),mp.mpc(.1,.15)),(mp.mpf('-.2'),mp.mpc(-.05,.2)),(0,mp.mpc(0,-.1))):
    for t in (-50,-500,-5000):
        d=mp.diff(lambda x:lF(al,b,x),t); print(al,b,t,*[mp.nstr(abs((d-wxz(al,b,mp.mpf(t),m))*t),3) for m in (1,3)])
