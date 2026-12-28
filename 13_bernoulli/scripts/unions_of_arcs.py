import re
src=open('arc_zeros.py').read().split("for N,k in ((3,2)")[0]; exec(src)
def gen(S,N,arcs):  # arcs: list of (start,len), in fractions
    A={}
    def a(m):
        return sum(mp.mpf(l) if m==0 else (mp.expjpi(2*m*(b+l))-mp.expjpi(2*m*mp.mpf(b)))/(2j*mp.pi*m) for b,l in arcs)
    tot=[mp.mpc(0)]*(N+1)
    for e,c in S.items():
        p=[mp.mpc(1)]
        for m in e:
            x=A.setdefault(m,a(m)); y=(1 if m==0 else 0)-x
            q=[mp.mpc(0)]*(len(p)+1)
            for i,v in enumerate(p): q[i]+=v*y; q[i+1]+=v*x
            p=q
        for i in range(N+1): tot[i]+=c*p[i]
    return [mp.re(t) for t in tot]
def Z(S,N,arcs): return sorted(mp.polyroots(gen(S,N,arcs)[::-1],maxsteps=500,extraprec=400),key=lambda z:mp.re(z))
Ss={(N,k):poly_even(N,k) for N,k in ((3,1),(3,2),(3,3),(4,2),(4,3))}
print('two arcs and more: worst |Im|/|s| over random unions')
import random; random.seed(1)
for (N,k),S in Ss.items():
    w=0;bad=0
    for _ in range(40):
        c=sorted(random.random() for _ in range(4)); z=Z(S,N,[(c[0],c[1]-c[0]),(c[2],c[3]-c[2])]); t=max(abs(mp.im(x))/abs(x) for x in z); bad+=t>1e-20; w=max(w,t)
    print('beta',2*k,'N',N,'nonreal in',bad,'of 40, worst',mp.nstr(w,3),flush=True)
print('N equal arcs of total 0.5 at spacing 1/N'); 
for (N,k),S in Ss.items(): print(2*k,N,[mp.nstr(x,3) for x in Z(S,N,[(j/mp.mpf(N),mp.mpf(1)/(2*N)) for j in range(N)])])
print('single arc: monotone zeros?')
for (N,k),S in Ss.items():
    T=[Z(S,N,[(0,mp.mpf(j)/40)]) for j in range(1,40)]
    print(2*k,N,'real',all(abs(mp.im(x))<1e-25*abs(x) for t in T for x in t),'increasing in length',all(mp.re(b)>mp.re(a) for t,u in zip(T,T[1:]) for a,b in zip(t,u)))
