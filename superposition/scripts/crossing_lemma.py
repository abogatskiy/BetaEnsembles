"""Crossing lemma. p has exact order m; type a has self-phase p, type b has p^-1, mutual phase 1. When the kept point y1 passes above y2,
a final chamber with k_a a's and k_b b's in the middle interval is reached from i points of the left string, m-1 of the middle string (reversed)
and i' of the right string, with coefficient
  C = p^{g12} (-1)^{m-1} sum prod_{c=a,b} [k_c;u_c,v_c,w_c]_{p_c} p_c^{v_c(v_c-1)/2} B_c^{u_c} (A_c B_c)^{v_c} A_c^{w_c},
A_c, B_c = phase between type c and y1, y2.  Claim: C=1 for i=i'=0 and C=0 for 0<=i,i'<=m-1, i+i'>0, for every k_a+k_b=m-1+i+i' and all types
of y1,y2.  Exact arithmetic in the field Z/P, P prime = 1 mod m.  Controls: p of order m+1; b with self-phase p instead of p^-1."""
from functools import lru_cache
def isprime(n): return n>1 and all(n%d for d in range(2,int(n**.5)+1))
def run(m,order,flip=1):
    P=10**6//order*order+1
    while not isprime(P): P+=order
    p=next(x for g in range(2,99) for x in [pow(g,(P-1)//order,P)] if all(pow(x,d,P)!=1 for d in range(1,order)))
    P_={0:p,1:pow(p,-1,P) if flip else p}
    @lru_cache(None)
    def bi(n,k,c): return 0 if k<0 or k>n else 1 if n==0 else (bi(n-1,k-1,c)+pow(P_[c],k,P)*bi(n-1,k,c))%P
    ph=lambda c,d: P_[c] if c==d else 1
    bad0=bad=tot=0
    for y1 in (0,1):
        for y2 in (0,1):
            A=[ph(0,y1),ph(1,y1)]; B=[ph(0,y2),ph(1,y2)]
            def part(c,u,v,w):
                k=u+v+w; return bi(k,u,c)*bi(k-u,v,c)*pow(P_[c],v*(v-1)//2,P)*pow(B[c],u+v,P)*pow(A[c],v+w,P)%P
            for i in range(m):
                for j in range(m):
                    K=m-1+i+j
                    for ka in range(K+1):
                        s=sum(part(0,u,v,ka-u-v)*part(1,i-u,m-1-v,j-ka+u+v) for u in range(i+1) for v in range(m) if 0<=ka-u-v<=j)
                        s=s*ph(y1,y2)*(-1)**(m-1)%P; tot+=1
                        if i+j==0: bad0+=(s!=1)
                        else: bad+=(s!=0)
    return tot,bad0,bad
for m in range(2,9): print(f'm={m}: (coefficients, wrong at i=i\'=0, nonzero at i+i\'>0) = {run(m,m)}   control order m+1: {run(m,m+1)}   control b-phase p: {run(m,m,0)}',flush=True)
