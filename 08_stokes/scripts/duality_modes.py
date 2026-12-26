"""Formal inputs of asymptotics.tex in exact arithmetic: reflection c_i(kappa,-c) = (-1)^i c_i(kappa,c) and duality
c_i(4/beta,b) = n^{-i} c_i(beta,b/n), n = beta/2. It does not test the statements on the modes themselves."""
import sympy as sp
def ci(a,b,K):
    v={0:sp.Integer(1)}; out=[sp.Integer(1)]
    for i in range(K):
        g={m:x*(m-b)**2 for m,x in v.items()}; nx={}
        for m in range(-i-1,i+2):
            if m: nx[m]=((-(a*b*b+i))*v.get(m,0)+a*(g.get(m,0)-(g.get(m-1,0)+g.get(m+1,0))/2))/(sp.I*m)
        nx[0]=-a*((1+b)**2*nx[-1]+(1-b)**2*nx[1])/(2*(i+1)); v={m:sp.expand(x) for m,x in nx.items()}; out.append(sp.expand(sum(v.values())))
    return out
for n,b in((sp.Rational(3,2),sp.Rational(1,7)),(sp.Rational(2,5),sp.Rational(3,11))):
    A,R,D=ci(2/n,b,8),ci(2/n,-b,8),ci(2*n,b/n,8)
    print(n,'reflection',all(sp.expand(R[i]-(-1)**i*A[i])==0 for i in range(9)),'duality',all(sp.expand(D[i]/n**i-A[i])==0 for i in range(9)),
          'control (no rescaling)',all(sp.expand(D[i]-A[i])==0 for i in range(9)))
