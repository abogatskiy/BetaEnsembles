"""Exact check of c_i(a,b) = (a/2)^i c_i(4/a, a b/2) to order 30, in Gaussian rationals.
Control: the identity without the factor (a/2)^i fails."""
from shift_exact import *
ORD=30
for a,b in ((Fr(2,3),G(Fr(1,5),Fr(3,20))),(Fr(7,5),G(Fr(-3,7),Fr(1,2))),(Fr(5),G(Fr(3,10)))):
    A=coeffs(a,b,ORD); B=coeffs(4/a,b*(a/2),ORD)
    ok=all((A[i]-B[i]*((a/2)**i)).iszero() for i in range(ORD+1)); ctl=any(not (A[i]-B[i]).iszero() for i in range(1,ORD+1))
    print('a=%s b=%s: exact to order %d: %s; control fails: %s'%(a,b,ORD,ok,ctl))
