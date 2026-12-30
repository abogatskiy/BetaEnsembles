"""Remark on other determinants: sum over triples of det(L_A)^a z^A for seven vectors in R^3, W=4^a, at z=(2,2,2,t,-1,t,2)."""
from itertools import combinations
import sympy as sp
W,t=sp.symbols('W t'); z=(2,2,2,t,-1,t,2); V=[(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1)]
p=0
for A in combinations(range(7),3):
    d=abs(sp.Matrix([V[i] for i in A]).det()); assert d in (0,1,2)
    p+=(0,1,W)[d]*sp.prod([z[i] for i in A])
assert sp.expand(p-((8-W)*t**2+16*t+16))==0
print('polynomial',sp.collect(sp.expand(p),t),'  discriminant',sp.factor(sp.discriminant(p,t)))
