"""Test of formula (C): direct continuation (curved contours, tracked arguments) against the sum of real integrals weighted by (C).
usage: run_tests.py A B2 ... (labels or their first letters)    Columns: relative difference; then the controls, which must not be small."""
import numpy as np, sys, time
import continuation as C

C.GRADE[0]=2
VARIANTS=('inverse','omit b in I','inversions','plain multinomial','wrong translation')
generic=(0.7,0.45); m3=(2/3,4/3); m4=(0.5,1.5)
# (label, N, string lengths, number of type-b unkept points, kept types, exponents (g_a,g_b), mu, sign, n_direct, n_real)
CASES=[
 ('A1',3,(1,1,1),1,(0,0,0),generic,0.37,1,36,24),
 ('A2',3,(1,1,1),2,(1,0,1),generic,0.37,1,36,24),
 ('A3',3,(1,1,1),1,(1,1,0),generic,0.37,-1,36,24),
 ('A4',2,(1,1,0),1,(0,0),generic,0.37,1,36,24),
 ('A5',2,(1,1,0),1,(0,1),generic,0.37,-1,36,24),
 ('B1',3,(1,2,1),2,(0,0,0),generic,0.37,1,32,24),
 ('B2',3,(2,1,2),2,(0,1,0),generic,0.37,1,28,20),
 ('B3',3,(0,3,0),1,(1,1,0),generic,0.37,1,28,24),
 ('C1',2,(2,2,0),2,(0,0),m3,0.37,1,32,24),
 ('C2',2,(2,2,0),1,(0,1),m3,0.37,1,32,24),
 ('C3',2,(2,2,0),2,(1,1),generic,0.37,1,32,24),
 ('C4',2,(2,2,0),2,(1,0),m3,0.0,-1,32,24),
 ('D1',3,(2,2,2),2,(0,0,0),m3,0.37,1,32,14),
 ('D2',3,(2,2,2),3,(0,1,1),generic,0.37,1,32,14),
 ('D3',3,(2,2,2),1,(1,0,1),m3,0.37,-1,32,14),
 ('E1',2,(3,3,0),2,(0,0),m4,0.37,1,17,14),
 ('E2',2,(3,3,0),3,(1,0),generic,0.37,1,17,14),
]
def run(label,N,L,nb,kt,g,mu,sign,nd,nr):
    t0=time.time()
    d=0.55
    cfg=C.Config(N,d,2.3,(0.3 if len(label) and label[0]=='E' else 0.4) if N==2 else 0.8,sign)
    C.MAXJUMP[0]=0
    D=C.Direct(cfg,L,nd,T=40)
    lhs=sum(D.value(C.split(w,L),kt,g,mu) for w in C.type_words(sum(L),nb))
    R=C.RHS(cfg,L,nb,kt,g,mu,lambda LL:nr)
    base='below' if sign<0 else ''
    rhs=R.value(base)
    ctr=[]
    for v in VARIANTS:
        if v=='inverse' and sign<0: val=R.value('')
        elif v=='omit b in I' or sign>0: val=R.value(v)
        else: val=None               # variants defined for passage above only
        ctr.append('-' if val is None else '%.1e'%(abs(lhs-val)/abs(rhs)))
    # the single term i=i'=0 with coefficient 1, i.e. D(theta_2,theta_1,..), meaningful if g_a+g_b=2 and L=(m-1,m-1,m-1)
    main=sum(I for (i,ip,k),I in R.terms.items() if i==0 and ip==0)
    extra=''
    if abs(sum(g)-2)<1e-12 and len(set(L[:N]))==1: extra='  |cont - D(th2,th1)|/|D| = %.1e'%(abs(lhs-main)/abs(main))
    else: extra='  |cont - D(th2,th1)|/|D| = %.1e (not expected to vanish)'%(abs(lhs-main)/abs(main))
    print(f'{label}: N={N} strings={L} nb={nb} kept={kt} g=({g[0]:.3f},{g[1]:.3f}) mu={mu} passage={"above" if sign>0 else "below"} n=({nd},{nr})')
    print(f'     continued = {lhs:.10f}   formula (C) = {rhs:.10f}')
    print(f'     rel.diff {abs(lhs-rhs)/abs(rhs):.1e} | controls '+', '.join(f'{v}: {c}' for v,c in zip(VARIANTS,ctr)))
    print(f'   {extra}   max arg step {C.MAXJUMP[0]:.2f}  time {time.time()-t0:.0f}s',flush=True)
    C.simplex.cache_clear()

for c in CASES:
    if c[0][0] in sys.argv[1:] or c[0] in sys.argv[1:]: run(*c)
