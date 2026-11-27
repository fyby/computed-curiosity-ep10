import numpy as np, subprocess, os, sys, math, time
from p1 import NC, TMP, DEG
def pairs(lens, masses, starts, pert, T, dt):
    n=len(lens); P=len(starts); s=np.zeros((P,2,2*n))
    for i,st in enumerate(starts):
        s[i,0,:n]=st; s[i,1,:n]=np.array(st)+pert
    s.tofile(TMP+"in2.f64")
    env={**os.environ,"NC_N":str(n),"NC_L":",".join(repr(float(x)) for x in lens),"NC_M":",".join(repr(float(x)) for x in masses)}
    subprocess.run([NC,"pairs",TMP+"in2.f64",str(P),str(T),repr(dt),TMP+"out2.f64"],check=True,env=env,capture_output=True)
    return np.fromfile(TMP+"out2.f64").reshape(P,5)
d=1e-4*DEG
for n in [1,2,3,4,5,6,7,8,10,12,16,20,24,32]:
    L=[2.0/n]*n; M=[1.0]*n
    angs=np.arange(110,130.01,1.0)
    starts=[[a*DEG]*n for a in angs]
    out={}
    for dt in [1/4800,1/9600]:
        t0=time.time()
        o_all=pairs(L,M,starts,np.full(n,d),60,dt)[:,2]
        pl=np.zeros(n); pl[-1]=d
        o_last=pairs(L,M,starts,pl,60,dt)[:,2]
        out[dt]=(o_all,o_last,time.time()-t0)
    a,b,tt=out[1/9600]; a2,b2,_=out[1/4800]
    hero=10  # 120 deg
    f=lambda x: np.median(np.where(x<0,99,x))
    print(f"n={n:2d} ALL hero {a[hero]:.2f} (dt2x {a2[hero]:.2f}) median {f(a):.2f} [{np.percentile(a,25):.2f},{np.percentile(a,75):.2f}] | LAST hero {b[hero]:.2f} median {f(b):.2f}  {tt:.0f}s",flush=True)
