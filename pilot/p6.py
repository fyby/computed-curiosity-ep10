import numpy as np, math, time
from p2 import pairs, DEG
import subprocess, os
from p1 import NC, TMP
def pairs_multi(L,M,base,perts,T,dt):
    n=len(L); P=len(perts); s=np.zeros((P,2,2*n)); s[:,0,:n]=base; s[:,1,:n]=base
    for i,p in enumerate(perts): s[i,1,:n]+=p
    s.tofile(TMP+"m.f64")
    env={**os.environ,"NC_N":str(n),"NC_L":",".join(repr(float(x)) for x in L),"NC_M":",".join(repr(float(x)) for x in M)}
    subprocess.run([NC,"pairs",TMP+"m.f64",str(P),str(T),repr(dt),TMP+"m.out"],check=True,env=env,capture_output=True)
    return np.fromfile(TMP+"m.out").reshape(P,5)
ds=10.0**-np.arange(1,14)
for n in [13,21,34]:
    L=[2/n]*n; M=[1]*n; base=np.full(n,120*DEG)
    for dt in [1/9600,1/19200,1/38400,1/76800]:
        perts=[]
        for d in ds:
            p=np.zeros(n); p[-1]=d*DEG; perts.append(p)
        t0=time.time(); o=pairs_multi(L,M,base,perts,12,dt)[:,2]
        sl=np.polyfit(np.log10(ds[1:11]),o[1:11],1)
        print(f"n={n} dt=1/{round(1/dt)}: "+" ".join(f"{x:.2f}" for x in o)+f" | s/dec {-sl[0]:.3f} [{time.time()-t0:.0f}s]",flush=True)
