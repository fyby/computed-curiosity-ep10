import numpy as np, subprocess, os, math, time
from p1 import NC, TMP, DEG
def tips(L,M,starts,T,dt,every):
    n=len(L); P=len(starts); s=np.array(starts,float); s.tofile(TMP+"t.f64")
    env={**os.environ,"NC_N":str(n),"NC_L":",".join(repr(float(x)) for x in L),"NC_M":",".join(repr(float(x)) for x in M)}
    subprocess.run([NC,"tips",TMP+"t.f64",str(P),str(T),repr(dt),str(every),TMP+"t.out"],check=True,env=env,capture_output=True)
    return np.fromfile(TMP+"t.out",dtype=np.float32).reshape(-1,P,n,2)
for n in [2,3,5,8,13,21,34]:
  for dt in [1/9600,1/19200]:
    L=[2/n]*n; M=[1]*n
    a=np.zeros(2*n); a[:n]=120*DEG; b=a.copy(); b[n-1]+=1e-4*DEG
    ev=int(round(1/(dt*480)))  # 480 samples/s
    t0=time.time(); X=tips(L,M,[a,b],8,dt,ev); el=time.time()-t0
    tt=np.arange(X.shape[0])/480
    tipA=X[:,0,-1,:]; tipB=X[:,1,-1,:]
    d=np.hypot(*(tipA-tipB).T)
    v=np.hypot(*np.gradient(tipA,1/480,axis=0).T)
    i20=np.argmax(d>0.2)
    # first time tip speed exceeds 3x the max free-fall-ish scale sqrt(2 g 3)
    vf=math.sqrt(2*9.81*3)
    iw=np.argmax(v>2*vf) if (v>2*vf).any() else -1
    logd=np.log10(np.maximum(d,1e-30))
    s=" ".join(f"{logd[int(k*480)]:.1f}" for k in range(0,8))
    print(f"n={n:2d} dt=1/{round(1/dt)} split20={tt[i20]:.2f} vmax(0-8s)={v.max():.1f} at {tt[v.argmax()]:.2f}  first v>2vf {tt[iw] if iw>=0 else -1:.2f}  log10 d @0..7s: {s}  [{el:.0f}s]",flush=True)
