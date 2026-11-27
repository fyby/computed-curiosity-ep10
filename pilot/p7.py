import numpy as np, subprocess, os, time, math
from p1 import NC, TMP, DEG
for n,dt in [(21,1/38400),(21,1/19200),(8,1/9600)]:
    P=400; s=np.zeros((P,2*n)); s[:,:n]=120*DEG; s[:,n-1]+=np.arange(P)*1e-4*DEG/(P-1); s.tofile(TMP+"fan.f64")
    env={**os.environ,"NC_N":str(n),"NC_L":",".join([repr(2/n)]*n)}
    ev=round(1/(dt*60)); t0=time.time()
    subprocess.run([NC,"fan",TMP+"fan.f64",str(P),"5",repr(dt),str(ev),"-","-",TMP+"cr.f64",TMP+"en.f64"],check=True,env=env,capture_output=True)
    el=time.time()-t0; cr=np.fromfile(TMP+"cr.f64").reshape(P,5)[:,2]; en=np.fromfile(TMP+"en.f64")
    print(n,round(1/dt),f"{el:.1f}s for {P} x 5s -> 10000 x 10s ~ {el*25*2/60:.0f} min; split {cr[cr>0].min() if (cr>0).any() else -1:.3f}; maxE err {en.max():.2e} J", flush=True)
