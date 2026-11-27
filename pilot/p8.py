import numpy as np, subprocess, os, math
from p1 import NC, TMP, DEG
for n in [2,5,8,21,34]:
  for d in [1e-1,1e-4,1e-10]:
    P=2; s=np.zeros((P,2*n)); s[:,:n]=120*DEG; s[1,n-1]+=d*DEG; s.tofile(TMP+"g.f64")
    env={**os.environ,"NC_N":str(n),"NC_L":",".join([repr(2/n)]*n)}
    dt=1/38400; ev=round(0.1/dt)
    subprocess.run([NC,"fan",TMP+"g.f64","2","6",repr(dt),str(ev),"-",TMP+"g.d","-","-"],check=True,env=env,capture_output=True)
    D=np.fromfile(TMP+"g.d",dtype=np.float32).reshape(-1,2)[:,1]
    print(f"n={n:2d} d={d:.0e}: "+" ".join(f"{math.log10(max(x,1e-30)):.0f}" for x in D[::2]),flush=True)
