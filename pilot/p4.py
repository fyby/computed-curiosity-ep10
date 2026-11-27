import numpy as np, subprocess, os, math
from p1 import NC, TMP, DEG
fib=np.array([1,1,2,3,5,8.]); L=fib/fib.sum()*2; n=6
s=np.zeros((2,2*n)); s[:,:n]=120*DEG; s[1,:n]+=1e-4*DEG
s.tofile(TMP+"f.f64")
env={**os.environ,"NC_N":"6","NC_L":",".join(map(repr,L)),"NC_M":"1,1,1,1,1,1"}
r=subprocess.run([NC,"tips",TMP+"f.f64","2","5",repr(1/9600),"960",TMP+"f.out"],env=env,capture_output=True,text=True); print(r.stdout,r.stderr)
t=np.fromfile(TMP+"f.out",dtype=np.float32).reshape(-1,2,n,2); print(t[:6,0,-1])
