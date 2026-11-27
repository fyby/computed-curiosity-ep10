import numpy as np, math
from p2 import pairs, DEG
angs=np.arange(110,130.01,1.0)
f=lambda x: np.median(np.where(x<0,99,x))
def test(name,L,M):
    n=len(L); starts=[[a*DEG]*n for a in angs]
    o=pairs(L,M,starts,np.full(n,1e-4*DEG),60,1/9600)
    print(f"{name:28s} hero {o[10,2]:.2f}  median {f(o[:,2]):.2f} [{np.percentile(o[:,2],25):.2f},{np.percentile(o[:,2],75):.2f}]",flush=True)
fib=np.array([1,1,2,3,5,8.]); 
test("equal6",[2/6]*6,[1]*6)
test("fib up (short at pivot)",list(fib/fib.sum()*2),[1]*6)
test("fib down (long at pivot)",list(fib[::-1]/fib.sum()*2),[1]*6)
test("fib up, mass~len",list(fib/fib.sum()*2),list(fib))
test("fib down, mass~len",list(fib[::-1]/fib.sum()*2),list(fib[::-1]))
for k in [3,4,5,7,8]:
    fb=[1,1]
    while len(fb)<k: fb.append(fb[-1]+fb[-2])
    fb=np.array(fb[:k],float)
    test(f"fib{k} up",list(fb/fb.sum()*2),[1]*k); test(f"fib{k} down",list(fb[::-1]/fb.sum()*2),[1]*k); test(f"equal{k}",[2/k]*k,[1]*k)
# dial
print("dial: divergence time (20cm) vs delta, hero start")
ds=10.0**-np.arange(1,15)
for n in [2,3,5,8,16,32]:
    L=[2/n]*n; M=[1]*n
    ts=[]
    for d in ds:
        o=pairs(L,M,[[120*DEG]*n],np.full(n,d*DEG),60,1/9600); ts.append(o[0,2])
    ts=np.array(ts); sl=np.polyfit(np.log10(ds[1:11]),ts[1:11],1)
    print(f"n={n:2d}", " ".join(f"{t:.2f}" for t in ts), f"| s/decade {-sl[0]:.3f} intercept(delta=1deg) {sl[1]:.2f}",flush=True)
