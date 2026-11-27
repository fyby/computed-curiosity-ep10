import numpy as np, subprocess, os, sys, math, time
NC = os.path.expanduser("~/sim-channel/episodes/ep10-more-arms/sim/nchain/nchain")
TMP = os.path.expanduser("~/sim-channel/episodes/ep10-more-arms/sim/pilot/")
DEG = math.pi/180
def run_pairs(lens, masses, starts, deltas, T, dt, arm=-1):
    n = len(lens); P = len(starts)*len(deltas)
    s = np.zeros((P, 2, 2*n))
    i = 0
    for st in starts:
        for d in deltas:
            s[i,0,:n] = st; s[i,1,:n] = st; s[i,1,n+arm if arm<0 else arm] += d*DEG; i += 1
    s.tofile(TMP+"in.f64")
    env = {**os.environ, "NC_N": str(n), "NC_L": ",".join(repr(float(x)) for x in lens), "NC_M": ",".join(repr(float(x)) for x in masses)}
    subprocess.run([NC, "pairs", TMP+"in.f64", str(P), str(T), repr(dt), TMP+"out.f64"], check=True, env=env, capture_output=True)
    return np.fromfile(TMP+"out.f64").reshape(P, 5)
if __name__ == "__main__":
    for n in [1,2,3,4,5,6,7,8,10,12,16,20]:
        L = [2.0/n]*n; M=[1.0]*n
        st = [120*DEG]*n
        r = {}
        for dt in [1/2400, 1/4800]:
            t0=time.time(); o = run_pairs(L, M, [st], [1e-4], 120, dt); r[dt]=(o[0], time.time()-t0)
        print(n, "dt2400:", r[1/2400][0].round(3), "dt4800:", r[1/4800][0].round(3), "%.1fs"%r[1/4800][1], flush=True)
