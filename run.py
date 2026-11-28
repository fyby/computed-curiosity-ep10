#!/usr/bin/env python3
"""EP10 "We Gave 10,000 Pendulums More Arms": does chaos win faster with more arms, and is there a limit?

usage: python run.py [stage ...] [--force]
  validate  V1 n = 2 reproduces EP05 (split 10.09 s), V2 small-swing normal modes vs the linearised eigenproblem (n = 3, 8),
            V3 independent check: scipy DOP853 with separately written equations, V4 step halving   -> results/stages/validate.json
  fans      E1: fans of 10,000 (n = 1, 2, 3, 5, 8, 13, 21; 2,000 for n = 34; Fibonacci 6 both orders; equal 6), released
            from rest as a straight chain at 120 deg, lowest arm spread over 0.0001 deg; angles at 60 fps for the film,
            time to chaos, spread curve, energy error, determinism rerun                             -> results/stages/fans.json
  sweep     E2: time to chaos for n = 1 ... 34 at 41 release angles 100 ... 140 deg (pairs 0.0001 deg apart); step halving;
            whole-chain variant                                                                        -> results/stages/sweep.json
  dial      E3: pairs differing by 1e-1 ... 1e-13 deg, n = 2, 3, 5, 8, 13, 21, 34, at the 41 release angles:
            seconds bought per factor 10 of precision                                                  -> results/stages/dial.json
  fib       E4: Fibonacci arm lengths (n = 3 ... 8, both orders) vs equal arms, 41 release angles; masses ~ length variant
                                                                                                       -> results/stages/fib.json
  lyap      E5: largest Lyapunov exponent (Benettin) at the hero start and 10 release angles, n = 2 ... 34  -> results/stages/lyap.json
  whip      E6: tip speed of the hero pendulum vs time, n = 2 ... 34                                   -> results/stages/whip.json
  results   RESULTS.json, RESULTS.md, run_meta.json
  all       everything above, in order (finished stages are skipped; --force recomputes)
Model: n equal point masses on n massless rods of equal length 2 m / n (total reach 2 m), g = 9.81 m/s^2, frictionless.
Set GIT_COMMIT=<sha> outside a git checkout."""
import json, math, os, sys, time, platform, hashlib, subprocess, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RES = pathlib.Path(os.environ.get("NC_RESULTS", HERE / "results"))
ST, CACHE, FILM = RES / "stages", RES / "cache", RES / "film"
for d in (ST, CACHE, FILM):
    d.mkdir(parents=True, exist_ok=True)
NC = HERE / "nchain" / "nchain"
FORCE = "--force" in sys.argv
ONLY = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")][0].split(",") if any(a.startswith("--only=") for a in sys.argv) else []
DEG = math.pi / 180
G = 9.81
REACH = 2.0
HERO_DEG = 120.0
SPREAD = 1e-4
N_FAN = 10_000
SPLIT_M = 0.20
FPS = 60
THR = [0.01, 0.1, 0.2, 0.5, 1.0]
I20 = THR.index(SPLIT_M)
ANGLES = np.round(np.arange(100.0, 140.0001, 1.0), 6)
DT_PAIR = 1 / 38400
DT_CHECK = 1 / 76800
FIB = [1, 1, 2, 3, 5, 8, 13, 21]
ROUNDS = [1, 2, 3, 5, 8, 13, 21, 34]
SWEEP_N = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16, 21, 24, 34]
DIAL_N = [2, 3, 5, 8, 13, 21, 34]
DIAL_D = [10.0 ** -k for k in range(1, 14)]
EP05_SPLIT = 10.092668632640358
N1_SAY_T = 40.0


def dump(path, obj):
    path = pathlib.Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float)); os.replace(tmp, path)


def load(path):
    return json.loads(pathlib.Path(path).read_text())


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def done(name):
    return (ST / f"{name}.json").exists() and not FORCE


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build():
    if not NC.exists() or NC.stat().st_mtime < (HERE / "nchain/nchain.c").stat().st_mtime:
        subprocess.run(["clang", "-O3", "-fblocks", "-o", str(NC), str(HERE / "nchain/nchain.c"), "-lm"], check=True)


def chain_env(lens, masses):
    return {**os.environ, "NC_STOP": str(I20 + 1), "NC_N": str(len(lens)), "NC_L": ",".join(repr(float(x)) for x in lens),
            "NC_M": ",".join(repr(float(x)) for x in masses), "NC_G": repr(G)}


def nc(lens, masses, *args):
    build(); t0 = time.time()
    subprocess.run([str(NC), *map(str, args)], check=True, capture_output=True, env=chain_env(lens, masses))
    return time.time() - t0


def equal(n):
    return [REACH / n] * n, [1.0] * n


def fibchain(n, order="down", mass="equal"):
    f = np.array(FIB[:n], float)
    if order == "down":
        f = f[::-1]
    lens = list(f / f.sum() * REACH)
    masses = list(f) if mass == "length" else [1.0] * n
    return lens, masses


def dt_fan(lens):
    return 1 / 9600 if min(lens) >= 0.25 - 1e-9 else 1 / 19200


def straight(n, deg):
    s = np.zeros(2 * n); s[:n] = deg * DEG; return s


def pairs(lens, masses, starts, perts, T, dt, tag="p"):
    """first time the tips of each (start, start + pert) pair are THR apart; returns [P][5] (-1 = never within T)"""
    n = len(lens); P = len(starts)
    s = np.zeros((P, 2, 2 * n))
    for i, (a, p) in enumerate(zip(starts, perts)):
        s[i, 0] = a; s[i, 1] = a; s[i, 1, :n] += p
    fi, fo = CACHE / f"{tag}_in.f64", CACHE / f"{tag}_out.f64"
    s.tofile(fi); nc(lens, masses, "pairs", fi, P, T, repr(dt), fo)
    out = np.fromfile(fo).reshape(P, 5); fi.unlink(); fo.unlink(); return out


def last_arm(n, d):
    p = np.zeros(n); p[-1] = d * DEG; return p


def stats(x):
    """median and quartiles of times to chaos; 'never' (-1) counts as +inf"""
    y = np.where(np.asarray(x) < 0, np.inf, np.asarray(x)); never = int(np.sum(~np.isfinite(y)))
    if never == len(y):
        return dict(median=None, q25=None, q75=None, never=never, n=int(len(y)))
    q = np.percentile(y, [25, 50, 75])
    return dict(median=float(q[1]), q25=float(q[0]), q75=float(q[2]), never=never, n=int(len(y)))


# ------------------------------------------------------------------------------------------------ E1 fans
def fan_specs():
    sp = {}
    for n, T in zip(ROUNDS, [60, 20, 14, 12, 12, 10, 10, 8]):
        sp[f"n{n}"] = dict(n=n, kind="equal", T=T, P=N_FAN if n < 34 else 2000)
    sp["eq6"] = dict(n=6, kind="equal", T=12, P=N_FAN)
    sp["fib6d"] = dict(n=6, kind="fib_down", T=12, P=N_FAN)
    sp["fib6u"] = dict(n=6, kind="fib_up", T=12, P=N_FAN)
    return sp


def chain_of(spec):
    if spec["kind"] == "equal":
        return equal(spec["n"])
    return fibchain(spec["n"], "down" if spec["kind"] == "fib_down" else "up")


def run_fan(name, spec, out_ang=True, suffix=""):
    lens, masses = chain_of(spec); n, P, T = spec["n"], spec["P"], spec["T"]; dt = spec.get("dt") or dt_fan(lens); every = round(1 / (dt * FPS))
    s = np.zeros((P, 2 * n)); s[:, :n] = HERO_DEG * DEG
    s[:, n - 1] += np.arange(P) * (SPREAD * DEG / (P - 1))
    fi = CACHE / f"fan_{name}{suffix}.f64"; s.tofile(fi)
    ang = FILM / f"fan_{name}{suffix}.u16" if out_ang else "-"
    dist, cross, en = CACHE / f"fan_{name}{suffix}_dist.f32", CACHE / f"fan_{name}{suffix}_cross.f64", CACHE / f"fan_{name}{suffix}_en.f64"
    el = nc(lens, masses, "fan", fi, P, T, repr(dt), every, ang, dist, cross, en)
    D = np.fromfile(dist, dtype=np.float32).reshape(-1, P); C = np.fromfile(cross).reshape(P, 5); E = np.fromfile(en)
    spread = D.max(axis=1)
    c20 = C[:, I20]; split = float(c20[c20 >= 0].min()) if (c20 >= 0).any() else None
    c1 = C[:, 0]; t1cm = float(c1[c1 >= 0].min()) if (c1 >= 0).any() else None
    E0 = G * sum(sum(masses[k:]) * lens[k] * (1 - math.cos(HERO_DEG * DEG)) for k in range(n))
    # share of the fan whose tip is more than 20 cm from pendulum 0's, per second
    share = [float((D[min(len(D) - 1, round(t * FPS))] > SPLIT_M).mean()) for t in range(0, int(T) + 1)]
    res = dict(n=n, kind=spec["kind"], P=P, T=T, dt=dt, every=every, frames=int(D.shape[0]), lens=lens, masses=masses,
               split_t=split, pass_1cm_t=t1cm, spread_m=[float(x) for x in spread], share_gt20=share,
               E0_J=E0, energy_err_max_J=float(E.max()), energy_err_rel=float(E.max() / E0), seconds=el)
    if out_ang:
        res["ang_file"] = ang.name; res["ang_sha256"] = sha(ang); res["ang_bytes"] = ang.stat().st_size
    for f in (fi, dist, cross, en):
        f.unlink()
    return res


def stage_fans():
    if done("fans"): return
    out = load(ST / "fans.json") if (ST / "fans.json").exists() and not FORCE else {}
    for name, spec in fan_specs().items():
        if name in out and "ang_sha256" in out[name]: continue
        log("fan", name, spec); out[name] = run_fan(name, spec); log(" split", out[name]["split_t"], f"{out[name]['seconds']:.0f}s")
        dump(ST / "fans_partial.json", out)
    # determinism: n = 3 fan rerun must be bit-identical
    spec = fan_specs()["n3"]; r2 = run_fan("n3", spec, suffix="_rerun")
    out["determinism"] = dict(fan="n3", sha_a=out["n3"]["ang_sha256"], sha_b=r2["ang_sha256"], identical=out["n3"]["ang_sha256"] == r2["ang_sha256"])
    (FILM / "fan_n3_rerun.u16").unlink()
    dump(ST / "fans.json", out); (ST / "fans_partial.json").unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ E1b film mini-fans
MINI = dict(
    grid8=dict(n=8, T=10, per=64, groups=[dict(deg=float(a), delta=SPREAD) for a in ANGLES]),
    # FACTCHECK r1 B1 / r2 B2: the precision rows stop at 1e-10 deg (64-bit floor below ~1e-11 deg) and run at dt = 1/38400 s,
    # with a dt/2 check of every group's split time (minifans.<name>.groups[k].split_t_check)
    dial2=dict(n=2, T=22, per=400, dt=1 / 38400, check=True, groups=[dict(deg=HERO_DEG, delta=d) for d in (1e-1, 1e-4, 1e-7, 1e-10)]),
    dial21=dict(n=21, T=7, per=400, dt=1 / 38400, check=True, groups=[dict(deg=HERO_DEG, delta=d) for d in (1e-1, 1e-4, 1e-7, 1e-10)]),
)


def stage_minifans():
    """small fans for the film: each group = `per` chains from one release angle, lowest arm spread over `delta`; stored together
    as film/mini_<name>.u16 [frames][groups * per][n]; split per group as in E1 (tip 20 cm from the group's first chain)"""
    if done("minifans") and not ONLY: return
    out = load(ST / "minifans.json") if (ST / "minifans.json").exists() else {}
    for name, m in MINI.items():
        if ONLY and name not in ONLY: continue
        n, T, per = m["n"], m["T"], m["per"]; lens, masses = equal(n); dt = m.get("dt", dt_fan(lens)); every = round(1 / (dt * FPS))
        parts, gres = [], []
        for gi, g in enumerate(m["groups"]):
            s = np.zeros((per, 2 * n)); s[:, :n] = g["deg"] * DEG; s[:, n - 1] += np.arange(per) * (g["delta"] * DEG / (per - 1))
            fi, fa, fc = CACHE / "mf_in.f64", CACHE / "mf.u16", CACHE / "mf_cross.f64"; s.tofile(fi)
            nc(lens, masses, "fan", fi, per, T, repr(dt), every, fa, "-", fc, "-")
            A = np.fromfile(fa, dtype=np.uint16).reshape(-1, per, n); C = np.fromfile(fc).reshape(per, 5)[:, I20]
            gr = dict(deg=g["deg"], delta=g["delta"], split_t=float(C[C >= 0].min()) if (C >= 0).any() else None)
            if m.get("check"):
                nc(lens, masses, "fan", fi, per, T, repr(dt / 2), every * 2, "-", "-", fc, "-")
                C2 = np.fromfile(fc).reshape(per, 5)[:, I20]; gr["split_t_check"] = float(C2[C2 >= 0].min()) if (C2 >= 0).any() else None; gr["dt_check"] = dt / 2
            parts.append(A); gres.append(gr)
            for f in (fi, fa, fc): f.unlink(missing_ok=True)
        A = np.concatenate(parts, axis=1); f = FILM / f"mini_{name}.u16"; A.tofile(f)
        out[name] = dict(n=n, T=T, per=per, dt=dt, check=bool(m.get("check")), frames=int(A.shape[0]), P=int(A.shape[1]), groups=gres, ang_file=f.name, ang_sha256=sha(f), ang_bytes=f.stat().st_size)
        log("minifans", name, [g["split_t"] for g in gres][:6])
    dump(ST / "minifans.json", out)


# ------------------------------------------------------------------------------------------------ E2 sweep
def stage_sweep():
    if done("sweep"): return
    out = {}
    for n in SWEEP_N:
        lens, masses = equal(n); starts = [straight(n, a) for a in ANGLES]
        r = pairs(lens, masses, starts, [last_arm(n, SPREAD)] * len(starts), 60, DT_PAIR)[:, I20]
        rc = pairs(lens, masses, starts, [last_arm(n, SPREAD)] * len(starts), 60, DT_CHECK)[:, I20]
        ra = pairs(lens, masses, starts, [np.full(n, SPREAD * DEG)] * len(starts), 60, DT_PAIR)[:, I20]
        hero = int(np.where(ANGLES == HERO_DEG)[0][0])
        out[f"n{n}"] = dict(n=n, t=[float(x) for x in r], t_check=[float(x) for x in rc], t_whole=[float(x) for x in ra],
                            hero=float(r[hero]), hero_check=float(rc[hero]), stats=stats(r), stats_check=stats(rc), stats_whole=stats(ra),
                            dt_abs_diff_median=float(np.median(np.abs(r - rc))), dt_abs_diff_max=float(np.max(np.abs(r - rc))))
        log("sweep", n, out[f"n{n}"]["stats"], "check", out[f"n{n}"]["stats_check"]["median"])
        dump(ST / "sweep_partial.json", out)
    out["angles_deg"] = [float(a) for a in ANGLES]; out["dt"] = DT_PAIR; out["dt_check"] = DT_CHECK
    dump(ST / "sweep.json", out); (ST / "sweep_partial.json").unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ E3 dial
def stage_dial():
    if done("dial"): return
    out = load(ST / "dial_partial.json") if (ST / "dial_partial.json").exists() else {}
    for n in DIAL_N:
        if f"n{n}" in out: continue
        lens, masses = equal(n); starts, perts = [], []
        for a in ANGLES:
            for d in DIAL_D:
                starts.append(straight(n, a)); perts.append(last_arm(n, d))
        r = pairs(lens, masses, starts, perts, 60, DT_PAIR)[:, I20].reshape(len(ANGLES), len(DIAL_D))
        y = np.where(r < 0, np.nan, r); med = np.nanmedian(y, axis=0)
        x = np.log10(DIAL_D)
        sel = slice(0, 12)
        slope_med = float(-np.polyfit(x[sel], med[sel], 1)[0])
        per = []
        for i in range(len(ANGLES)):
            ok = np.isfinite(y[i, sel])
            if ok.sum() >= 8: per.append(float(-np.polyfit(x[sel][ok], y[i, sel][ok], 1)[0]))
        hero = int(np.where(ANGLES == HERO_DEG)[0][0])
        out[f"n{n}"] = dict(n=n, deltas_deg=DIAL_D, median_t=[float(v) for v in med], hero_t=[float(v) for v in r[hero]],
                            s_per_decade_median_curve=slope_med, s_per_decade_per_start=stats(per),
                            gain_1e1_to_1e12=float(med[11] - med[0]), never=int(np.sum(r < 0)))
        log("dial", n, f"s/decade {slope_med:.3f}", "gain", out[f"n{n}"]["gain_1e1_to_1e12"])
        dump(ST / "dial_partial.json", out)
    dump(ST / "dial.json", out); (ST / "dial_partial.json").unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ E4 Fibonacci
def stage_fib():
    if done("fib"): return
    out = {}
    for n in range(3, 9):
        for nm, (lens, masses) in {f"eq{n}": equal(n), f"fib{n}d": fibchain(n, "down"), f"fib{n}u": fibchain(n, "up"),
                                   f"fib{n}d_m": fibchain(n, "down", "length"), f"fib{n}u_m": fibchain(n, "up", "length")}.items():
            starts = [straight(n, a) for a in ANGLES]
            r = pairs(lens, masses, starts, [last_arm(n, SPREAD)] * len(starts), 60, DT_PAIR)[:, I20]
            hero = int(np.where(ANGLES == HERO_DEG)[0][0])
            out[nm] = dict(n=n, lens=lens, masses=masses, t=[float(x) for x in r], hero=float(r[hero]), stats=stats(r))
            log("fib", nm, out[nm]["stats"]["median"])
        dump(ST / "fib_partial.json", out)
    dump(ST / "fib.json", out); (ST / "fib_partial.json").unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ E5 Lyapunov
def stage_lyap():
    if done("lyap"): return
    out = {}
    angs = [100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140]
    for n in [2, 3, 5, 8, 13, 21, 34]:
        lens, masses = equal(n); dt = 1 / 9600 if n <= 8 else DT_PAIR
        s = np.array([straight(n, a) for a in angs]); fi, fo = CACHE / "ly_in.f64", CACHE / "ly_out.f64"; s.tofile(fi)
        el = nc(lens, masses, "lyap", fi, len(angs), 60, repr(dt), "1e-9", "0.05", fo)
        L = np.fromfile(fo).reshape(len(angs), 3)
        out[f"n{n}"] = dict(n=n, angles=angs, lam=[float(x) for x in L[:, 0]], lam_half=[float(x) for x in L[:, 1]],
                            hero=float(L[angs.index(120), 0]), median=float(np.median(L[:, 0])), dt=dt, T=60, seconds=el)
        log("lyap", n, out[f"n{n}"]["median"], f"{el:.0f}s"); fi.unlink(); fo.unlink()
        dump(ST / "lyap_partial.json", out)
    dump(ST / "lyap.json", out); (ST / "lyap_partial.json").unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ E6 whip
def stage_whip():
    if done("whip"): return
    out = {}
    for n in [2, 3, 5, 8, 13, 21, 34]:
        lens, masses = equal(n); dt = 1 / 9600 if n <= 8 else DT_PAIR; every = round(1 / (dt * 480))
        s = straight(n, HERO_DEG)[None]; fi, fo = CACHE / "wh_in.f64", CACHE / "wh_out.f64"; s.tofile(fi)
        nc(lens, masses, "tips", fi, 1, 6, repr(dt), every, fo)
        X = np.fromfile(fo, dtype=np.float32).reshape(-1, n, 2).astype(float); tip = X[:, -1, :]
        v = np.hypot(*np.gradient(tip, 1 / 480, axis=0).T)
        vmax_free = math.sqrt(2 * G * (REACH + REACH * math.cos((180 - HERO_DEG) * DEG)))
        out[f"n{n}"] = dict(n=n, tip_speed_max=float(v.max()), t_at_max=float(v.argmax() / 480),
                            tip_speed_10hz=[float(x) for x in v[::48]], fall_speed_ref=vmax_free)
        log("whip", n, out[f"n{n}"]["tip_speed_max"], out[f"n{n}"]["t_at_max"]); fi.unlink(); fo.unlink()
    out["note"] = "fall_speed_ref = sqrt(2 g h) for a drop from the release height of the tip to the lowest point (3 m)"
    dump(ST / "whip.json", out)


# ------------------------------------------------------------------------------------------------ E7 burst
def stage_burst():
    """distance between the two tips of a hero pair (lowest arm offset by delta) every 0.01 s, first 8 s: when does growth start,
    and how much happens in the fastest 0.2 s"""
    if done("burst"): return
    out = {}
    for n in [2, 3, 5, 8, 13, 21, 34]:
        lens, masses = equal(n)
        for d in (1e-1, 1e-4, 1e-10):
            s = np.zeros((2, 2 * n)); s[:, :n] = HERO_DEG * DEG; s[1, n - 1] += d * DEG
            fi, fo = CACHE / "bu_in.f64", CACHE / "bu_d.f32"; s.tofile(fi)
            every = round(0.01 / DT_PAIR)
            nc(lens, masses, "fan", fi, 2, 8, repr(DT_PAIR), every, "-", fo, "-", "-")
            x = np.fromfile(fo, dtype=np.float32).reshape(-1, 2)[:, 1].astype(float); fi.unlink(); fo.unlink()
            lg = np.log10(np.maximum(x, 1e-30)); d0 = lg[0]
            onset = next((i * 0.01 for i in range(len(lg)) if lg[i] > d0 + 1), None)
            w = 20; gains = lg[w:] - lg[:-w]; k = int(np.argmax(gains))
            out[f"n{n}_d{d:.0e}"] = dict(n=n, delta_deg=d, log10_m=[float(v) for v in lg], onset_10x_s=onset,
                                         max_decades_in_0p2s=float(gains[k]), max_window_start_s=k * 0.01,
                                         decades_first_2s=float(lg[200] - d0))
            log("burst", n, d, onset, f"{gains[k]:.1f} dec at {k * 0.01:.2f}")
    dump(ST / "burst.json", out)


# ------------------------------------------------------------------------------------------------ validation
def rhs_numpy(lens, masses):
    """independent right-hand side: Lagrange equations built from the joint positions' Jacobian (not the closed form in nchain.c)"""
    l = np.array(lens); m = np.array(masses); n = len(l)
    def f(t, y):
        th, w = y[:n], y[n:]
        # position of mass k = sum_{j<=k} l_j (sin th_j, -cos th_j); Jacobian J_k[:, j] = l_j (cos th_j, sin th_j) for j <= k
        Mm = np.zeros((n, n)); b = np.zeros(n)
        cth, sth = np.cos(th), np.sin(th)
        for k in range(n):
            Jx = np.where(np.arange(n) <= k, l * cth, 0.0); Jy = np.where(np.arange(n) <= k, l * sth, 0.0)
            # dJ/dt * w: d/dt (l_j cos th_j) = -l_j sin th_j w_j ; d/dt (l_j sin th_j) = l_j cos th_j w_j
            ax = np.sum(np.where(np.arange(n) <= k, -l * sth * w * w, 0.0)); ay = np.sum(np.where(np.arange(n) <= k, l * cth * w * w, 0.0))
            Mm += m[k] * (np.outer(Jx, Jx) + np.outer(Jy, Jy))
            b -= m[k] * (Jx * ax + Jy * ay) + m[k] * G * Jy
        return np.concatenate([w, np.linalg.solve(Mm, b)])
    return f


def stage_validate():
    if done("validate"): return
    from scipy.integrate import solve_ivp
    out = {}
    # V1: n = 2 equal arms 1 m = EP05; pair 0.0001 deg on the lower arm (EP05 fan split was 10.0927 s, first vs any of 10,000)
    lens, masses = equal(2)
    r = pairs(lens, masses, [straight(2, HERO_DEG)], [last_arm(2, SPREAD)], 30, 1 / 2400)[0]
    out["V1_ep05"] = dict(pair_split_t=float(r[I20]), ep05_fan_split_t=EP05_SPLIT, note="EP05: dp.c, dt 1/2400; ours: nchain.c, same dt, extreme pair")
    log("V1", out["V1_ep05"])
    # V2: normal modes, 1 deg release along each linear mode, FFT vs generalized eigenproblem K v = w^2 M v
    out["V2_modes"] = {}
    for n in (3, 8):
        lens, masses = equal(n); l = np.array(lens); m = np.array(masses)
        mu = np.array([[m[max(i, j):].sum() for j in range(n)] for i in range(n)])
        M0 = mu * np.outer(l, l); K0 = np.diag(G * np.diag(mu) * l)
        w2, V = np.linalg.eig(np.linalg.solve(M0, K0)); o = np.argsort(w2.real); w2 = w2.real[o]; V = V.real[:, o]
        meas = []
        for k in range(n):
            v = V[:, k] / np.max(np.abs(V[:, k])) * 0.5 * DEG
            s = np.zeros((1, 2 * n)); s[0, :n] = v; fi, fo = CACHE / "m_in.f64", CACHE / "m_out.f64"; s.tofile(fi)
            T = 400.0; dt = 1 / 9600; every = 24
            nc(lens, masses, "tips", fi, 1, T, repr(dt), every, fo)
            X = np.fromfile(fo, dtype=np.float32).reshape(-1, n, 2)[:, 0, 0].astype(float)   # x of the first mass
            F = np.abs(np.fft.rfft((X - X.mean()) * np.hanning(len(X)), 8 * len(X))); fr = np.fft.rfftfreq(8 * len(X), every * dt)
            meas.append(float(2 * np.pi * fr[np.argmax(F)])); fi.unlink(); fo.unlink()
        an = np.sqrt(w2)
        out["V2_modes"][f"n{n}"] = dict(omega_eig=[float(x) for x in an], omega_sim=meas, rel_err_max=float(np.max(np.abs(np.array(meas) - an) / an)),
                                        omega2_l_over_g=[float(x) for x in w2 * l[0] / G])
        log("V2", n, out["V2_modes"][f"n{n}"]["rel_err_max"])
    # V3: scipy DOP853 with the independent right-hand side, hero pair, n = 3 and 8: split time and 1 mm agreement time
    out["V3_dop853"] = {}
    for n in (3, 8):
        lens, masses = equal(n); f = rhs_numpy(lens, masses)
        a = straight(n, HERO_DEG); b = a.copy(); b[n - 1] += SPREAD * DEG
        tt = np.arange(0, 15, 1 / 2400)
        sa = solve_ivp(f, (0, 15), a, method="DOP853", t_eval=tt, rtol=1e-12, atol=1e-12)
        sb = solve_ivp(f, (0, 15), b, method="DOP853", t_eval=tt, rtol=1e-12, atol=1e-12)
        l = np.array(lens)
        def tipxy(S): return np.array([np.sum(l[:, None] * np.sin(S.y[:n]), 0), -np.sum(l[:, None] * np.cos(S.y[:n]), 0)])
        ta, tb = tipxy(sa), tipxy(sb); d = np.hypot(*(ta - tb))
        split = float(tt[np.argmax(d > SPLIT_M)]) if (d > SPLIT_M).any() else None
        # our RK4 hero trajectory (tips every 1/2400 s) vs DOP853: first time the tips differ by 1 mm
        s = a[None]; fi, fo = CACHE / "v3_in.f64", CACHE / "v3_out.f64"; s.tofile(fi); dt = 1 / 9600
        nc(lens, masses, "tips", fi, 1, 15, repr(dt), 4, fo)
        X = np.fromfile(fo, dtype=np.float32).reshape(-1, n, 2)[:, -1, :].astype(float).T
        m_ = min(X.shape[1], ta.shape[1]); dd = np.hypot(*(X[:, :m_] - ta[:, :m_]))
        agree = float(tt[np.argmax(dd > 1e-3)]) if (dd > 1e-3).any() else 15.0
        rk = pairs(lens, masses, [a], [last_arm(n, SPREAD)], 30, DT_PAIR)[0, I20]
        out["V3_dop853"][f"n{n}"] = dict(split_dop853=split, split_rk4=float(rk), rk4_vs_dop853_1mm_until_s=agree)
        fi.unlink(); fo.unlink(); log("V3", n, out["V3_dop853"][f"n{n}"])
    dump(ST / "validate.json", out)


# ------------------------------------------------------------------------------------------------ results
def P(v, src, unit=""):
    return dict(value=v, source=src, unit=unit)


def stage_results():
    fans, sw, dial, fib, ly, wh, va = (load(ST / f"{k}.json") for k in ("fans", "sweep", "dial", "fib", "lyap", "whip", "validate"))
    sw = {k: v for k, v in sw.items()}
    ph = {}
    ph["N_FAN"] = P(N_FAN, "fans.n2.P"); ph["N_FAN_34"] = P(fans["n34"]["P"], "fans.n34.P")
    if (ST / "bonus55.json").exists():
        b5 = load(ST / "bonus55.json")
        if "fan_check" in b5:
            ph["CHAOS_T_55"] = P(b5["fan"]["split_t"], "bonus55.fan.split_t", "s"); ph["CHAOS_T_55_CHECK"] = P(b5["fan_check"]["split_t"], "bonus55.fan_check.split_t (dt/2)", "s")
            ph["N_FAN_55"] = P(b5["fan"]["P"], "bonus55.fan.P"); ph["MED_T_55"] = P(b5["sweep"]["stats"]["median"], "bonus55.sweep.stats.median", "s")
            ph["Q25_T_55"] = P(b5["sweep"]["stats"]["q25"], "bonus55.sweep.stats.q25", "s"); ph["Q75_T_55"] = P(b5["sweep"]["stats"]["q75"], "bonus55.sweep.stats.q75", "s")
            ph["MED_T_55_CHECK"] = P(b5["sweep"]["stats_check"]["median"], "bonus55.sweep.stats_check.median (dt/2)", "s")
    ph["SPREAD_DEG"] = P(SPREAD, "run.py SPREAD", "deg"); ph["RELEASE_DEG"] = P(HERO_DEG, "run.py HERO_DEG", "deg")
    ph["REACH_M"] = P(REACH, "run.py REACH", "m"); ph["SPLIT_CM"] = P(100 * SPLIT_M, "run.py SPLIT_M", "cm")
    for n in ROUNDS:
        f = fans[f"n{n}"]
        ph[f"CHAOS_T_{n}"] = P(f["split_t"], f"fans.n{n}.split_t", "s")
        ph[f"MED_T_{n}"] = P(sw[f"n{n}"]["stats"]["median"], f"sweep.n{n}.stats.median", "s")
        ph[f"Q25_T_{n}"] = P(sw[f"n{n}"]["stats"]["q25"], f"sweep.n{n}.stats.q25", "s")
        ph[f"Q75_T_{n}"] = P(sw[f"n{n}"]["stats"]["q75"], f"sweep.n{n}.stats.q75", "s")
    ph["FAN1_T"] = P(N1_SAY_T, "run.py N1_SAY_T (the 1-arm fan is shown and quoted up to this time)", "s")
    ph["FAN1_SPREAD_MM"] = P(1000 * max(fans["n1"]["spread_m"][:round(N1_SAY_T * FPS) + 1]), "fans.n1.spread_m max over the first N1_SAY_T s", "mm")
    for k in ("eq6", "fib6d", "fib6u"):
        ph[f"CHAOS_T_{k.upper()}"] = P(fans[k]["split_t"], f"fans.{k}.split_t", "s")
    for k in ("eq6", "fib6d", "fib6u", "fib6d_m", "fib6u_m", "eq7", "fib7d", "eq8", "fib8d"):
        ph[f"MED_T_{k.upper()}"] = P(fib[k]["stats"]["median"], f"fib.{k}.stats.median", "s")
    # how many equal arms match the Fibonacci 6 median (first n whose sweep median is at or below it)
    for k in ("fib6d", "fib6u"):
        m = fib[k]["stats"]["median"]; eq = [n for n in SWEEP_N if sw[f"n{n}"]["stats"]["median"] <= m]
        ph[f"{k.upper()}_LIKE_N"] = P(eq[0] if eq else None, f"first n in sweep with median <= fib.{k} median")
    for n in DIAL_N:
        ph[f"SPD_{n}"] = P(dial[f"n{n}"]["s_per_decade_median_curve"], f"dial.n{n}.s_per_decade_median_curve", "s")
        ph[f"GAIN11_{n}"] = P(dial[f"n{n}"]["gain_1e1_to_1e12"], f"dial.n{n}.gain_1e1_to_1e12", "s")
        ph[f"GAIN12_{n}"] = P(dial[f"n{n}"]["median_t"][12] - dial[f"n{n}"]["median_t"][0], f"dial.n{n}.median_t[12] - median_t[0] (0.1 deg -> 1e-13 deg)", "s")
        ph[f"DIAL_T13_{n}"] = P(dial[f"n{n}"]["median_t"][12], f"dial.n{n}.median_t[12] (delta 1e-13 deg)", "s")
        ph[f"DIAL_T01_{n}"] = P(dial[f"n{n}"]["median_t"][0], f"dial.n{n}.median_t[0] (delta 0.1 deg)", "s")
        ph[f"LAMBDA_{n}"] = P(ly[f"n{n}"]["median"], f"lyap.n{n}.median", "1/s")
        ph[f"TIPV_{n}"] = P(wh[f"n{n}"]["tip_speed_max"], f"whip.n{n}.tip_speed_max", "m/s")
    bu = load(ST / "burst.json")
    for n in (2, 8, 21, 34):
        b = bu[f"n{n}_d1e-04"]
        ph[f"BURST_DEC_{n}"] = P(b["max_decades_in_0p2s"], f"burst.n{n}_d1e-04.max_decades_in_0p2s", "decades")
        ph[f"BURST_AT_{n}"] = P(b["max_window_start_s"], f"burst.n{n}_d1e-04.max_window_start_s", "s")
        ph[f"BURST_FREE_{n}"] = P(b["decades_first_2s"], f"burst.n{n}_d1e-04.decades_first_2s", "decades")
        ph[f"ONSET_{n}"] = P(b["onset_10x_s"], f"burst.n{n}_d1e-04.onset_10x_s", "s")
    ph["ONSET_MIN_BIG"] = P(min(bu[f"n{n}_d{d:.0e}"]["onset_10x_s"] for n in (13, 21, 34) for d in (1e-1, 1e-4, 1e-10)), "min burst onset (10x growth), n >= 13, all deltas", "s")
    walls = []
    for lf in sorted(HERE.glob("run_all*.log")):
        for ln in lf.read_text().splitlines():
            if " done " in ln and ln.split()[1] == "stage" and ln.split()[2] != "results":
                walls.append(float(ln.split()[-1].rstrip("s")))
    ph["WALL_MIN"] = P(sum(walls) / 60, "sum of 'stage ... done' times in run_all*.log", "min")
    chains = sum(f["P"] for k, f in fans.items() if isinstance(f, dict) and "P" in f) + sum(2 * 3 * 41 for n in SWEEP_N) + 2 * 41 * 13 * len(DIAL_N) + 2 * 41 * len(fib)
    ph["CHAINS_TOTAL"] = P(chains, "fans + 2 x pairs of sweep (3 runs), dial and fib", "")
    if (ST / "roundcheck.json").exists():
        rc = load(ST / "roundcheck.json")
        for k, v in rc.items():
            ph[f"PAIR_T_{v['n']}"] = P(v["pair_t"], f"roundcheck.{k}.pair_t", "s"); ph[f"PAIR_T_{v['n']}_HALF"] = P(v["pair_t_half"], f"roundcheck.{k}.pair_t_half", "s")
        ph["PAIR_DT_DIFF_MAX"] = P(max(v["diff"] for v in rc.values()), "max |pair_t - pair_t_half|, n = 8, 13, 21, 34", "s")
    if "CHAOS_T_55" in ph:
        bw = [float(ln.split()[-1].rstrip("s")) for ln in (HERE / "bonus55.log").read_text().splitlines() if " done " in ln and ln.split()[1] == "stage"]
        b5 = load(ST / "bonus55.json")
        bc = 2 * 2 * 41 + b5["fan"]["P"] * 2
        ph["BONUS_CHAINS"] = P(bc, "bonus55: 2 x 41 pairs (2 steps) + fan + dt/2 fan", ""); ph["BONUS_MIN"] = P(sum(bw) / 60, "stage bonus55 done time in bonus55.log", "min")
        ph["CHAINS_TOTAL_ALL"] = P(chains + bc, "CHAINS_TOTAL + BONUS_CHAINS", ""); ph["WALL_MIN_ALL"] = P(sum(walls) / 60 + sum(bw) / 60, "WALL_MIN + BONUS_MIN", "min")
    mf = load(ST / "minifans.json")
    for k, nm in (("dial2", "ROW2"), ("dial21", "ROW21")):
        g = mf[k]["groups"]
        ph[f"{nm}_T01"] = P(g[0]["split_t"], f"minifans.{k}.groups[0].split_t (hero start, spread 0.1 deg)", "s")
    for k, nm in (("dial2", "ROW2"), ("dial21", "ROW21")):
        g = [x for x in mf[k]["groups"] if abs(x["delta"] - 1e-10) < 1e-16][0]
        assert g.get("split_t_check") is not None and abs(g["split_t_check"] - g["split_t"]) < 0.05, ("precision row not converged in dt", k, g)
        ph[f"{nm}_T10"] = P(g["split_t"], f"minifans.{k} group delta 1e-10 deg split_t (hero start)", "s")
    # FACTCHECK B1: the dial is trusted down to 1e-10 deg only (below ~1e-11 deg the split times depend on dt: 64-bit floor);
    # seconds per factor 10 = least-squares slope of the median over 1e-1 ... 1e-10 deg
    xs = np.log10(DIAL_D[:10])
    for n in DIAL_N:
        med = np.array(dial[f"n{n}"]["median_t"][:10])
        ph[f"SPD_{n}"] = P(float(-np.polyfit(xs, med, 1)[0]), f"slope of dial.n{n}.median_t over 1e-1..1e-10 deg", "s")
        ph[f"GAIN9_{n}"] = P(float(med[9] - med[0]), f"dial.n{n}.median_t[9] - [0] (0.1 deg -> 1e-10 deg)", "s")
        ph[f"DIAL_T10_{n}"] = P(float(med[9]), f"dial.n{n}.median_t[9] (1e-10 deg)", "s")
    dps = 1 / ph["SPD_21"]["value"]
    ph["DECADES_PER_S_21"] = P(dps, "1 / SPD_21: factors of 10 of precision per extra second, 21 arms (extrapolated at the measured rate)", "")
    ph["DECADES_PER_S_21_WORDS"] = P({9: "billions of", 10: "tens of billions of", 11: "hundreds of billions of", 12: "trillions of"}[int(math.floor(dps))], "10^floor(DECADES_PER_S_21) in words", "")
    def e_rel(lens, masses):
        Mt, L = sum(masses), sum(lens)
        return sum(sum(masses[k:]) * lens[k] * (1 - math.cos(HERO_DEG * DEG)) for k in range(len(lens))) / (Mt * L)
    ph["E_N1"] = P(e_rel(*equal(1)), "start energy / (total mass x reach x g), 1 arm", ""); ph["E_N34"] = P(e_rel(*equal(34)), "same, 34 arms", "")
    ph["E_EQ6"] = P(e_rel(*equal(6)), "same, 6 equal arms", ""); ph["E_FIB6D"] = P(e_rel(*fibchain(6, "down")), "same, Fibonacci 6, long arm at the pivot", "")
    ph["E_FIB6U"] = P(e_rel(*fibchain(6, "up")), "same, Fibonacci 6, long arm at the tip", "")
    t2a, t8a = np.array(sw["n2"]["t"]), np.array(sw["n8"]["t"])
    ph["N8_BEATS_2"] = P(int(np.sum((t8a > 0) & ((t8a < t2a) | (t2a < 0)))), "number of the 41 release angles where 8 arms split before 2 arms (sweep)", "")
    ph["MED_T_EQ9"] = P(sw["n9"]["stats"]["median"], "sweep.n9.stats.median", "s")
    for k in ("fib7u", "fib8u"):
        ph[f"MED_T_{k.upper()}"] = P(fib[k]["stats"]["median"], f"fib.{k}.stats.median", "s")
    big = [sw[f"n{n}"]["stats"]["median"] for n in SWEEP_N if n >= 13]
    ph["PLATEAU_T"] = P(float(np.median(big)), "median of sweep medians for n >= 13", "s")
    ph["PLATEAU_LO"] = P(float(min(big)), "min of sweep medians for n >= 13", "s"); ph["PLATEAU_HI"] = P(float(max(big)), "max of sweep medians for n >= 13", "s")
    ph["V1_PAIR_SPLIT_2"] = P(va["V1_ep05"]["pair_split_t"], "validate.V1_ep05.pair_split_t", "s"); ph["EP05_SPLIT"] = P(EP05_SPLIT, "EP05 RESULTS.json SPLIT_T", "s")
    ph["ENERGY_ERR_REL_MAX"] = P(max(f["energy_err_rel"] for k, f in fans.items() if isinstance(f, dict) and "energy_err_rel" in f), "fans.*.energy_err_rel", "")
    ph["FAN_DETERMINISTIC"] = P(fans["determinism"]["identical"], "fans.determinism.identical")
    ph["DT_DIFF_MAX"] = P(max(sw[f"n{n}"]["dt_abs_diff_max"] for n in SWEEP_N), "sweep.*.dt_abs_diff_max", "s")
    ph["DT_DIFF_MED_MAX"] = P(max(abs(sw[f"n{n}"]["stats"]["median"] - sw[f"n{n}"]["stats_check"]["median"]) for n in SWEEP_N if sw[f"n{n}"]["stats"]["never"] == 0), "max |median(dt) - median(dt/2)|", "s")
    R = dict(episode="ep10-more-arms", generated=time.strftime("%Y-%m-%dT%H:%M:%S"), placeholders=ph,
             checks=dict(validate=va, determinism=fans["determinism"]), stages=["fans", "sweep", "dial", "fib", "lyap", "whip", "burst", "minifans", "validate"])
    dump(RES / "RESULTS.json", R)
    lines = ["# EP10 results (generated by run.py results)", "", "| key | value | unit | source |", "|---|---|---|---|"]
    for k, v in ph.items():
        val = v["value"]; s = f"{val:.4g}" if isinstance(val, float) else str(val)
        lines.append(f"| {k} | {s} | {v['unit']} | {v['source']} |")
    lines += ["", "## Time to chaos (tips 20 cm apart), sweep over 41 release angles 100-140 deg", "", "| arms | hero (120 deg) | median | q25 | q75 | median at dt/2 | never |", "|---|---|---|---|---|---|---|"]
    for n in SWEEP_N:
        s_ = sw[f"n{n}"]; st = s_["stats"]
        lines.append(f"| {n} | {s_['hero']:.2f} | {st['median']:.2f} | {st['q25']:.2f} | {st['q75']:.2f} | {s_['stats_check']['median']:.2f} | {st['never']} |")
    (RES / "RESULTS.md").write_text("\n".join(lines) + "\n")
    meta = dict(commit=os.environ.get("GIT_COMMIT") or subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown",
                machine=platform.platform(), cpu=subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
                python=sys.version.split()[0], numpy=np.__version__, g=G, reach_m=REACH, hero_deg=HERO_DEG, spread_deg=SPREAD, dt_pair=DT_PAIR, dt_check=DT_CHECK,
                fan_dt={k: v["dt"] for k, v in fans.items() if isinstance(v, dict) and "dt" in v},
                film_files={v["ang_file"]: dict(sha256=v["ang_sha256"], bytes=v["ang_bytes"], n=v["n"], P=v["P"], frames=v["frames"]) for k, v in fans.items() if isinstance(v, dict) and "ang_file" in v},
                nchain_c_sha256=sha(HERE / "nchain/nchain.c"), run_py_sha256=sha(HERE / "run.py"), finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    dump(RES / "run_meta.json", meta); log("RESULTS.json written")


# ------------------------------------------------------------------------------------------------ E9 bonus round: 55 arms (the next Fibonacci number)
def stage_bonus55():
    """added 28 Nov (picture round): one more round past 34 arms, a silent bonus beat in the film. 55 equal arms (3.6 cm each, same 2 m
    reach): 41-start pairs as in E2 (dt 1/38400, check 1/76800), a fan of 1,000 chains at the fan step of the 34-arm round (1/19200 s,
    film angles) and the same fan at half that step up to 3.2 s (split-time check)  -> results/stages/bonus55.json"""
    out = load(ST / "bonus55.json") if (ST / "bonus55.json").exists() and not FORCE else {}
    n = 55; lens, masses = equal(n)
    if "sweep" not in out:
        starts = [straight(n, a) for a in ANGLES]
        r = pairs(lens, masses, starts, [last_arm(n, SPREAD)] * len(starts), 60, DT_PAIR)[:, I20]
        rc = pairs(lens, masses, starts, [last_arm(n, SPREAD)] * len(starts), 60, DT_CHECK)[:, I20]
        hero = int(np.where(ANGLES == HERO_DEG)[0][0])
        out["sweep"] = dict(n=n, t=[float(x) for x in r], t_check=[float(x) for x in rc], hero=float(r[hero]), hero_check=float(rc[hero]),
                            stats=stats(r), stats_check=stats(rc), dt_abs_diff_median=float(np.median(np.abs(r - rc))), dt_abs_diff_max=float(np.max(np.abs(r - rc))))
        log("bonus55 sweep", out["sweep"]["stats"], "check", out["sweep"]["stats_check"]["median"]); dump(ST / "bonus55.json", out)
    if "fan" not in out:
        out["fan"] = run_fan("n55", dict(n=n, kind="equal", T=4.5, P=1000)); log("bonus55 fan split", out["fan"]["split_t"]); dump(ST / "bonus55.json", out)
    if "fan_check" not in out:
        c = run_fan("n55", dict(n=n, kind="equal", T=3.2, P=1000, dt=dt_fan(lens) / 2), out_ang=False, suffix="_dtcheck")
        out["fan_check"] = dict(split_t=c["split_t"], dt=c["dt"], T=c["T"], seconds=c["seconds"])
        log("bonus55 fan check split", c["split_t"]); dump(ST / "bonus55.json", out)


# ------------------------------------------------------------------------------------------------ E10 step check of the round fans' extreme pair
def stage_roundcheck():
    """added 29 Nov: the on-screen round times are single-start fan splits (one 120° start). Step-size check on each round's extreme
    pair (chain 0 vs the chain 0.0001° away on the lowest arm) at the fan step and at half of it  -> results/stages/roundcheck.json"""
    out = {}
    for n in (8, 13, 21, 34):
        lens, masses = equal(n); dt = dt_fan(lens); st = [straight(n, HERO_DEG)]; pe = [last_arm(n, SPREAD)]
        a = float(pairs(lens, masses, st, pe, 10, dt)[0, I20]); b = float(pairs(lens, masses, st, pe, 10, dt / 2)[0, I20])
        out[f"n{n}"] = dict(n=n, dt=dt, pair_t=a, pair_t_half=b, diff=abs(a - b)); log("roundcheck", n, a, b)
    dump(ST / "roundcheck.json", out)


STAGES = dict(validate=stage_validate, fans=stage_fans, sweep=stage_sweep, dial=stage_dial, fib=stage_fib, lyap=stage_lyap, whip=stage_whip, burst=stage_burst, minifans=stage_minifans, bonus55=stage_bonus55, roundcheck=stage_roundcheck, results=stage_results)
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args or args == ["all"]:
        args = list(STAGES)
    for a in args:
        t0 = time.time(); log("stage", a); STAGES[a](); log("stage", a, f"done {time.time() - t0:.0f}s")
