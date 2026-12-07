import csv, json, math, os, sys
import numpy as np
W = sys.argv[1]; R = os.path.join(W, "results")
def rows(p): return list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))
def hav(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2); dp = p2 - p1; dl = np.radians(lo2 - lo1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*6371000.0*np.arcsin(np.sqrt(a))
def stats(e): return dict(n=len(e), mean=float(np.mean(e)), median=float(np.median(e)), p90=float(np.percentile(e, 90)), w10=float(np.mean(e<=10)), w25=float(np.mean(e<=25)))
LAT0, LON0 = 39.9516, -75.1915; MY = 111195.0; MX = MY*math.cos(math.radians(LAT0))
def xy(la, lo): return np.stack([(lo-LON0)*MX, (la-LAT0)*MY], 1)
out = {}
for E in ["A", "B"]:
    split = rows(os.path.join(W, f"xdate_{E}", "val.csv")); tr = rows(os.path.join(W, f"xdate_{E}", "train.csv"))
    pred = rows(os.path.join(R, f"predictions_{E}.csv"))
    ids_ok = [r["image_id"] for r in split] == [r["image_id"] for r in pred]
    tl = np.array([[float(r["latitude"]), float(r["longitude"])] for r in split])
    pt = np.array([[float(r["true_lat"]), float(r["true_lon"])] for r in pred])
    pp = np.array([[float(r["pred_lat"]), float(r["pred_lon"])] for r in pred])
    e = hav(pt[:,0], pt[:,1], pp[:,0], pp[:,1]); e_rep = np.array([float(r["error_m"]) for r in pred])
    print(f"[{E}] ids/order match split: {ids_ok} | labels match split: {np.allclose(tl, pt, atol=1e-9)} | error_m recomputed max diff: {np.abs(e-e_rep).max():.2e} m")
    print(f"[{E}] overall (recomputed): " + json.dumps({k: round(v, 3) for k, v in stats(e).items()}))
    m = json.load(open(os.path.join(R, f"metrics_{E}.json")))
    print(f"[{E}] reported metrics: {json.dumps(m)[:400]}")
    if E == "B":
        arms = np.array([r["arm"] for r in pred]); arms_split = np.array([r["arm"] for r in split])
        print(f"[B] arms match split: {(arms == arms_split).all()}")
        for a in sorted(set(arms)): print(f"[B] {a} (recomputed): " + json.dumps({k: round(v, 3) for k, v in stats(e[arms == a]).items()}))
        # paired spot-level comparison: mean error per spot pair is not defined 1:1; report arm medians only
    if E == "A":
        T = np.array([[float(r["latitude"]), float(r["longitude"])] for r in tr]); Pt = xy(pt[:,0], pt[:,1]); Tt = xy(T[:,0], T[:,1])
        nn = np.sqrt(((Pt[:, None, :] - Tt[None, :, :])**2).sum(-1)).min(1)
        for lo, hi in [(0, 10), (10, 20), (20, 1e9)]:
            mk = (nn > lo) & (nn <= hi) if lo else (nn <= hi)
            print(f"[A] nearest-train {lo}-{hi if hi < 1e8 else 'inf'} m: " + json.dumps({k: round(v, 3) for k, v in stats(e[mk]).items()}))
    for name in [f"training_config_{E}.json", f"history_{E}.json"]:
        p = os.path.join(R, name)
        if os.path.exists(p): print(f"[{E}] {name}: {open(p).read()[:600]}")
    print(f"[{E}] train rows in split file: {len(tr)}")
p = os.path.join(R, "env.json")
if os.path.exists(p): print("env:", open(p).read()[:500])
