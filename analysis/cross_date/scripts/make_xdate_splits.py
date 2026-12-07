import csv, io, os, sys, math
import numpy as np
D, OUT = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(io.StringIO(open(os.path.join(D, "dataset__metadata.csv"), encoding="utf-8-sig").read())))
fields = list(rows[0].keys())
LAT0, LON0 = 39.9516, -75.1915; MY = 111195.0; MX = MY * math.cos(math.radians(LAT0))
P = np.array([((float(r["longitude"]) - LON0) * MX, (float(r["latitude"]) - LAT0) * MY) for r in rows])
day = np.array([r["datetime"][:10] for r in rows]); cam = np.array([r["camera"] for r in rows])
d1029 = day == "2026:10:29"; d1128 = day == "2026:11:28"; is16 = cam == "iPhone 16 Pro Max"
def dmat(A, B): return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
def write(name, idx, arm=None):
    os.makedirs(os.path.dirname(os.path.join(OUT, name)), exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        flds = fields + (["arm"] if arm is not None else [])
        w = csv.DictWriter(f, fieldnames=flds); w.writeheader()
        for k, i in enumerate(idx):
            r = dict(rows[i]); r["image_path"] = "../" + r["image_path"]
            if arm is not None: r["arm"] = arm[k]
            w.writerow(r)
# Exp A: train all 10-29, test all 11-28
A_tr = np.where(d1029)[0]; A_te = np.where(d1128)[0]
write("xdate_A/train.csv", A_tr); write("xdate_A/val.csv", A_te)
nnA = dmat(P[A_te], P[A_tr]).min(1)
print(f"A: train {len(A_tr)} (10-29), test {len(A_te)} (11-28); test->nearest train m: p50 {np.median(nnA):.1f}, <=10m {np.mean(nnA<=10):.0%}, 10-20m {np.mean((nnA>10)&(nnA<=20)):.0%}, >20m {np.mean(nnA>20):.0%}")
# Exp B: same spots (8 m), same phone (16 PM), only the date differs
R_SPOT, R_EXCL = 8.0, 20.0
i16 = np.where(d1029 & is16)[0]; i28 = np.where(d1128)[0]
M = dmat(P[i28], P[i16])
Tb = i28[(M <= R_SPOT).any(1)]; Ta = i16[(M <= R_SPOT).any(0)]
test = np.concatenate([Ta, Tb])
cand = np.where(d1029)[0]; cand = np.setdiff1d(cand, Ta)
B_tr = cand[dmat(P[cand], P[test]).min(1) >= R_EXCL]
write("xdate_B/train.csv", B_tr); write("xdate_B/val.csv", test, arm=["a_same_day_1029"] * len(Ta) + ["b_new_day_1128"] * len(Tb))
nn_a = dmat(P[Ta], P[B_tr]).min(1); nn_b = dmat(P[Tb], P[B_tr]).min(1)
print(f"B: train {len(B_tr)} (10-29, >= {R_EXCL:.0f} m from every test photo); arm a (10-29 16PM) {len(Ta)}, arm b (11-28 16PM) {len(Tb)}")
print(f"   nearest-train distance  arm a: p25 {np.percentile(nn_a,25):.1f} p50 {np.median(nn_a):.1f} p75 {np.percentile(nn_a,75):.1f} | arm b: p25 {np.percentile(nn_b,25):.1f} p50 {np.median(nn_b):.1f} p75 {np.percentile(nn_b,75):.1f} m")
print(f"   train by phone: 14PM {int((cam[B_tr]=='iPhone 14 Pro Max').sum())}, 16PM {int((cam[B_tr]=='iPhone 16 Pro Max').sum())}")
