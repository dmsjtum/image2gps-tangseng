"""Build the drop list and the review list for the 1,989-photo dataset (12-05 audit).
Usage: python3 make_clean_lists.py <dataset/metadata.csv> <coverage.npz with walkway samples S (local metres)> <out_dir>
Drop rules: (1) phone-reported GPS error > 30 m; (2) stale fix: identical coordinates on one camera
reused > 120 s apart (whole group, since the true one cannot be told apart); (3) GPS spike: label jumps
> 8 m away from both time-neighbours (same camera, within 120 s) at > 2.5 m/s and the neighbours agree.
Review rule: label > 15 m from the nearest mapped walkway sample (may be a plaza that OSM does not draw)."""
import csv, sys, collections, datetime as dt, numpy as np
meta, cov, out = sys.argv[1:4]
r = list(csv.DictReader(open(meta, encoding="utf-8-sig")))
LAT0, LON0, MY = 39.9516, -75.1915, 111195.0; MX = MY * np.cos(np.radians(LAT0))
lat = np.array([float(x["latitude"]) for x in r]); lon = np.array([float(x["longitude"]) for x in r])
xy = np.stack([(lon - LON0) * MX, (lat - LAT0) * MY], 1)
g = np.array([float(x["gps_h_error"]) if x["gps_h_error"] else np.nan for x in r])
cam = [x["camera"] for x in r]
t = np.array([dt.datetime.strptime(x["datetime"], "%Y:%m:%d %H:%M:%S").timestamp() for x in r])
why = collections.defaultdict(list)
for i in np.where(g > 30)[0]: why[i].append(f"reported_gps_error_{g[i]:.0f}m")
grp = collections.defaultdict(list)
for i in range(len(r)): grp[(cam[i], round(lat[i], 7), round(lon[i], 7))].append(i)
for v in grp.values():
    if len(v) > 1 and np.ptp(t[v]) > 120:
        for i in v: why[i].append(f"stale_fix_same_coords_{np.ptp(t[v])/60:.0f}min_apart")
o = sorted(range(len(r)), key=lambda i: (cam[i], t[i]))
for p, i, n in zip(o[:-2], o[1:-1], o[2:]):
    if not (cam[p] == cam[i] == cam[n]) or t[n] - t[p] > 120: continue
    dp, dn, pn = (np.linalg.norm(xy[a] - xy[b]) for a, b in ((i, p), (i, n), (p, n)))
    if min(dp, dn) > 8 and dp / max(t[i] - t[p], 1) > 2.5 and dn / max(t[n] - t[i], 1) > 2.5 and pn < 0.5 * min(dp, dn):
        why[i].append(f"gps_spike_{min(dp, dn):.0f}m_away_and_back")
S = np.load(cov)["S"]; dw = np.min(np.linalg.norm(xy[:, None] - S[None], axis=2), 1)
with open(f"{out}/drop_list.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image_id", "split", "camera", "datetime", "reason"])
    for i in sorted(why, key=lambda i: r[i]["image_id"]): w.writerow([r[i]["image_id"], r[i]["split"], cam[i], r[i]["datetime"], ";".join(why[i])])
with open(f"{out}/review_list.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image_id", "split", "camera", "datetime", "metres_from_mapped_walkway"])
    for i in np.argsort(-dw):
        if dw[i] > 15 and i not in why: w.writerow([r[i]["image_id"], r[i]["split"], cam[i], r[i]["datetime"], f"{dw[i]:.1f}"])
c = collections.Counter(r[i]["split"] for i in why)
print(f"drop {len(why)} photos {dict(c)}; by rule:", dict(collections.Counter(k.split('_')[0] for v in why.values() for k in v)),
      f"| review {int(((dw > 15) & ~np.isin(np.arange(len(r)), list(why))).sum())}")
