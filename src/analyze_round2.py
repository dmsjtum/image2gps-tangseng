"""Round-2 analysis (numpy only, no GPU): decoders, buffer calibration, ensembles, attribution ablations,
3-seed statistics, re-judged criteria C1-C3, the C3 caliber table and the final-model selection.

Rules are the ones pre-registered in README section 10 (written before the round-2 runs).
Inputs : --r2 run_round2 outputs (<g>_s<seed>.npz/.json, meta.npz); --r1 round-1 results (C3 rows of round 1);
         --cpu cpu_timing.py JSON (seconds for 1,989 images, 2 threads); --common teammate project_a dir.
Outputs: --out round2_summary.md, round2_*.csv, round2_criteria.json, final_choice.json.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geo

SHIFTS = ['night', 'dusk', 'fog', 'blur_jpeg', 'overcast']
SETS = ['clean'] + SHIFTS
SEEDS = [42, 1, 2]
POST, REG = ['d', 'd_grid', 'e', 'f'], ['b', 'g']
NODESET = {'d': 'train', 'd_grid': 'train_grid', 'e': 'train', 'f': 'train'}
LABEL = {'b': 'ResNet-18 回归（米制欧氏）', 'b_snap': 'b 的输出吸附到最近节点', 'd': 'ResNet-18 后验 ES',
         'd_grid': 'ResNet-18 后验 ES，只用网格节点', 'e': 'ConvNeXt-T 后验 ES，轻量增强',
         'f': 'ConvNeXt-T 后验 ES，强增强', 'g': 'ConvNeXt-T 回归（米制欧氏），强增强'}
T_GRID = [0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0]
CPU_LIMIT_S, TIE_M = 300.0, 0.5
ENSEMBLES = {'ens3(e)': [('e', 42), ('e', 1), ('e', 2)], 'ens3(f)': [('f', 42), ('f', 1), ('f', 2)],
             'ens6(e+f)': [('e', 42), ('f', 42), ('e', 1), ('f', 1), ('e', 2), ('f', 2)]}
CANDIDATES = {'e(42)': [('e', 42)], 'f(42)': [('f', 42)], **ENSEMBLES}   # member lists are in drop order (last first)
DECODERS = {'gm': geo.geomedian, 'gm50': geo.geomedian_r1, 'gmfull': lambda P, C: geo.geomedian(P, C, k=P.shape[1]),
            'mean': geo.post_mean, 'argmax': geo.post_argmax}


def post(zs, T):
    """Average over members of softmax(z / T); zs = list of [n, N] logits (float16 is fine)."""
    P = 0.0
    for z in zs:
        a = z.astype(np.float64) / T
        a -= a.max(1, keepdims=True)
        e = np.exp(a)
        P = P + e / e.sum(1, keepdims=True)
    return P / len(zs)


def msd(v):
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float('nan'))


def fmt(v):
    m, s = msd(v)
    return f'{m:.2f} ± {s:.2f}' if len(v) > 1 else f'{m:.2f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r2', type=Path, required=True)
    ap.add_argument('--r1', type=Path)
    ap.add_argument('--cpu', type=Path)
    ap.add_argument('--common', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--select-only', action='store_true', help='only calibration + candidates (needs e, f)')
    A = ap.parse_args()
    sys.path.append(str(A.common))
    from common import distances   # teammate Haversine
    A.out.mkdir(parents=True, exist_ok=True)

    meta = np.load(A.r2 / 'meta.npz')
    true = {'val': meta['val_ll'], 'buffer': meta['buffer_ll']}
    nodes = {'train': meta['nodes_train'], 'train_grid': meta['nodes_train_grid']}
    cells = geo.cell_ids(meta['val_group'])
    blocks = geo.block_ids(geo.to_xy(true['val']), 20.0)
    runs, info = {}, {}
    for g in POST + REG:
        for s in SEEDS:
            p = A.r2 / f'{g}_s{s}.npz'
            if p.exists():
                z = np.load(p)
                runs[(g, s)] = {k: z[k] for k in z.files}
                info[(g, s)] = json.loads((A.r2 / f'{g}_s{s}.json').read_text())
    have = lambda g: all((g, s) in runs for s in SEEDS)
    print('runs', sorted(runs), flush=True)

    def err(xy, which='val'):
        return distances(geo.to_latlon(xy), true[which])

    def calibrate(members):
        """T = argmin over T_GRID of the buffer mean error of the converged geometric median;
        decoder = geometric median or posterior mean, whichever is lower on buffer at that T."""
        C = nodes[NODESET[members[0][0]]]
        zs = [runs[m]['ema_buffer'] for m in members]
        tab = []
        for T in T_GRID:
            P = post(zs, T)
            tab.append({'T': T, 'buffer_gm_m': float(err(geo.geomedian(P, C), 'buffer').mean()),
                        'buffer_mean_m': float(err(geo.post_mean(P, C), 'buffer').mean())})
        best = min(tab, key=lambda r: r['buffer_gm_m'])
        dec = 'gm' if best['buffer_gm_m'] <= best['buffer_mean_m'] else 'mean'
        best_mean = min(tab, key=lambda r: r['buffer_mean_m'])
        return {'T': best['T'], 'decoder': dec, 'table': tab, 'T_best_for_mean': best_mean['T']}

    def val_errors(members, T, dec, tag='ema'):
        C = nodes[NODESET[members[0][0]]]
        return {s: err(DECODERS[dec](post([runs[m][f'{tag}_{s}'] for m in members], T), C)) for s in SETS}

    def summary(E):   # per-image errors per set -> clean mean, shift average, per-set means
        r = {s: float(E[s].mean()) for s in SETS}
        r['shift_avg'] = float(np.mean([r[s] for s in SHIFTS]))
        r['score'] = 0.5 * r['clean'] + 0.5 * r['shift_avg']
        return r

    # ------------------------------------------------------------ per run
    E, CAL = {}, {}          # E[(g, seed)][caliber][set] = per-image errors on val
    for (g, s), z in sorted(runs.items()):
        if A.select_only and g not in ('e', 'f'):
            continue
        if g in REG:
            E[(g, s)] = {'direct': {k: err(z[f'ema_{k}']) for k in SETS}}
            if g == 'b':
                C = nodes['train']
                snap = lambda xy: C[np.argmin(((xy[:, None, :] - C[None]) ** 2).sum(-1), 1)]
                E[('b_snap', s)] = {'direct': {k: err(snap(z[f'ema_{k}'])) for k in SETS}}
            continue
        cal = calibrate([(g, s)])
        CAL[(g, s)] = cal
        decs = ['gm', 'gm50', 'mean', 'argmax'] if not A.select_only else ['gm']
        E[(g, s)] = {d: val_errors([(g, s)], 1.0, d) for d in decs}
        E[(g, s)]['cal'] = val_errors([(g, s)], cal['T'], cal['decoder'])
        if g in ('e', 'f') and not A.select_only:   # C3 caliber table: EMA / raw x 4 decoders at T = 1
            E[(g, s)]['gmfull'] = val_errors([(g, s)], 1.0, 'gmfull')
            for d in ('gm50', 'gm', 'gmfull', 'mean'):
                E[(g, s)][f'raw_{d}'] = val_errors([(g, s)], 1.0, d, 'raw')
        print(f'[run {g} s{s}] T* {cal["T"]} dec {cal["decoder"]} | clean gm {E[(g, s)]["gm"]["clean"].mean():.2f} '
              f'cal {E[(g, s)]["cal"]["clean"].mean():.2f}', flush=True)

    # ------------------------------------------------------------ ensembles and candidates
    ENS = {}
    for name, mem in ENSEMBLES.items():
        if all(m in runs for m in mem):
            cal = calibrate(mem)
            ENS[name] = {'members': mem, 'cal': cal, 'cal_E': val_errors(mem, cal['T'], cal['decoder']),
                         'T1_gm_E': val_errors(mem, 1.0, 'gm')}
    cpu = json.loads(A.cpu.read_text()) if A.cpu and A.cpu.exists() else None

    def cpu_est(K):
        if cpu is None:
            return float('nan')
        return cpu['prep_s'] + K * (cpu['member_forward_s'] + cpu['member_load_s']) + cpu['decode_s']

    cands = []
    for name, mem in CANDIDATES.items():
        mem, dropped = list(mem), []
        while cpu is not None and cpu_est(len(mem)) > CPU_LIMIT_S and len(mem) > 1:
            dropped.append(mem.pop())
        if not all(m in runs for m in mem):   # reduced members are all that is needed
            continue
        cal = calibrate(mem)
        r = summary(val_errors(mem, cal['T'], cal['decoder']))
        cands.append({'candidate': name + (f'（CPU 约束减为 {len(mem)} 个成员）' if dropped else ''), 'members': mem,
                      'n_models': len(mem), 'dropped_for_cpu': dropped, 'T': cal['T'], 'decoder': cal['decoder'],
                      'clean_m': r['clean'], 'shift_avg_m': r['shift_avg'], 'score_m': r['score'],
                      'cpu_est_s': cpu_est(len(mem)), 'feasible': bool(cpu is None or cpu_est(len(mem)) <= CPU_LIMIT_S),
                      'buffer_table': cal['table']})
    choice = None
    feas = [c for c in cands if c['feasible']]
    if feas and cpu is not None:
        best = min(c['score_m'] for c in feas)
        pool = [c for c in feas if c['score_m'] <= best + TIE_M]
        choice = min(pool, key=lambda c: (c['n_models'], c['score_m']))
        (A.out / 'final_choice.json').write_text(json.dumps(
            {'rule': 'README section 10.4', 'best_score_m': best, 'tie_m': TIE_M, 'cpu_limit_s': CPU_LIMIT_S,
             'cpu': cpu, 'within_tie': [c['candidate'] for c in pool], 'choice': choice, 'candidates': cands},
            indent=1))
    with open(A.out / 'round2_candidates.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['candidate', 'n_models', 'members', 'T', 'decoder', 'clean_m', 'shift_avg_m', 'score_m',
                    'cpu_est_s', 'feasible', 'chosen'])
        for c in cands:
            w.writerow([c['candidate'], c['n_models'], ' '.join(f'{g}{s}' for g, s in c['members']), c['T'],
                        c['decoder'], f"{c['clean_m']:.3f}", f"{c['shift_avg_m']:.3f}", f"{c['score_m']:.3f}",
                        f"{c['cpu_est_s']:.1f}", c['feasible'], choice is not None and c is choice])
    for c in cands:
        print(f"[cand] {c['candidate']}: T {c['T']} {c['decoder']} clean {c['clean_m']:.2f} shift {c['shift_avg_m']:.2f} "
              f"score {c['score_m']:.2f} cpu {c['cpu_est_s']:.0f}s feasible {c['feasible']}", flush=True)
    if choice:
        print('[choice]', choice['candidate'], json.dumps(choice['members']), choice['T'], choice['decoder'], flush=True)
    if A.select_only:
        return

    # ------------------------------------------------------------ 3-seed statistics
    groups = [g for g in ['b', 'b_snap', 'd', 'd_grid', 'e', 'f', 'g'] if all((g, s) in E for s in SEEDS)]
    main_cal = lambda g: 'direct' if g in REG + ['b_snap'] else 'gm'

    def per_seed(g, c, key):
        return [summary(E[(g, s)][c])[key] for s in SEEDS]

    def seed_avg(g, c):   # per-image errors averaged over the 3 seeds; shift_avg = mean over the 5 shifts
        out = {k: np.mean([E[(g, s)][c][k] for s in SEEDS], 0) for k in SETS}
        out['shift_avg'] = np.mean([out[k] for k in SHIFTS], 0)
        return out

    rows = []
    for g in groups:
        cals = [main_cal(g)] + (['gm50', 'mean', 'argmax', 'cal'] if g in POST else [])
        for c in cals:
            r = {'group': g, 'caliber': c}
            for key in SETS + ['shift_avg']:
                m, sd = msd(per_seed(g, c, key))
                r[f'{key}_mean'], r[f'{key}_std'] = m, sd
            if c == 'cal':
                r['T_per_seed'] = ' '.join(str(CAL[(g, s)]['T']) for s in SEEDS)
                r['decoder_per_seed'] = ' '.join(CAL[(g, s)]['decoder'] for s in SEEDS)
            rows.append(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(A.out / 'round2_groups.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    G = {(r['group'], r['caliber']): r for r in rows}

    with open(A.out / 'round2_runs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['group', 'seed', 'caliber', 'T', 'decoder'] + SETS + ['shift_avg', 'train_seconds'])
        for (g, s) in sorted(E):
            for c, Ec in E[(g, s)].items():
                r = summary(Ec)
                T, d = (CAL[(g, s)]['T'], CAL[(g, s)]['decoder']) if c == 'cal' else (1.0 if g in POST else '', c)
                w.writerow([g, s, c, T, d] + [f'{r[k]:.3f}' for k in SETS + ['shift_avg']] +
                           [f"{info[(g if g != 'b_snap' else 'b', s)]['train_seconds']:.1f}"])
    with open(A.out / 'round2_calibration.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'T', 'buffer_gm_m', 'buffer_mean_m', 'chosen_T', 'chosen_decoder', 'T_best_for_mean'])
        for key, cal in list((f'{g}{s}', c) for (g, s), c in sorted(CAL.items())) + \
                [(n, v['cal']) for n, v in ENS.items()]:
            for r in cal['table']:
                w.writerow([key, r['T'], f"{r['buffer_gm_m']:.3f}", f"{r['buffer_mean_m']:.3f}", cal['T'],
                            cal['decoder'], cal['T_best_for_mean']])

    # ------------------------------------------------------------ bootstrap on seed-averaged per-image differences
    boot = []

    def compare(x, cx, y, cy, key, label):
        if not all((g, s) in E for g in (x, y) for s in SEEDS):
            return None
        dx, dy = seed_avg(x, cx)[key], seed_avg(y, cy)[key]
        b15 = geo.paired_block_bootstrap(dx - dy, cells)
        b25 = geo.paired_block_bootstrap(dx - dy, blocks)
        r = {'comparison': f'{x}[{cx}] - {y}[{cy}] [{key}]', 'label': label, 'diff_mean_m': b15['diff_mean_m'],
             'ci95_15cells': [b15['ci95_lo_m'], b15['ci95_hi_m']], 'ci95_25blocks': [b25['ci95_lo_m'], b25['ci95_hi_m']],
             'n_cells': b15['n_blocks'], 'n_blocks25': b25['n_blocks']}
        boot.append(r)
        return r

    mc = main_cal
    for lab, cal_kind in (('main', None), ('calibrated', 'cal')):
        cc = (lambda g: mc(g) if g in REG else cal_kind) if cal_kind else mc
        compare('d', cc('d'), 'b', cc('b'), 'clean', f'C1 {lab}')
        compare('e', cc('e'), 'd', cc('d'), 'clean', f'C2 {lab}')
        compare('f', cc('f'), 'e', cc('e'), 'clean', f'C3 clean {lab}')
        compare('f', cc('f'), 'e', cc('e'), 'shift_avg', f'C3 shift {lab}')
    for key in ('clean', 'shift_avg'):
        compare('b_snap', 'direct', 'b', 'direct', key, 'attribution b-snap')
        compare('d_grid', 'gm', 'd', 'gm', key, 'attribution d_grid')
        compare('f', 'gm', 'g', 'direct', key, 'extra f vs g')
    with open(A.out / 'round2_bootstrap.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['comparison', 'label', 'diff_mean_m', 'ci95_lo_15cells', 'ci95_hi_15cells', 'ci95_lo_25blocks',
                    'ci95_hi_25blocks', 'n_cells', 'n_blocks25'])
        for r in boot:
            w.writerow([r['comparison'], r['label'], f"{r['diff_mean_m']:.3f}"] +
                       [f'{v:.3f}' for v in r['ci95_15cells'] + r['ci95_25blocks']] + [r['n_cells'], r['n_blocks25']])

    # ------------------------------------------------------------ criteria on 3-seed means (README section 5 thresholds)
    def crit(cal_kind):   # a criterion is None while one of its groups has not finished all 3 seeds
        cc = (lambda g: 'direct' if g in REG else cal_kind)
        m = lambda g, key='clean': G[(g, cc(g))][f'{key}_mean']
        ok = lambda *gs: all(g in groups for g in gs)
        out = {'caliber': cal_kind, 'C1': None, 'C2': None, 'C3': None}
        if ok('b', 'd'):
            c1 = m('b') - m('d')
            out['C1'] = {'gap_b_minus_d_m': c1, 'verdict': 'pass' if c1 >= 3 else ('fail' if c1 < 1 else 'marginal')}
        if ok('d', 'e'):
            c2 = m('d') - m('e')
            out['C2'] = {'gap_d_minus_e_m': c2, 'verdict': 'pass' if c2 >= 3 else 'fail'}
        if ok('e', 'f'):
            rel, dclean = 1 - m('f', 'shift_avg') / m('e', 'shift_avg'), m('f') - m('e')
            out['C3'] = {'shift_reduction': rel, 'clean_worse_m': dclean,
                         'verdict': 'pass' if rel >= 0.10 and dclean <= 1.5 else 'fail'}
        return out
    criteria = {'main (converged geometric median, T = 1)': crit('gm'), 'gm50 (round-1 decoder)': crit('gm50'),
                'calibrated (buffer T and decoder)': crit('cal'),
                'note': 'a not rerun in round 2: C1 uses b alone (round 1: b < a). Point estimates decide; '
                        'CIs from 15 dataset cells are approximate.',
                'bootstrap': [r for r in boot if r['label'].startswith('C')]}
    (A.out / 'round2_criteria.json').write_text(json.dumps(criteria, indent=1))

    # ------------------------------------------------------------ C3 caliber table
    c3 = []

    def c3row(src, tag, dec, e_list, f_list):
        ce, cf = np.mean([x['clean'] for x in e_list]), np.mean([x['clean'] for x in f_list])
        se, sf = np.mean([x['shift_avg'] for x in e_list]), np.mean([x['shift_avg'] for x in f_list])
        rel = 1 - sf / se
        c3.append({'source': src, 'weights': tag, 'decoder': dec, 'e_clean': ce, 'f_clean': cf, 'clean_worse_m': cf - ce,
                   'e_shift': se, 'f_shift': sf, 'shift_reduction': rel,
                   'verdict': 'pass' if rel >= 0.10 and cf - ce <= 1.5 else 'fail'})
    for tag in ('EMA', 'raw') if ('e' in groups and 'f' in groups) else ():
        for dec in ('gm50', 'gm', 'gmfull', 'mean'):
            c = dec if tag == 'EMA' else f'raw_{dec}'
            c3row('round 2, 3 seeds', tag, dec, [summary(E[('e', s)][c]) for s in SEEDS],
                  [summary(E[('f', s)][c]) for s in SEEDS])
    if A.r1 and (A.r1 / 'post_e.npz').exists():
        r1C = nodes['train']
        va = true['val']
        for dec in ('gm50', 'gm', 'gmfull', 'mean'):
            S = {}
            for g in ('e', 'f'):
                z = np.load(A.r1 / f'post_{g}.npz')
                S[g] = summary({k: distances(geo.to_latlon(DECODERS[dec](z[k].astype(np.float64), r1C)), va) for k in SETS})
            c3row('round 1, seed 42', 'EMA', dec, [S['e']], [S['f']])
        for dec, col in (('gm50', 'err_m'), ('mean', 'err_mean_m')):
            S = {}
            for g in ('e', 'f'):
                acc = {k: [] for k in SETS}
                with open(A.r1 / f'pred_{g}.csv') as fh:
                    for r in csv.DictReader(fh):
                        if r['model'] == 'raw':
                            acc[r['set']].append(float(r[col]))
                S[g] = summary({k: np.array(v) for k, v in acc.items()})
            c3row('round 1, seed 42', 'raw', dec, [S['e']], [S['f']])
    if c3:
        with open(A.out / 'round2_c3_caliber.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(c3[0]))
            w.writeheader()
            w.writerows(c3)

    # ------------------------------------------------------------ seed-42 rerun vs round 1 (reproducibility)
    repro = []
    if A.r1:
        for g in ('b', 'd', 'e', 'f', 'g'):
            p = A.r1 / f'results_{g}.json'
            if p.exists() and (g, 42) in E:
                r1 = json.loads(p.read_text())['final_ema']
                c = 'direct' if g in REG else 'gm50'
                r2 = summary(E[(g, 42)][c])
                repro.append((g, r1['clean']['mean_m'], r2['clean'], r1['shift_avg_mean_m'], r2['shift_avg']))

    # ------------------------------------------------------------ markdown
    L = ['# 第二轮：多种子、校准、集成、归因、判据重判、最终模型选择', '',
         '数字都是第 16 轮 EMA 模型在 val（351 张）和 5 种人造偏移上的平均误差（米）。± 为 3 个种子（42、1、2）的样本标准差。',
         '后验组主口径 = 第 16 轮 EMA 模型，top-64 收敛几何中位数（取后验最大的 64 个节点，逐行 tol 1e-3 m，≤500 次，½ 规则），T = 1，不校准；回归组 = 直接输出。', '',
         '## 1. 每组 3 种子均值', '',
         '| 组 | 配置 | 干净 val | 偏移 5 种均值 | 校准后干净 | 校准后偏移 | 校准 T（42/1/2） | 解码（42/1/2） |',
         '|---|---|---|---|---|---|---|---|']
    for g in groups:
        r = G[(g, main_cal(g))]
        line = f"| {g} | {LABEL[g]} | {fmt(per_seed(g, main_cal(g), 'clean'))} | {fmt(per_seed(g, main_cal(g), 'shift_avg'))} |"
        if g in POST:
            line += (f" {fmt(per_seed(g, 'cal', 'clean'))} | {fmt(per_seed(g, 'cal', 'shift_avg'))} | "
                     f"{G[(g, 'cal')]['T_per_seed']} | {G[(g, 'cal')]['decoder_per_seed']} |")
        else:
            line += ' — | — | — | — |'
        L.append(line)
    L += ['', '后验组的其他解码（T = 1，3 种子均值，干净 / 偏移）：', '',
          '| 组 | 50 次几何中位数 | 收敛几何中位数 | 均值 | argmax |', '|---|---|---|---|---|']
    for g in [x for x in groups if x in POST]:
        L.append(f'| {g} | ' + ' | '.join(f"{G[(g, c)]['clean_mean']:.2f} / {G[(g, c)]['shift_avg_mean']:.2f}"
                                           for c in ('gm50', 'gm', 'mean', 'argmax')) + ' |')
    L += ['', '各偏移分项（主口径，3 种子均值）：', '', '| 组 | ' + ' | '.join(SHIFTS) + ' |', '|---' * (len(SHIFTS) + 1) + '|']
    for g in groups:
        L.append(f'| {g} | ' + ' | '.join(f"{G[(g, main_cal(g))][f'{k}_mean']:.2f}" for k in SHIFTS) + ' |')
    if repro:
        L += ['', '种子 42 重跑 vs 第一轮（同口径：后验组 50 次几何中位数，回归组直接输出）：', '',
              '| 组 | 第一轮干净 | 重跑干净 | 第一轮偏移 | 重跑偏移 |', '|---|---|---|---|---|']
        L += [f'| {g} | {a:.2f} | {b:.2f} | {c:.2f} | {d:.2f} |' for g, a, b, c, d in repro]

    L += ['', '## 2. 校准（只用 buffer.csv）', '',
          '每个后验模型：logits ÷ T，T ∈ {0.5, 0.7, 1, 1.4, 2, 2.8, 4}，取 buffer 上收敛几何中位数平均误差最小的 T；',
          '再在该 T 下比较 buffer 上几何中位数与均值，取更低的一种。逐个 T 的 buffer 误差见 `round2_calibration.csv`。', '',
          '| 组 | 未校准干净 | 校准后干净 | 未校准偏移 | 校准后偏移 |', '|---|---|---|---|---|']
    for g in [x for x in groups if x in POST]:
        L.append(f"| {g} | {G[(g, 'gm')]['clean_mean']:.2f} | {G[(g, 'cal')]['clean_mean']:.2f} | "
                 f"{G[(g, 'gm')]['shift_avg_mean']:.2f} | {G[(g, 'cal')]['shift_avg_mean']:.2f} |")

    L += ['', '## 3. 集成（各成员后验平均，再在 buffer 上定 T 和解码）', '',
          '| 集成 | T | 解码 | 干净 val | 偏移均值 | 得分 | T = 1 几何中位数：干净 / 偏移 |', '|---|---|---|---|---|---|---|']
    for n, v in ENS.items():
        r, r1 = summary(v['cal_E']), summary(v['T1_gm_E'])
        L.append(f"| {n} | {v['cal']['T']} | {v['cal']['decoder']} | {r['clean']:.2f} | {r['shift_avg']:.2f} | "
                 f"{r['score']:.2f} | {r1['clean']:.2f} / {r1['shift_avg']:.2f} |")

    L += ['', '## 4. 归因消融（主口径，3 种子均值，配对差值的 15 格 bootstrap 区间）', '',
          '| 比较 | 项目 | 差值（m） | 95% 区间（15 格） | 95% 区间（25 块） |', '|---|---|---|---|---|']
    for r in boot:
        if not r['label'].startswith('C'):
            L.append(f"| {r['comparison']} | {r['label']} | {r['diff_mean_m']:+.2f} | "
                     f"[{r['ci95_15cells'][0]:.2f}, {r['ci95_15cells'][1]:.2f}] | "
                     f"[{r['ci95_25blocks'][0]:.2f}, {r['ci95_25blocks'][1]:.2f}] |")

    L += ['', '## 5. 判据重判（3 种子均值的差值；阈值同 README 第 5 节；点估计判定）', '',
          'a 本轮没有重跑，C1 只和 b 比（第一轮 b 好于 a）。区间来自 val 的 15 个数据集网格，只有 15 个独立格，只能近似看。', '',
          '| 口径 | C1：b − d | C2：d − e | C3：偏移降幅 / 干净变差 |', '|---|---|---|---|']
    vz = {'pass': '过', 'fail': '不过', 'marginal': '边缘'}
    for k, cr in criteria.items():
        if not isinstance(cr, dict) or 'C1' not in cr:
            continue
        c1 = f"{cr['C1']['gap_b_minus_d_m']:.2f} m，{vz[cr['C1']['verdict']]}" if cr['C1'] else '缺组'
        c2 = f"{cr['C2']['gap_d_minus_e_m']:.2f} m，{vz[cr['C2']['verdict']]}" if cr['C2'] else '缺组'
        c3s = (f"{100 * cr['C3']['shift_reduction']:.1f}% / {cr['C3']['clean_worse_m']:+.2f} m，{vz[cr['C3']['verdict']]}"
               if cr['C3'] else '缺组')
        L.append(f'| {k} | {c1} | {c2} | {c3s} |')
    L += ['', '| 比较 | 差值（m） | 95% 区间（15 格） | 95% 区间（25 块） |', '|---|---|---|---|']
    for r in boot:
        if r['label'].startswith('C'):
            L.append(f"| {r['label']}：{r['comparison']} | {r['diff_mean_m']:+.2f} | "
                     f"[{r['ci95_15cells'][0]:.2f}, {r['ci95_15cells'][1]:.2f}] | "
                     f"[{r['ci95_25blocks'][0]:.2f}, {r['ci95_25blocks'][1]:.2f}] |")

    L += ['', '## 6. C3 口径对照（f 相对 e；过 = 偏移降幅 ≥10% 且干净变差 ≤1.5 m）', '',
          '| 来源 | 权重 | 解码 | e 干净 | f 干净 | 干净变差 | e 偏移 | f 偏移 | 偏移降幅 | C3 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    dn = {'gm50': '50 次几何中位数', 'gm': '收敛几何中位数', 'gmfull': '全支撑几何中位数', 'mean': '均值'}
    for r in c3:
        L.append(f"| {r['source']} | {r['weights']} | {dn[r['decoder']]} | {r['e_clean']:.2f} | {r['f_clean']:.2f} | "
                 f"{r['clean_worse_m']:+.2f} | {r['e_shift']:.2f} | {r['f_shift']:.2f} | {100 * r['shift_reduction']:.1f}% | "
                 f"{vz[r['verdict']]} |")

    L += ['', '## 7. 最终模型选择（README 第 10.4 节的规则）', '']
    if cpu:
        L += [f"CPU（VM，2 线程，1,989 张）：读图+预处理 {cpu['prep_s']:.1f} s，每个成员前向 {cpu['member_forward_s']:.1f} s，"
              f"每个成员加载 {cpu['member_load_s']:.1f} s，解码 {cpu['decode_s']:.1f} s；上限 {CPU_LIMIT_S:.0f} s。", '']
    L += ['| 候选 | 模型数 | T | 解码 | 干净 val | 偏移均值 | 得分 | CPU 估计（s） | 可行 | 选中 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for c in cands:
        L.append(f"| {c['candidate']} | {c['n_models']} | {c['T']} | {c['decoder']} | {c['clean_m']:.2f} | "
                 f"{c['shift_avg_m']:.2f} | {c['score_m']:.2f} | {c['cpu_est_s']:.0f} | {'是' if c['feasible'] else '否'} | "
                 f"{'是' if choice is not None and c is choice else ''} |")
    (A.out / 'round2_summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
