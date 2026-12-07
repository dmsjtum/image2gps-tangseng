"""Backbone comparison (TASK_backbone_1205.md 判据 = README section 13), numpy only. Decoding rule for every model:
posterior mean; T from {0.5, 0.7, 1.0, 1.4, 2.0} with the lowest 3-seed average buffer error (ties: smaller T); val
at that T. Main numbers: 3-seed averages of val clean and of the 5-shift average. Pass = clean <= 29.11 m, shift
<= 31.98 m, CPU estimate <= 420 s and, for dinov2s, the equivalence gate. Report only: arm - f with paired 15-cell
bootstrap 95 % CIs on seed-averaged per-image errors (README 10.5), and f + arm (per seed the posterior average of the
two models, one T for both, chosen by the same rule). Writes --out (summary.md); last line 'STAGE3 <arm> <T>' or
'STAGE3 none'."""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geo
from analyze_round2 import post, SHIFTS, SETS, SEEDS

T_GRID = [0.5, 0.7, 1.0, 1.4, 2.0]
CLEAN_MAX, SHIFT_MAX, CPU_MAX = 29.11, 31.98, 420.0
ARCH = {'f': 'convnext_tiny', 'effv2s': 'efficientnet_v2_s', 'dinov2s': 'dinov2_vits14'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, required=True, help='results/round2/runs (f, the arms, meta.npz)')
    ap.add_argument('--bb', type=Path, required=True, help='results/backbone_1205 (equivalence.txt, cpu_estimate.json)')
    ap.add_argument('--common', type=Path, required=True, help='teammate project_a (common.distances)')
    ap.add_argument('--arms', default='dinov2s,effv2s')
    ap.add_argument('--out', type=Path, required=True)
    A = ap.parse_args()
    sys.path.append(str(A.common))
    from common import distances
    meta = np.load(A.runs / 'meta.npz')
    true = {'val': meta['val_ll'], 'buffer': meta['buffer_ll']}
    C, cells = meta['nodes_train'], geo.cell_ids(meta['val_group'])
    arms = [g for g in A.arms.split(',') if all((A.runs / f'{g}_s{s}.npz').exists() for s in SEEDS)]
    Z = {(g, s): np.load(A.runs / f'{g}_s{s}.npz') for g in ['f'] + arms for s in SEEDS}

    def err(zs, T, key, which='val'):
        return distances(geo.to_latlon(geo.post_mean(post([z[f'ema_{key}'] for z in zs], T), C)), true[which])

    def rule(members):   # members: g -> the models of one seed
        buf = {T: float(np.mean([err(members(s), T, 'buffer', 'buffer').mean() for s in SEEDS])) for T in T_GRID}
        T = min(T_GRID, key=lambda t: buf[t])
        E = [{k: err(members(s), T, k) for k in SETS} for s in SEEDS]
        img = {'clean': np.mean([e['clean'] for e in E], 0),
               'shift': np.mean([np.mean([e[k] for k in SHIFTS], 0) for e in E], 0)}
        per = [(float(e['clean'].mean()), float(np.mean([e[k].mean() for k in SHIFTS]))) for e in E]
        return {'T': T, 'buffer': buf, 'clean': float(img['clean'].mean()), 'shift': float(img['shift'].mean()),
                'per_seed': per, 'img': img}

    cpu = json.loads((A.bb / 'cpu_estimate.json').read_text())['estimate_s']
    eq = A.bb / 'equivalence.txt'
    gate = eq.exists() and 'threshold 0.0001: PASS' in eq.read_text()
    R = {'f': rule(lambda s: [Z[('f', s)]])}
    ens, checks = {}, {}
    for g in arms:
        R[g] = rule(lambda s, g=g: [Z[(g, s)]])
        for k in ('clean', 'shift'):
            b = geo.paired_block_bootstrap(R[g]['img'][k] - R['f']['img'][k], cells)
            R[g][f'd_{k}'] = (b['diff_mean_m'], b['ci95_lo_m'], b['ci95_hi_m'], b['n_blocks'])
        checks[g] = {f'clean {R[g]["clean"]:.2f} <= {CLEAN_MAX}': R[g]['clean'] <= CLEAN_MAX,
                     f'shift {R[g]["shift"]:.2f} <= {SHIFT_MAX}': R[g]['shift'] <= SHIFT_MAX,
                     f'CPU {cpu[ARCH[g]]:.1f} s <= {CPU_MAX:.0f} s': cpu[ARCH[g]] <= CPU_MAX}
        if g == 'dinov2s':
            checks[g]['等价性闸门 PASS'] = gate
        ens[g] = rule(lambda s, g=g: [Z[('f', s)], Z[(g, s)]])
    ok = [g for g in arms if all(checks[g].values())]
    win = min(ok, key=lambda g: R[g]['clean'] + R[g]['shift']) if ok else None

    yn = lambda v: '过' if v else '不过'
    L = ['# 主干对比结果（TASK_backbone_1205.md；判据原文见 README 第 13 节）', '',
         '解码：后验均值；T 在 buffer 上从 {0.5, 0.7, 1.0, 1.4, 2.0} 中取 3 个种子平均误差最小的，val 用同一 T。'
         '误差单位 m，为 3 个种子平均；shift = 5 种合成偏移的平均。', '',
         '| 模型 | T | clean | shift | (clean+shift)/2 | CPU 折算 (s) | 结论 |', '|---|---|---|---|---|---|---|']
    for g in ['f'] + arms:
        r = R[g]
        verdict = '现状（负责人复算：T = 0.7，31.11 / 33.98）' if g == 'f' else ('过线' if g in ok else '不过线')
        L.append(f"| {g} | {r['T']} | {r['clean']:.2f} | {r['shift']:.2f} | {(r['clean'] + r['shift']) / 2:.2f} | "
                 f"{cpu[ARCH[g]]:.1f} | {verdict} |")
    L += ['', '## 判据结论', '']
    L += [f'- {g}：' + '；'.join(f'{k}：{yn(v)}' for k, v in checks[g].items()) + f" → {'过线' if g in ok else '不过线'}"
          for g in arms]
    L += [f'- 等价性闸门：{"PASS" if gate else "未过或未跑"}（{eq.name}）；没跑完 3 个种子的臂：'
          f'{", ".join(g for g in A.arms.split(",") if g not in arms) or "无"}']
    L += [f'- 选择：{win}（第 3 阶段用 T = {R[win]["T"]} 重训）' if win else '- 选择：两臂都不过线，保持现在的提交包，不再改。']
    L += ['', '## 仅报告（不作判据）', '', '与 f 的差值（臂 − f，负数 = 更好），配对 bootstrap 2,000 次，val 15 格：', '',
          '| 比较 | Δclean [95% CI] | Δshift [95% CI] |', '|---|---|---|']
    for g in arms:
        c, s = R[g]['d_clean'], R[g]['d_shift']
        L.append(f'| {g} − f | {c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}] | {s[0]:+.2f} [{s[1]:+.2f}, {s[2]:+.2f}] |')
    L += ['', 'f + 该臂：每个种子把 f 和该臂两个模型的后验平均，两者共用一个 T（同一规则在 buffer 上选），'
          '均值解码，再对 3 个种子平均：', '', '| 模型 | T | clean | shift |', '|---|---|---|---|']
    L += [f"| f + {g} | {e['T']} | {e['clean']:.2f} | {e['shift']:.2f} |" for g, e in ens.items()]
    L += ['', '## 每个种子（选定 T 下）', '', '| 模型 | 种子 | clean | shift |', '|---|---|---|---|']
    L += [f'| {g} | {s} | {c:.2f} | {h:.2f} |' for g in ['f'] + arms for s, (c, h) in zip(SEEDS, R[g]['per_seed'])]
    L += ['', '## buffer 上的 T 表（3 个种子平均误差，m）', '', '| 模型 | ' + ' | '.join(map(str, T_GRID)) + ' |',
          '|---|' + '---|' * len(T_GRID)]
    L += [f'| {n} | ' + ' | '.join(f'{r["buffer"][T]:.2f}' for T in T_GRID) + ' |'
          for n, r in list(R.items()) + [(f'f + {g}', e) for g, e in ens.items()]]
    A.out.write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    print(f'STAGE3 {win} {R[win]["T"]}' if win else 'STAGE3 none', flush=True)


if __name__ == '__main__':
    main()
