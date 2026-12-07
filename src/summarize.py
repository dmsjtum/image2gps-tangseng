"""Summary tables and the pre-registered verdicts (json/numpy only; runs on the VM or locally).

usage: python summarize.py <results_dir>   -> summary.md, summary.csv, criteria.json
Rules are the ones written in README.md before the full run; do not edit them after seeing results.
"""
import csv, json, sys
from pathlib import Path

SHIFTS = ['night', 'dusk', 'fog', 'blur_jpeg', 'overcast']
ORDER = ['a', 'b', 'c', 'd', 'e', 'f', 'fR', 'g']
REF_TEAMMATE_M = 38.8   # teammate ResNet-18, epoch 5 of 16 picked on val


def criteria(R, sel):
    """C1 posterior head (geo-median) vs better of a/b; C2 ConvNeXt vs ResNet-18 with the same head;
    C3 strong augmentation (f vs e). All on EMA-final models, clean val unless stated."""
    cm = lambda g: R[g]['final_ema']['clean']['mean_m']
    sa = lambda g: R[g]['final_ema']['shift_avg_mean_m']
    out = {}
    if sel and all(g in R for g in ('a', 'b', sel)):
        gap = min(cm('a'), cm('b')) - cm(sel)
        out['C1_posterior_vs_regression'] = {
            'posterior_group': sel, 'better_regression': min(('a', 'b'), key=cm), 'gap_m': gap,
            'verdict': '过' if gap >= 3 else ('不过' if gap < 1 else '边缘（1–3 m，未达"过"）')}
    if sel and 'e' in R and sel in R:
        gap = cm(sel) - cm('e')
        out['C2_convnext_vs_resnet18'] = {'pair': f'e vs {sel}', 'gap_m': gap, 'verdict': '过' if gap >= 3 else '不过'}
    if 'e' in R and 'f' in R:
        rel = (sa('e') - sa('f')) / sa('e')
        dclean = cm('f') - cm('e')
        out['C3_strong_aug'] = {'shift_avg_reduction': rel, 'clean_change_m': dclean,
                                'verdict': '过' if (rel >= 0.10 and dclean <= 1.5) else '不过'}
    return out


def summarize(out):
    out = Path(out)
    R = {g: json.loads((out / f'results_{g}.json').read_text()) for g in ORDER if (out / f'results_{g}.json').exists()}
    boot = json.loads((out / 'bootstrap.json').read_text()) if (out / 'bootstrap.json').exists() else {}
    sel = boot.get('selected_posterior_group')
    rows = []
    for g, r in R.items():
        fe, c = r['final_ema'], r['final_ema']['clean']
        row = {'group': g, 'arch': r['arch'], 'head': r['head'], 'aug': r['aug'],
               'clean_mean_m': c['mean_m'], 'clean_median_m': c['median_m'], 'clean_p90_m': c['p90_m'],
               'within_25m': c['within_25m'], 'slope_ew': c['slope_ew'], 'slope_ns': c['slope_ns']}
        row.update({f'{s}_mean_m': fe[s]['mean_m'] for s in SHIFTS})
        row['shift_avg_mean_m'] = fe['shift_avg_mean_m']
        dm = c.get('decoders_mean_m', {})
        row.update({'dec_geomedian_m': dm.get('geomedian'), 'dec_mean_m': dm.get('mean'), 'dec_argmax_m': dm.get('argmax'),
                    'spearman_selfreport': c.get('spearman_selfreport_vs_error')})
        row['raw_final_clean_m'] = r.get('final_raw', {}).get('clean', {}).get('mean_m')
        be = r.get('best_epoch_by_val', {})
        row['best_val_epoch_raw'] = be.get('raw', {}).get('epoch')
        row['best_val_raw_m'] = be.get('raw', {}).get('mean_m')
        row['best_val_epoch_ema'] = be.get('ema', {}).get('epoch')
        row['best_val_ema_m'] = be.get('ema', {}).get('mean_m')
        row['train_seconds'] = r.get('train_seconds')
        rows.append(row)
    with open(out / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    crit = criteria(R, sel)
    (out / 'criteria.json').write_text(json.dumps(crit, indent=1, ensure_ascii=False))

    f1 = lambda v, d=1: '' if v is None else f'{v:.{d}f}'
    L = ['# 第一轮筛选汇总（EMA 最终模型 = 主数字；种子 42；固定轮数）', '',
         f"后验头选定（c/d 中干净 val 几何中位数更低者）：**{sel}**", '',
         '## 干净 val', '', '| 组 | 主干 | 头 | 增强 | 平均 | 中位数 | P90 | ≤25 m | 斜率东西 | 斜率南北 | 训练 s |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {r['group']} | {r['arch']} | {r['head']} | {r['aug']} | {f1(r['clean_mean_m'])} | {f1(r['clean_median_m'])} | "
                 f"{f1(r['clean_p90_m'])} | {f1(100 * r['within_25m'], 0)}% | {f1(r['slope_ew'], 2)} | {f1(r['slope_ns'], 2)} | "
                 f"{f1(r['train_seconds'], 0)} |")
    L += ['', '## 人造偏移（平均误差，米）', '', '| 组 | ' + ' | '.join(SHIFTS) + ' | 5 种均值 |',
          '|---|' + '---|' * (len(SHIFTS) + 1)]
    for r in rows:
        L.append(f"| {r['group']} | " + ' | '.join(f1(r[f'{s}_mean_m']) for s in SHIFTS) + f" | {f1(r['shift_avg_mean_m'])} |")
    L += ['', '## 后验组：三种解码（干净 val 平均，米）与自报误差 Spearman', '',
          '| 组 | 几何中位数 | 均值 | argmax | Spearman(E_p‖c−x̂‖, 实际误差) |', '|---|---|---|---|---|']
    for r in rows:
        if r['dec_geomedian_m'] is not None:
            L.append(f"| {r['group']} | {f1(r['dec_geomedian_m'])} | {f1(r['dec_mean_m'])} | {f1(r['dec_argmax_m'])} | "
                     f"{f1(r['spearman_selfreport'], 3)} |")
    L += ['', f'## EMA 与非 EMA、按 val 挑轮（只作与队友 {REF_TEAMMATE_M} m 对照）', '',
          '| 组 | EMA 第末轮（主） | 非 EMA 第末轮 | 按 val 最好轮 非 EMA（轮次） | 按 val 最好轮 EMA（轮次） |', '|---|---|---|---|---|']
    for r in rows:
        if r['raw_final_clean_m'] is not None:
            L.append(f"| {r['group']} | {f1(r['clean_mean_m'])} | {f1(r['raw_final_clean_m'])} | "
                     f"{f1(r['best_val_raw_m'])}（{r['best_val_epoch_raw']}） | {f1(r['best_val_ema_m'])}（{r['best_val_epoch_ema']}） |")
    L += ['', '## 配对 bootstrap（按 20 m 网格块重抽样，差值 = 前者 − 后者，负数表示前者更好）', '',
          '| 比较 | 差值均值 m | 95% 区间 | 块数 | 次数 |', '|---|---|---|---|---|']
    for k, v in boot.get('comparisons', {}).items():
        L.append(f"| {k} | {f1(v['diff_mean_m'], 2)} | [{f1(v['ci95_lo_m'], 2)}, {f1(v['ci95_hi_m'], 2)}] | {v['n_blocks']} | {v['n_boot']} |")
    L += ['', '## 预登记判据（规则见 README，事后不改）', '']
    for k, v in crit.items():
        L.append(f"- **{k}**：{v['verdict']}　" + '，'.join(f'{a}={b:.3f}' if isinstance(b, float) else f'{a}={b}'
                                                       for a, b in v.items() if a != 'verdict'))
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    return crit


if __name__ == '__main__':
    summarize(sys.argv[1])
