"""汇总测试集结果：每组（多种子）的均值和标准差，加上按事件配对的 bootstrap 比较。只用标准库。

  python scripts/summarize.py --runs runs
  python scripts/summarize.py --runs runs --split test_t1   # 新测试集补测后，输出 summary_test_t1.md

读 runs/score/<名字>/metrics.json 和 runs/infer/<名字>/predictions.jsonl。输出 runs/summary.json、runs/summary.md。
bootstrap：每次有放回地抽事件（A/B 两条一起抽），在同一批抽样上算两组的 Macro-F1（多种子的组取种子平均），
看差值的 95% 区间。差值区间不含 0，才说两组有差别。
"""
import argparse
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABELS, ROOT, dump_json, indexed, parse_response, read_json, read_jsonl  # noqa: E402

METRICS = [('macro_f1_six_classes', 'Macro-F1'), ('exact_label_accuracy', '整条全对'),
           ('micro_f1', 'Micro-F1'), ('information_status_accuracy', '信息不足判断'),
           ('invalid_or_missing_rate', '无效输出')]


def pair(m, k):
    return (m.get('pair_metrics') or {}).get(k)


def macro_f1(gold, preds, sids):
    f1s = []
    for l in LABELS:
        tp = fp = fn = 0
        for s in sids:
            g = gold[s]['labels'][l]
            p = preds.get(s)
            pv = p['labels'][l] if p else None
            if g == 1 and pv == 1:
                tp += 1
            elif g == 1:
                fn += 1
            elif g == 0 and pv == 1:
                fp += 1
        if tp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else 0.0


def load_preds(runs, name):
    rows = read_jsonl(runs / 'infer' / name / 'predictions.jsonl')
    out = {}
    for r in rows:
        obj, _ = parse_response(r.get('raw_response'))
        out[r['sample_id']] = obj
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=Path, default=ROOT / 'runs')
    ap.add_argument('--split', default='test', help='汇总哪个测试集：test（默认）或补测的新测试集，如 test_t1')
    args = ap.parse_args()
    split = args.split
    cfg = read_json(ROOT / 'config/experiment.json')
    gold = indexed(read_jsonl(ROOT / f'data/split/{split}.gold.jsonl'))
    events = {}
    for sid in gold:
        events.setdefault(sid.rsplit('-', 1)[0], []).append(sid)
    ev_ids = sorted(events)

    groups = {'B0_p2': [f'B0_p2-{split}'], 'B1_rules_v12': [f'B1_rules_v12-{split}']}
    for cond in cfg['train']['conditions']:
        names = sorted(p.name for p in (args.runs / 'score').glob(f'{cond}-s*-{split}'))
        if names:
            groups[cond] = names
    groups = {g: [n for n in ns if (args.runs / 'score' / n / 'metrics.json').exists()] for g, ns in groups.items()}
    groups = {g: ns for g, ns in groups.items() if ns}

    table = {}
    for g, names in groups.items():
        ms = [read_json(args.runs / 'score' / n / 'metrics.json') for n in names]
        row = {'runs': names}
        for k, _ in METRICS:
            vals = [m.get(k) for m in ms if m.get(k) is not None]
            row[k] = {'mean': statistics.mean(vals) if vals else None,
                      'sd': statistics.stdev(vals) if len(vals) > 1 else None, 'values': vals}
        for k in ('decisive_consistency_rate', 'both_correct_rate'):
            vals = [pair(m, k) for m in ms if pair(m, k) is not None]
            row[k] = {'mean': statistics.mean(vals) if vals else None,
                      'sd': statistics.stdev(vals) if len(vals) > 1 else None, 'values': vals}
        sel = []
        for n in names:
            sp = args.runs / 'select' / (n[:-len(f'-{split}')] + '.json')
            if sp.exists():
                sel.append(read_json(sp)['chosen']['stage'])
        row['chosen_stages'] = sel
        hw = set()
        for n in names:
            rm = args.runs / 'infer' / n / 'run_manifest.json'
            if rm.exists():
                r = read_json(rm)
                hw.add(f"{r.get('gpu')} / {r.get('compute_dtype')}")
        row['hardware'] = sorted(hw)
        table[g] = row

    preds = {g: [load_preds(args.runs, n) for n in names] for g, names in groups.items()}
    bs = cfg['bootstrap']
    rng = random.Random(bs['seed'])
    pairs = [(a, b) for a, b in (('AB', 'A'), ('A', 'B0_p2'), ('AB', 'B0_p2'), ('A', 'B1_rules_v12'),
                                 ('AB', 'B1_rules_v12'), ('B1_rules_v12', 'B0_p2')) if a in preds and b in preds]
    diffs = {f'{a} − {b}': [] for a, b in pairs}
    for _ in range(bs['iterations']):
        sids = [s for e in (rng.choice(ev_ids) for _ in ev_ids) for s in events[e]]
        score = {g: statistics.mean(macro_f1(gold, p, sids) for p in ps) for g, ps in preds.items()}
        for a, b in pairs:
            diffs[f'{a} − {b}'].append(score[a] - score[b])
    comp = {}
    for k, v in diffs.items():
        v = sorted(v)
        comp[k] = {'mean_diff': statistics.mean(v), 'ci95': [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]],
                   'share_above_zero': sum(x > 0 for x in v) / len(v)}

    suffix = '' if split == 'test' else f'_{split}'
    dump_json(args.runs / f'summary{suffix}.json', {'split': split, 'test_events': len(ev_ids), 'test_texts': len(gold), 'groups': table,
                                           'hardware_consistent': len({h for r in table.values() for h in r['hardware']}) <= 1,
                                           'bootstrap': {'config': bs, 'comparisons': comp}})
    fmt = lambda x: '—' if x is None else f'{100 * x:.1f}'
    all_hw = sorted({h for row in table.values() for h in row['hardware']})
    hw_line = ('显卡 / 精度：' + '；'.join(all_hw)) if len(all_hw) <= 1 else \
        ('**注意：各组用的显卡或精度不一致（' + '；'.join(all_hw) + '），组间比较不成立，要在同一种显卡上重跑。**')
    lines = [f'# 测试集 {split} 结果（{len(ev_ids)} 个事件、{len(gold)} 条文本）', '', hw_line, '',
             '| 组 | 运行数 | ' + ' | '.join(t for _, t in METRICS) + ' | A/B 判断一致 | 两版都对 | 选中阶段 |',
             '|' + ' --- |' * (len(METRICS) + 5)]
    for g, row in table.items():
        cells = []
        for k in [k for k, _ in METRICS] + ['decisive_consistency_rate', 'both_correct_rate']:
            m, sd = row[k]['mean'], row[k]['sd']
            cells.append(fmt(m) + (f' ± {100 * sd:.1f}' if sd is not None else ''))
        lines.append(f'| {g} | {len(row["runs"])} | ' + ' | '.join(cells) + f' | {row["chosen_stages"] or "—"} |')
    lines += ['', '数值是百分数；± 后是种子间标准差。', '',
              f'## 按事件配对的 bootstrap（{bs["iterations"]} 次，Macro-F1 差值）', '',
              '| 比较 | 平均差值 | 95% 区间 | 差值 > 0 的比例 |', '| --- | --- | --- | --- |']
    for k, c in comp.items():
        lines.append(f'| {k} | {100 * c["mean_diff"]:+.1f} | [{100 * c["ci95"][0]:+.1f}, {100 * c["ci95"][1]:+.1f}] | '
                     f'{100 * c["share_above_zero"]:.0f}% |')
    if split == 'test':
        lines += ['', '区间不含 0 才说有差别。测试集的事件是写规则时参考过的：直接用规则当提示词的 B1 分数会偏高；'
                  '微调组的训练标签由用规则当提示词的老师模型给出，也间接受影响，但 A、AB 两组受到的影响相同，组间比较仍然公平。']
    else:
        lines += ['', f'区间不含 0 才说有差别。{split} 是规则定稿、模型训练完之后新写的事件，没有参与规则修订和选阶段。']
    (args.runs / f'summary{suffix}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
