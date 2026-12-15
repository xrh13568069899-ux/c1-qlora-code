"""把各批老师标签整理成训练集（A 组、AB 组两份），只用标准库，在本机运行。

用法（每批给一对文件：老师模型的输入文件、定稿后的老师标签）：
  python3 -E scripts/prepare_train.py --out data/train/v1 \
      --batch ../c1-teacher-deepseek-20261212/data/batch01/inputs.jsonl \
              ../../03_数据与标注/正式数据/批次01/老师标签/<定稿>.jsonl \
      --batch ...

检查：
- 标签状态必须是抽检后定稿的；状态里带“待抽检”的整批拒绝，除非加 --allow-unchecked（只用于冒烟测试，
  数据清单会写明，正式实验不能用）。
- 输出必须合法：六类 0/1（含 “?” 的样本剔除并记录），依据是原文连续片段，A/B 两条都在。
- 和开发集、测试集隔离：事件编号不能重合，文本没有 10 字以上的连续重合。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABELS, ROOT, dump_json, indexed, read_jsonl, sha, target_json, validate_evidence, write_jsonl  # noqa: E402


def grams(text, n=10):
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch', nargs=2, action='append', required=True, metavar=('INPUTS', 'LABELS'))
    ap.add_argument('--allow-unchecked', action='store_true')
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} 已存在，换一个版本号')

    held = read_jsonl(ROOT / 'data/split/dev.inputs.jsonl') + read_jsonl(ROOT / 'data/split/test.inputs.jsonl')
    held_events = {r['event_id'] for r in held}
    held_grams = set()
    for r in held:
        held_grams |= grams(r['text'])

    rows, dropped, sources, unchecked = [], [], [], False
    for inp_path, lab_path in args.batch:
        inputs, labels = indexed(read_jsonl(inp_path)), indexed(read_jsonl(lab_path))
        if set(inputs) != set(labels):
            raise SystemExit(f'{lab_path}: 样本编号和输入文件不一致')
        status = {r.get('status', '') for r in labels.values()}
        if any('待抽检' in s for s in status):
            if not args.allow_unchecked:
                raise SystemExit(f'{lab_path}: 标签还没抽检定稿（{status}）。冒烟测试可加 --allow-unchecked')
            unchecked = True
        sources.append({'inputs': str(inp_path), 'inputs_sha256': sha(inp_path),
                        'labels': str(lab_path), 'labels_sha256': sha(lab_path), 'status': sorted(status)})
        for sid in sorted(inputs):
            x, y = inputs[sid], labels[sid]
            if x['event_id'] in held_events:
                raise SystemExit(f'{sid}: 事件编号和开发集或测试集重合')
            hit = grams(x['text']) & held_grams
            if hit:
                raise SystemExit(f'{sid}: 和开发集或测试集有 10 字以上重合：{sorted(hit)[0]}')
            if not y.get('valid', True) or any(y['labels'][l] not in (0, 1) for l in LABELS):
                dropped.append({'sample_id': sid, 'reason': '老师输出无效或含 ?'})
                continue
            try:
                validate_evidence(y['labels'], y['evidence'], x['text'])
            except ValueError as e:
                dropped.append({'sample_id': sid, 'reason': f'依据不合规：{e}'})
                continue
            if y['insufficient_information'] and any(y['labels'][l] for l in LABELS):
                dropped.append({'sample_id': sid, 'reason': '信息不足却标了类别'})
                continue
            rows.append({'sample_id': sid, 'event_id': x['event_id'], 'view': x['view'], 'text': x['text'],
                         'target': target_json(y)})

    # 一个事件只要有一条被剔除，两组都去掉整个事件，保证 A 组和 AB 组用的是同一批事件
    bad_events = {r['sample_id'].rsplit('-', 1)[0] for r in dropped}
    by_event = {}
    for r in rows:
        by_event.setdefault(r['event_id'], {})[r['view']] = r
    keep = sorted(e for e, v in by_event.items() if e not in bad_events and set(v) == {'A', 'B'})
    missing_pair = sorted(e for e, v in by_event.items() if e not in bad_events and set(v) != {'A', 'B'})
    a_rows = [by_event[e]['A'] for e in keep]
    ab_rows = [by_event[e][v] for e in keep for v in ('A', 'B')]

    args.out.mkdir(parents=True)
    write_jsonl(args.out / 'train_A.jsonl', a_rows)
    write_jsonl(args.out / 'train_AB.jsonl', ab_rows)
    tgt = {e: json.loads(by_event[e]['A']['target']) for e in keep}
    pos = {l: sum(tgt[e]['labels'][l] for e in keep) for l in LABELS}
    pos['无冲突'] = sum(1 for e in keep if not any(tgt[e]['labels'].values()) and not tgt[e]['insufficient_information'])
    pos['信息不足'] = sum(1 for e in keep if tgt[e]['insufficient_information'])
    manifest = {'events': len(keep), 'train_A_rows': len(a_rows), 'train_AB_rows': len(ab_rows),
                'includes_unchecked_labels': unchecked,
                'for_formal_experiment': not unchecked,
                'positive_events_per_class': pos,
                'dropped_samples': dropped, 'events_removed_with_dropped': sorted(bad_events),
                'events_missing_A_or_B': missing_pair, 'sources': sources,
                'outputs_sha256': {p.name: sha(p) for p in (args.out / 'train_A.jsonl', args.out / 'train_AB.jsonl')},
                'isolation_check': '与 data/split 的开发集、测试集：事件编号不重合，无 10 字以上连续重合（已检查）'}
    dump_json(args.out / 'data_manifest.json', manifest)
    print(f'事件 {len(keep)}；A 组 {len(a_rows)} 条，AB 组 {len(ab_rows)} 条；剔除样本 {len(dropped)}')
    print('各类正例事件数：', pos)
    if unchecked:
        print('注意：含未抽检的标签，只能用于冒烟测试')


if __name__ == '__main__':
    main()
