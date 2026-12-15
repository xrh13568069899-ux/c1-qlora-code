"""Score all expected samples; never drop missing/invalid model responses.

由老师模型测试包复制（原出自第二轮 P2 运行包，评分规则 v0.2）；只改了一处：purpose 取运行记录里的值。"""
import argparse
import collections
import json
from pathlib import Path
from common import LABELS, artifacts, dump_json, indexed, parse_response, read_json, read_jsonl, sha, write_csv


def ratio(a, b):
    return a / b if b else None


def evaluate(inputs, gold, predictions):
    items, refs, preds = indexed(inputs), indexed(gold), indexed(predictions)
    if not items or set(items) != set(refs):
        raise ValueError('输入与参考答案必须非空且样本编号完全一致')
    if set(preds) - set(items):
        raise ValueError('预测含未知样本编号，可能混用了数据版本')
    for ref in refs.values():
        if set(ref.get('labels', {})) != set(LABELS) or any(
            not (v is None or (type(v) is int and v in (0, 1))) for v in ref['labels'].values()
        ) or type(ref.get('insufficient_information')) is not bool:
            raise ValueError('参考标签应为六类0/1/null，信息不足应为布尔值')
    counts = {l: collections.Counter() for l in LABELS}
    parsed, correct, audit, errors = {}, {}, [], []
    invalid_count = missing_count = exact_n = exact_hits = info_hits = 0
    quotes_supported = positive_claims = decisive_cells = known_cells = total_unknown = 0
    for sid, item in items.items():
        ref = refs[sid]
        p = preds.get(sid)
        if p is None:
            obj, error = None, '缺少预测'
            missing_count += 1
        else:
            obj, error = parse_response(p.get('raw_response'))
        if obj is None:
            invalid_count += 1
        parsed[sid] = obj
        full_ref = all(v is not None for v in ref['labels'].values())
        is_correct = obj is not None and all(obj['labels'][l] == ref['labels'][l] for l in LABELS)
        correct[sid] = bool(full_ref and is_correct)
        if full_ref:
            exact_n += 1
            exact_hits += correct[sid]
        info_hits += bool(obj is not None and obj['insufficient_information'] == ref['insufficient_information'])
        row_errors = []
        for label in LABELS:
            y = ref['labels'][label]
            pred = obj['labels'][label] if obj else '?'
            c = counts[label]
            if y is None:
                c['gold_unknown'] += 1
                total_unknown += 1
            else:
                known_cells += 1
                c['known'] += 1
                if pred in (0, 1):
                    decisive_cells += 1
                else:
                    c['abstain_or_invalid'] += 1
                if y == 1:
                    c['positive_support'] += 1
                    c['tp' if pred == 1 else 'fn'] += 1
                elif pred == 1:
                    c['fp'] += 1
                elif pred == 0:
                    c['tn'] += 1
                if pred != y:
                    row_errors.append(f'{label}:参考{y}/预测{pred}')
            if obj is not None and obj['labels'][label] == 1:
                positive_claims += 1
                qs = obj['evidence'][label]
                quote_ok = bool(qs) and all(q in item['text'] for q in qs)
                quotes_supported += quote_ok
            if y == 1 or (obj is not None and obj['labels'][label] == 1):
                qs = obj['evidence'][label] if obj else []
                audit.append({'样本编号': sid, '事件编号': item['event_id'], '类别': label,
                              '文本': item['text'], '参考标签': '?' if y is None else y,
                              '模型标签': pred, '模型原文依据': '\n'.join(qs),
                              '引用均在原文中': int(bool(qs) and all(q in item['text'] for q in qs)),
                              '人工判断支持标签': '', '审核人': '', '备注': ''})
        if error or row_errors:
            errors.append({'sample_id': sid, 'format_error': error, 'label_errors': row_errors})
    per_class = {}
    for label, c in counts.items():
        support = c['positive_support']
        precision = c['tp'] / (c['tp'] + c['fp']) if c['tp'] + c['fp'] else (0.0 if support else None)
        recall = c['tp'] / support if support else None
        f1 = 2 * c['tp'] / (2 * c['tp'] + c['fp'] + c['fn']) if support else None
        per_class[label] = {k: c[k] for k in ('known', 'gold_unknown', 'positive_support', 'tp', 'fp', 'fn', 'tn', 'abstain_or_invalid')}
        per_class[label].update(precision=precision, recall=recall, f1=f1)
    covered = [m['f1'] for m in per_class.values() if m['f1'] is not None]
    tp = sum(c['tp'] for c in counts.values())
    fp = sum(c['fp'] for c in counts.values())
    fn = sum(c['fn'] for c in counts.values())
    events = collections.defaultdict(list)
    for item in items.values():
        events[item['event_id']].append(item)
    pair_n = stable_hits = pair_known = pair_correct = 0
    for eid, pair in events.items():
        if len(pair) != 2 or {p['view'] for p in pair} != {'A', 'B'}:
            raise ValueError(f'{eid}: 双视角必须恰好有A/B各一条')
        pair_n += 1
        a, b = (p['sample_id'] for p in pair)
        pa, pb = parsed[a], parsed[b]
        # Two abstentions or two invalid responses never count as decisive consistency.
        stable_hits += bool(pa and pb and all(pa['labels'][l] in (0, 1) and pb['labels'][l] in (0, 1)
                                             and pa['labels'][l] == pb['labels'][l] for l in LABELS))
        ga, gb = refs[a]['labels'], refs[b]['labels']
        if all(v is not None for v in ga.values()) and ga == gb:
            pair_known += 1
            pair_correct += bool(correct[a] and correct[b])
    independent_events = len({i['source_event_id'] for i in items.values()})
    warnings = []
    if len(covered) != 6:
        warnings.append('六类未全部有正例，六类Macro-F1留空；仅报告已覆盖类别均值，不作跨数据集比较')
    if pair_known < pair_n:
        warnings.append('含未决参考标签或A/B参考标签不一致的事件，未纳入“两版均正确”的分母；数量已报告')
    warnings.append('按文本计算的指标包含同一事件的两个版本；独立事件数另报，不能把文本数当独立样本数')
    report = {'purpose': 'pilot_development_not_final_test', 'samples_expected': len(items),
              'samples_received': len(preds), 'missing_predictions': missing_count,
              'invalid_or_missing_predictions': invalid_count,
              'invalid_or_missing_rate': invalid_count / len(items),
              'independent_source_events': independent_events,
              'fully_known_reference_samples': exact_n, 'exact_label_accuracy': ratio(exact_hits, exact_n),
              'known_label_cells': known_cells, 'gold_unknown_cells': total_unknown,
              'decisive_label_coverage': ratio(decisive_cells, known_cells),
              'known_cell_accuracy': ratio(sum(c['tp'] + c['tn'] for c in counts.values()), known_cells),
              'per_class': per_class, 'macro_f1_six_classes': sum(covered) / 6 if len(covered) == 6 else None,
              'covered_class_count': len(covered), 'covered_classes_mean_f1_diagnostic_only': ratio(sum(covered), len(covered)),
              'micro_f1': ratio(2 * tp, 2 * tp + fp + fn),
              'information_status_accuracy': info_hits / len(items),
              'pair_metrics': {'pairs': pair_n, 'decisive_consistent_pairs': stable_hits,
                               'decisive_consistency_rate': ratio(stable_hits, pair_n),
                               'fully_known_equal_reference_pairs': pair_known,
                               'both_correct_pairs': pair_correct, 'both_correct_rate': ratio(pair_correct, pair_known)},
              'evidence': {'predicted_positive_labels': positive_claims,
                           'nonempty_verbatim_evidence_labels': quotes_supported,
                           'verbatim_evidence_rate': ratio(quotes_supported, positive_claims),
                           'semantic_support': '待人工审核，原文引用匹配不等于证据充分'},
              'warnings': warnings, 'errors': errors}
    return report, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--gold', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('评分目录已存在，请用新目录')
    report, audit = evaluate(read_jsonl(args.inputs), read_jsonl(args.gold), read_jsonl(args.predictions))
    run_path = args.predictions.parent / 'run_manifest.json'
    if run_path.exists():
        run = read_json(run_path)
        if run.get('inputs_sha256') != sha(args.inputs):
            raise ValueError('预测记录与当前输入哈希不同，请检查是否混用数据版本')
        if run.get('predictions_sha256') and run['predictions_sha256'] != sha(args.predictions):
            raise ValueError('预测文件与运行记录哈希不同，请检查是否被改写')
        report['run_status'] = run.get('status')
        report['purpose'] = run.get('purpose', report['purpose'])
        report['run_protocol_sha256'] = run.get('protocol_sha256')
    data_path = args.inputs.parent / 'data_manifest.json'
    if data_path.exists():
        data = read_json(data_path)
        report['annotation_mode'] = data.get('annotation_mode')
        report['data_protocol_sha256'] = data.get('protocol_sha256')
    report['current_protocol_sha256'] = artifacts()
    if run_path.exists() and run.get('protocol_sha256') != report['current_protocol_sha256']:
        report['warnings'].append('当前规则/脚本与预测运行时版本不同；本次评分需单独标记，不与旧版直接合并')
    report['sha256'] = {'inputs': sha(args.inputs), 'gold': sha(args.gold), 'predictions': sha(args.predictions),
                        'score_script': sha(__file__)}
    args.out.mkdir(parents=True)
    dump_json(args.out / 'metrics.json', report)
    write_csv(args.out / 'evidence_review.csv', ['样本编号', '事件编号', '类别', '文本', '参考标签', '模型标签',
              '模型原文依据', '引用均在原文中', '人工判断支持标签', '审核人', '备注'], audit)
    write_csv(args.out / 'per_class.csv', ['类别', 'known', 'gold_unknown', 'positive_support', 'tp', 'fp', 'fn',
              'tn', 'abstain_or_invalid', 'precision', 'recall', 'f1'],
              [dict(类别=l, **m) for l, m in report['per_class'].items()])
    print(json.dumps({k: report[k] for k in ('samples_expected', 'independent_source_events',
                     'macro_f1_six_classes', 'exact_label_accuracy', 'invalid_or_missing_rate')}, ensure_ascii=False, indent=2))
    print('证据是否充分，仍需人工填写 evidence_review.csv。')


if __name__ == '__main__':
    main()
