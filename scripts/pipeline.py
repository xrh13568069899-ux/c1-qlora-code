"""一条命令跑完整个实验，可中断后重跑（已完成的步骤自动跳过）。

  python scripts/pipeline.py --data data/train/v1                 # 全部：基线 + 训练 + 选阶段 + 测试 + 汇总
  python scripts/pipeline.py --only baselines                       # 只跑两个不微调的基线（不需要训练数据）
  python scripts/pipeline.py --data data/train/smoke --smoke       # 冒烟测试（几分钟，结果不算数）

顺序：
1. 基线 B0（不微调 + P2 提示词）、B1（不微调 + V1.2 规则提示词）：开发集、测试集各推理一次并评分。
2. 每个组（A、AB）× 每个种子：训练 → 每个阶段的 LoRA 在开发集上推理、评分 → 按开发集 Macro-F1 选阶段
   （平分看整条全对率，再平分取更早的阶段）→ 只用选中的阶段在测试集上推理一次、评分。
3. summarize.py 汇总（均值、标准差、按事件配对的 bootstrap）。
测试集只在选好阶段之后才碰，选阶段时不看测试集。

在新测试集上补测（2026-12-17）：模型已经训练、选好阶段后，加 --eval-split <名字> 只在
data/split/<名字>.inputs.jsonl 上推理并评分，不训练、不重新选阶段（读 runs/select/ 里已选的阶段）：
  python scripts/pipeline.py --only baselines --eval-split test_t1
  python scripts/pipeline.py --only finetune --eval-split test_t1 --conditions A --seeds 42
然后 python scripts/summarize.py --runs runs --split test_t1。

20 分钟作业（2026-12-15）：jobs/c1_chunk.slurm 设 C1_DEADLINE。训练或推理到点停下时，本脚本以退出码 10 结束
（进度已存好），同样的命令再跑一次就从停下的地方接着来；全部完成时退出码 0。
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PARTIAL_EXIT, ROOT, dump_json, read_json  # noqa: E402

PY = sys.executable
TINY = os.environ.get('C1_DEBUG_TINY_MODEL')  # 本机流程检查用，正式运行不要设
SPLIT = ROOT / 'data/split'


def run(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    print('>>', ' '.join(str(c) for c in cmd), flush=True)
    with log.open('a', encoding='utf-8') as f:
        f.write('\n>> ' + ' '.join(str(c) for c in cmd) + '\n')
        f.flush()
        p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    if p.returncode == PARTIAL_EXIT:
        print(f'C1_PIPELINE_PARTIAL 到作业时限，进度已存好，下一个作业接着跑（日志 {log}）', flush=True)
        sys.exit(PARTIAL_EXIT)
    if p.returncode:
        raise SystemExit(f'失败（退出码 {p.returncode}），看日志 {log}')


def done_infer(d):
    return (d / 'predictions.jsonl').exists()


def infer_and_score(runs, name, split, extra, smoke, purpose):
    d = runs / 'infer' / name
    if not done_infer(d):
        cmd = [PY, 'scripts/infer.py', '--inputs', SPLIT / f'{split}.inputs.jsonl', '--out', d,
               '--purpose', purpose, '--resume'] + extra
        if smoke:
            cmd += ['--limit', '4']
        if TINY:
            cmd += ['--debug-tiny-model', TINY]
        run(cmd, runs / 'logs' / f'{name}.log')
    s = runs / 'score' / name
    if not (s / 'metrics.json').exists():
        run([PY, 'scripts/score.py', '--inputs', SPLIT / f'{split}.inputs.jsonl', '--gold',
             SPLIT / f'{split}.gold.jsonl', '--predictions', d / 'predictions.jsonl', '--out', s],
            runs / 'logs' / f'{name}.log')
    return read_json(s / 'metrics.json')


def key(m):
    f1 = m.get('macro_f1_six_classes')
    return (f1 if f1 is not None else -1, m.get('exact_label_accuracy') or 0)


def eval_only(args):
    """在新测试集上补测：基线直接推理；微调组用 runs/select/ 里已经选好的阶段，缺了就报错，不重新选。"""
    split = args.eval_split
    if split in ('dev', 'test'):
        raise SystemExit('--eval-split 只用于新测试集；dev、test 走正常流程')
    for f in (SPLIT / f'{split}.inputs.jsonl', SPLIT / f'{split}.gold.jsonl'):
        if not f.exists():
            raise SystemExit(f'找不到 {f}，先把新测试集的数据放进 data/split/')
    cfg = read_json(ROOT / 'config/experiment.json')
    seeds = args.seeds or cfg['train']['seeds']
    runs = args.runs / 'smoke' if args.smoke else args.runs
    if args.only != 'finetune':
        for b, prompt in (('B0_p2', 'p2'), ('B1_rules_v12', 'rules_v12')):
            infer_and_score(runs, f'{b}-{split}', split, ['--prompt', prompt], args.smoke, f'final_test_{split}')
    if args.only != 'baselines':
        for cond in args.conditions:
            for seed in seeds:
                tag = f'{cond}-s{seed}'
                sel_path = runs / 'select' / f'{tag}.json'
                tm = runs / 'train' / tag / 'train_manifest.json'
                if not sel_path.exists() or not tm.exists() or read_json(tm)['status'] != 'completed':
                    raise SystemExit(f'{tag} 还没有训练完或没选阶段（缺 {sel_path}），不能补测')
                chosen = read_json(sel_path)['chosen']
                adapter = runs / 'train' / tag / chosen['dir']
                if not adapter.exists():
                    raise SystemExit(f'找不到选中阶段的 LoRA：{adapter}')
                print(f'{tag}：用已选的第 {chosen["stage"]} 阶段（{chosen["dir"]}）补测 {split}', flush=True)
                infer_and_score(runs, f'{tag}-{split}', split,
                                ['--prompt', cfg['train']['prompt'], '--adapter', adapter],
                                args.smoke, f'final_test_{split}')
    print('C1_PIPELINE_DONE', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, help='prepare_train.py 的输出目录；只跑基线时可以不给')
    ap.add_argument('--runs', type=Path, default=ROOT / 'runs')
    ap.add_argument('--only', choices=['baselines', 'finetune'])
    ap.add_argument('--conditions', nargs='+', default=['A', 'AB'])
    ap.add_argument('--seeds', nargs='+', type=int)
    ap.add_argument('--smoke', action='store_true', help='每次训练 2 步、每次推理 4 条，只检查流程')
    ap.add_argument('--eval-split', help='只在这个新测试集上补测已训练好的模型（如 test_t1），不训练、不选阶段')
    args = ap.parse_args()
    if args.eval_split:
        return eval_only(args)
    cfg = read_json(ROOT / 'config/experiment.json')
    seeds = args.seeds or cfg['train']['seeds']
    runs = args.runs / 'smoke' if args.smoke else args.runs
    data = None
    if args.only != 'baselines':
        if not args.data:
            raise SystemExit('要训练就得给 --data')
        data = args.data if args.data.is_absolute() else (Path.cwd() / args.data)
        if not args.smoke and not read_json(data / 'data_manifest.json')['for_formal_experiment']:
            raise SystemExit('训练数据含未抽检的标签，只能 --smoke')

    if args.only != 'finetune':
        for b, prompt in (('B0_p2', 'p2'), ('B1_rules_v12', 'rules_v12')):
            infer_and_score(runs, f'{b}-dev', 'dev', ['--prompt', prompt], args.smoke, 'development')
            infer_and_score(runs, f'{b}-test', 'test', ['--prompt', prompt], args.smoke, 'final_test')

    if args.only != 'baselines':
        for cond in args.conditions:
            for seed in seeds:
                tag = f'{cond}-s{seed}'
                tdir = runs / 'train' / tag
                tm = tdir / 'train_manifest.json'
                if not (tm.exists() and read_json(tm)['status'] == 'completed'):
                    cmd = [PY, 'scripts/train.py', '--data', data, '--condition', cond, '--seed', seed, '--out', tdir]
                    if args.smoke:
                        cmd += ['--max-steps', '2', '--limit', '8']
                    if TINY:
                        cmd += ['--debug-tiny-model', TINY]
                    run(cmd, runs / 'logs' / f'train-{tag}.log')
                stages = read_json(tm)['stages']
                sel_path = runs / 'select' / f'{tag}.json'
                results = []
                for st in stages:
                    m = infer_and_score(runs, f'{tag}-stage{st["stage"]}-dev', 'dev',
                                        ['--prompt', cfg['train']['prompt'], '--adapter', tdir / st['dir']],
                                        args.smoke, 'development_stage_selection')
                    results.append({'stage': st['stage'], 'step': st['step'], 'dir': st['dir'],
                                    'dev_macro_f1': m.get('macro_f1_six_classes'),
                                    'dev_exact': m.get('exact_label_accuracy'),
                                    'dev_invalid_rate': m.get('invalid_or_missing_rate')})
                best = max(results, key=lambda r: (key({'macro_f1_six_classes': r['dev_macro_f1'],
                                                        'exact_label_accuracy': r['dev_exact']}), -r['stage']))
                if sel_path.exists() and read_json(sel_path)['chosen']['stage'] != best['stage']:
                    raise SystemExit(f'{sel_path} 记录的阶段和这次算出的不同，先查清楚')
                dump_json(sel_path, {'rule': cfg['select'], 'stages': results, 'chosen': best})
                print(f'{tag}：选第 {best["stage"]} 阶段（开发集 Macro-F1 {best["dev_macro_f1"]}）', flush=True)
                infer_and_score(runs, f'{tag}-test', 'test',
                                ['--prompt', cfg['train']['prompt'], '--adapter', tdir / best['dir']],
                                args.smoke, 'final_test')

    print('C1_PIPELINE_DONE', flush=True)
    if not args.only:
        run([PY, 'scripts/summarize.py', '--runs', runs], runs / 'logs' / 'summarize.log')
        print('C1_PIPELINE_OK', runs / 'summary.md', flush=True)


if __name__ == '__main__':
    main()
