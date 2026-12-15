"""QLoRA 训练 Qwen3-8B（学生模型）。L4/A100 用 bf16，V100/T4 自动改用 fp16。

  python scripts/train.py --data data/train/v1 --condition AB --seed 42 --out runs/train/AB-s42

- 提示词和推理时完全一样（apply_chat_template，enable_thinking=False），只对回答部分（JSON + <|im_end|>）算损失。
- A 组、AB 组用同样的总更新步数（见 config/experiment.json 的 stage_definition），每个阶段末存一次 LoRA。
- 冒烟测试：--max-steps 2 --limit 8；本机无 GPU 的流程检查：--debug-tiny-model DIR（不量化，CPU 上跑）。
- 分段续跑（2026-12-15，每个作业不超过 20 分钟）：环境变量 C1_DEADLINE 给出必须结束的时刻。快到点时存一个
  完整检查点（含优化器、学习率调度和随机数状态）后退出，退出码 10；同一个 --out 再运行一次就从最新的检查点接着训。
  阶段末的检查点（每阶段步数的整数倍）一直保留，中途的检查点只留最新一个。
- 样本顺序事先排好：按种子把训练文本每过一遍就重新打乱一次，接成正好 总步数×有效批大小 条，训练时按顺序读。
  这样中途续跑时跳过已训的部分是精确的（transformers 4.57 自带的随机采样在一轮中间续跑时会用错打乱顺序）。
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PARTIAL_EXIT, ROOT, artifacts, dump_json, messages, model_manifest, read_json, read_jsonl,  # noqa: E402
                    margin, resolve_dtype, seconds_left, sha)

IM_END = '<|im_end|>'


def chat_ids(tok, msgs, **kw):
    out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, **kw)
    if isinstance(out, dict) or hasattr(out, 'keys'):
        out = out['input_ids']
    return list(out)


def build_examples(tok, rows, prompt, max_len):
    end_id = tok.convert_tokens_to_ids(IM_END)
    if end_id is None or end_id == tok.unk_token_id:
        raise ValueError(f'分词器里没有 {IM_END}')
    examples, lengths = [], []
    for r in rows:
        p = chat_ids(tok, messages(r['text'], prompt))
        t = tok(r['target'], add_special_tokens=False)['input_ids'] + [end_id]
        ids = p + t
        if len(ids) > max_len:
            raise ValueError(f'{r["sample_id"]}: {len(ids)} token 超过上限 {max_len}，停止而不截断')
        examples.append({'input_ids': ids, 'labels': [-100] * len(p) + t})
        lengths.append(len(ids))
    return examples, lengths


def fixed_order(n, need, seed):
    """每过一遍重新打乱一次（random.Random(seed)），接到 need 条为止。"""
    import random
    rng = random.Random(seed)
    seq = []
    while len(seq) < need:
        perm = list(range(n))
        rng.shuffle(perm)
        seq += perm
    return seq[:need]


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b['input_ids']) for b in batch)
        ids = [b['input_ids'] + [self.pad_id] * (n - len(b['input_ids'])) for b in batch]
        lab = [b['labels'] + [-100] * (n - len(b['labels'])) for b in batch]
        att = [[1] * len(b['input_ids']) + [0] * (n - len(b['input_ids'])) for b in batch]
        return {'input_ids': torch.tensor(ids), 'labels': torch.tensor(lab), 'attention_mask': torch.tensor(att)}


def step_of(p):
    return int(p.name.split('-')[1])


def checkpoints(out):
    return sorted((p for p in out.glob('checkpoint-*') if p.is_dir()), key=step_of)


def resumable(out):
    """最新的完整检查点（trainer_state.json 最后写，有它说明存完了）。"""
    ok = [p for p in checkpoints(out) if (p / 'trainer_state.json').exists() and (p / 'optimizer.pt').exists()]
    return ok[-1] if ok else None


def make_deadline_callback(transformers):
    class DeadlineStop(transformers.TrainerCallback):
        """每步结束时估计：再训一步 + 存检查点会不会超时；会就现在存好并停下。"""
        def __init__(self):
            self.last = None
            self.slowest = 0.0
            self.stopped_early = False

        def on_step_begin(self, args, state, control, **kw):
            self.last = time.time()

        def on_step_end(self, args, state, control, **kw):
            if self.last is not None:
                self.slowest = max(self.slowest, time.time() - self.last)
            left = seconds_left()
            if left is not None and state.global_step < state.max_steps and left < self.slowest * 1.3 + margin(90):
                control.should_save = True
                control.should_training_stop = True
                self.stopped_early = True
                print(f'快到作业时限（剩 {left:.0f} 秒，最慢一步 {self.slowest:.0f} 秒），'
                      f'在第 {state.global_step} 步存检查点后停下', flush=True)
            return control
    return DeadlineStop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True, help='prepare_train.py 的输出目录')
    ap.add_argument('--condition', choices=['A', 'AB'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, default=Path(os.environ.get('C1_MODEL_DIR', Path.home() / 'models/Qwen3-8B')))
    ap.add_argument('--max-steps', type=int, help='冒烟测试用，覆盖按阶段算出的步数')
    ap.add_argument('--limit', type=int, help='冒烟测试用，只取前几条')
    ap.add_argument('--debug-tiny-model', type=Path, help='本机流程检查：用一个很小的随机模型，不量化，CPU')
    args = ap.parse_args()
    resume_from = None
    if args.out.exists():
        old = read_json(args.out / 'train_manifest.json') if (args.out / 'train_manifest.json').exists() else {}
        if old.get('status') == 'completed':
            print('已完成，跳过', args.out, flush=True)
            return
        resume_from = resumable(args.out)
        if resume_from is None and old.get('status') == 'running' and not checkpoints(args.out):
            import shutil  # 上一个作业还没存下任何检查点就被停了：没有进度可丢，从头开始
            print(f'{args.out} 里没有任何检查点，删掉后从头训', flush=True)
            shutil.rmtree(args.out)
        elif old.get('status') not in ('running', 'partial') or resume_from is None:
            raise SystemExit(f'{args.out} 已存在但没有可接着训的完整检查点（状态 {old.get("status")}），确认后删掉重跑')
    left = seconds_left()
    if left is not None and left < margin(360):
        print(f'剩余 {left:.0f} 秒，不够加载模型再训一步，留给下一个作业', flush=True)
        sys.exit(PARTIAL_EXIT)

    cfg = read_json(ROOT / 'config/experiment.json')
    tc = cfg['train']
    manifest_in = read_json(args.data / 'data_manifest.json')
    if not manifest_in['for_formal_experiment'] and args.max_steps is None and not args.debug_tiny_model:
        raise SystemExit('训练数据含未抽检的标签，只能做冒烟测试（加 --max-steps）')
    rows = read_jsonl(args.data / f'train_{args.condition}.jsonl')
    ab_rows = manifest_in['train_AB_rows']
    if args.limit:
        rows = rows[:args.limit]

    import torch
    import transformers
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainingArguments, set_seed)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import peft

    set_seed(args.seed)
    debug = args.debug_tiny_model is not None
    model_dir = args.debug_tiny_model if debug else args.model_dir
    if not debug:
        if not torch.cuda.is_available():
            raise SystemExit('没有检测到 GPU')
        mm, m = model_manifest(model_dir)
        if m.get('model_id') != cfg['model_id'] or m.get('revision') != cfg['revision']:
            raise SystemExit(f'模型记录 {mm} 缺失或版本不对，先跑 scripts/download_model.py')

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids('<|endoftext|>')
    examples, lengths = build_examples(tok, rows, tc['prompt'], tc['max_seq_tokens'])
    if resume_from is not None:
        old = read_json(args.out / 'train_manifest.json')
        same = (old['condition'] == args.condition and old['seed'] == args.seed and
                old['train_file_sha256'] == sha(args.data / f'train_{args.condition}.jsonl') and
                old['rows'] == len(rows) and old['config'] == read_json(ROOT / 'config/experiment.json'))
        if not same:
            raise SystemExit('续跑的设置（组、种子、训练文件或配置）和原来的不一样')

    eff_batch = tc['per_device_batch_size'] * tc['gradient_accumulation_steps']
    steps_per_stage = math.ceil(ab_rows / eff_batch)
    total_steps = args.max_steps or steps_per_stage * tc['stages']
    save_steps = args.max_steps or steps_per_stage

    order = fixed_order(len(examples), total_steps * eff_batch, args.seed)
    ordered = [examples[i] for i in order]
    if resume_from is not None:
        import hashlib
        if read_json(args.out / 'train_manifest.json').get('sample_order', {}).get('sha256') != \
                hashlib.sha256(json.dumps(order).encode()).hexdigest():
            raise SystemExit('续跑的样本顺序和原来的不一样')

    dtype, dtype_name = resolve_dtype(torch, cfg)
    if debug:
        dtype_name = 'float32（本机流程检查）'
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, torch_dtype=torch.float32)
    else:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, quantization_config=quant,
                                                     torch_dtype=dtype, attn_implementation=cfg['attention'],
                                                     device_map={'': 0})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    lora = LoraConfig(r=tc['lora_r'], lora_alpha=tc['lora_alpha'], lora_dropout=tc['lora_dropout'],
                      target_modules=tc['target_modules'], bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    targs = TrainingArguments(
        output_dir=str(args.out), max_steps=total_steps, per_device_train_batch_size=tc['per_device_batch_size'],
        gradient_accumulation_steps=tc['gradient_accumulation_steps'], learning_rate=tc['learning_rate'],
        lr_scheduler_type=tc['lr_scheduler'], warmup_ratio=tc['warmup_ratio'], weight_decay=tc['weight_decay'],
        logging_steps=1 if debug else 5, save_strategy='steps', save_steps=save_steps, save_total_limit=None,
        save_only_model=False, bf16=dtype_name == 'bfloat16', fp16=dtype_name == 'float16',
        optim='adamw_torch' if debug else tc['optim'],
        gradient_checkpointing=not debug,
        gradient_checkpointing_kwargs=None if debug else {'use_reentrant': False},
        seed=args.seed, data_seed=args.seed, report_to='none', remove_unused_columns=False,
        dataloader_num_workers=0, use_cpu=debug)
    if resume_from is None:
        args.out.mkdir(parents=True)
    run = {'status': 'running', 'condition': args.condition, 'seed': args.seed, 'prompt': tc['prompt'],
           'data_dir': str(args.data), 'data_manifest': manifest_in,
           'train_file_sha256': sha(args.data / f'train_{args.condition}.jsonl'),
           'rows': len(rows), 'token_lengths': {'min': min(lengths), 'max': max(lengths),
                                                'mean': round(sum(lengths) / len(lengths), 1)},
           'effective_batch': eff_batch, 'steps_per_stage': steps_per_stage, 'total_steps': total_steps,
           'save_steps': save_steps,
           'sample_order': {'rule': '每过一遍按 random.Random(seed) 重新打乱，接成 总步数×有效批大小 条，按顺序读',
                            'samples': len(order), 'passes': round(len(order) / len(examples), 2),
                            'sha256': __import__('hashlib').sha256(json.dumps(order).encode()).hexdigest()}, 'smoke_test': bool(args.max_steps or args.limit), 'debug_tiny_model': debug,
           'trainable_params': trainable, 'compute_dtype': dtype_name, 'config': cfg, 'protocol_sha256': artifacts(),
           'model_dir': str(model_dir), 'torch': torch.__version__, 'transformers': transformers.__version__,
           'peft': peft.__version__, 'python': platform.python_version(),
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
    if resume_from is not None:
        old = read_json(args.out / 'train_manifest.json')
        run['segments'] = old.get('segments', [])
        if old.get('gpu') != run['gpu'] or old.get('compute_dtype') != dtype_name:
            raise SystemExit(f'续跑换了显卡或精度（原 {old.get("gpu")}/{old.get("compute_dtype")}），这次训练要删掉重跑')
    else:
        run['segments'] = []
    dump_json(args.out / 'train_manifest.json', run)
    left = seconds_left()
    print(f'{"从 " + resume_from.name + " 接着训；" if resume_from else ""}'
          f'{"剩余时间 " + str(round(left)) + " 秒；" if left is not None else ""}'
          f'{args.condition} seed={args.seed}：{len(rows)} 条，token {run["token_lengths"]}，'
          f'每阶段 {steps_per_stage} 步，共 {total_steps} 步，可训练参数 {trainable:,}', flush=True)

    start = time.time()
    stop = make_deadline_callback(transformers)
    class SequentialTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

    trainer = SequentialTrainer(model=model, args=targs, train_dataset=ordered, data_collator=Collator(pad_id),
                                callbacks=[stop])
    result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    step = trainer.state.global_step
    run['segments'].append({'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'from_step': step_of(resume_from)
                            if resume_from else 0, 'to_step': step, 'seconds': round(time.time() - start)})
    losses = [h['loss'] for h in trainer.state.log_history if 'loss' in h]
    bad = [x for x in losses if not math.isfinite(x)]
    # 中途的检查点只留最新一个；阶段末的都留着
    latest = resumable(args.out)
    for p in checkpoints(args.out):
        if step_of(p) % save_steps and p != latest:
            import shutil
            shutil.rmtree(p)
    if bad:
        run.update(status='failed_nonfinite_loss', log_history=trainer.state.log_history)
        dump_json(args.out / 'train_manifest.json', run)
        raise SystemExit(f'训练损失出现 NaN/inf（{dtype_name}），这次训练作废；fp16 下出现时可把学习率减半重试')
    if step < total_steps:
        run.update(status='partial', step=step, log_history=trainer.state.log_history)
        dump_json(args.out / 'train_manifest.json', run)
        print(f'C1_TRAIN_PARTIAL 第 {step}/{total_steps} 步，下一个作业接着训', flush=True)
        sys.exit(PARTIAL_EXIT)
    stages = [p for p in checkpoints(args.out) if step_of(p) % save_steps == 0]
    if len(stages) != total_steps // save_steps:
        raise SystemExit(f'阶段检查点数量不对：{[p.name for p in stages]}')
    run.update(status='failed_nonfinite_loss' if not math.isfinite(result.training_loss) else 'completed',
               seconds=sum(x['seconds'] for x in run['segments']), train_loss=result.training_loss,
               log_history=trainer.state.log_history,
               stages=[{'stage': i + 1, 'step': int(p.name.split('-')[1]), 'dir': p.name,
                        'adapter_sha256': sha(p / 'adapter_model.safetensors')
                        if (p / 'adapter_model.safetensors').exists() else None}
                       for i, p in enumerate(stages)])
    for p in checkpoints(args.out):  # 训完后不再需要中途检查点
        if p not in stages:
            import shutil
            shutil.rmtree(p)
    dump_json(args.out / 'train_manifest.json', run)
    if run['status'] != 'completed':
        raise SystemExit(f'训练损失出现 NaN/inf（{dtype_name}），这次训练作废；fp16 下出现时可把学习率减半重试')
    print('C1_TRAIN_OK', args.out, flush=True)


if __name__ == '__main__':
    main()
