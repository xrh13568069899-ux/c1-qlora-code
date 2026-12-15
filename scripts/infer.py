"""Qwen3-8B 推理（不微调或加载 LoRA），只读输入，不读参考答案。

  python scripts/infer.py --inputs data/split/test.inputs.jsonl --prompt p2 --out runs/infer/B0_p2-test
  python scripts/infer.py --inputs data/split/dev.inputs.jsonl --adapter runs/train/AB-s42/checkpoint-32 --out ...

不微调和微调后的模型都用这一个脚本、同一套设置（4 位量化、bf16 或 fp16、贪心解码），保证可比。
批量生成用左侧补齐；结果逐条写入，中断后用 --resume 从已完成的地方接着跑。
有 C1_DEADLINE（20 分钟作业）时，估计下一批会超时就先停下，退出码 10，下一个作业 --resume 接着跑。
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (PARTIAL_EXIT, PROMPTS, ROOT, artifacts, dump_json, indexed, messages, model_manifest,  # noqa: E402
                    margin, read_json, read_jsonl, resolve_dtype, seconds_left, sha)

ALLOWED = {'sample_id', 'event_id', 'source_event_id', 'view', 'text', 'split', 'set'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--prompt', choices=PROMPTS, default='p2')
    ap.add_argument('--adapter', type=Path)
    ap.add_argument('--purpose', default='development')
    ap.add_argument('--model-dir', type=Path, default=Path(os.environ.get('C1_MODEL_DIR', Path.home() / 'models/Qwen3-8B')))
    ap.add_argument('--batch-size', type=int)
    ap.add_argument('--limit', type=int, help='冒烟测试用')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--debug-tiny-model', type=Path)
    args = ap.parse_args()

    cfg = read_json(ROOT / 'config/experiment.json')
    samples = read_jsonl(args.inputs)
    indexed(samples)
    for r in samples:
        if set(r) - ALLOWED or not r.get('text', '').strip():
            raise SystemExit('只接收纯输入文件，禁止混入标签、依据或其他字段')
    if args.limit:
        samples = samples[:args.limit]
    pred_path = args.out / 'predictions.partial.jsonl'
    done = set()
    if args.out.exists():
        if not args.resume:
            raise SystemExit(f'{args.out} 已存在；要接着跑请加 --resume')
        if (args.out / 'predictions.jsonl').exists():
            print('已完成，跳过', args.out)
            return
        old = read_json(args.out / 'run_manifest.json')
        if old['inputs_sha256'] != sha(args.inputs) or old['prompt'] != args.prompt or \
                old['adapter'] != (str(args.adapter) if args.adapter else None):
            raise SystemExit('--resume 的设置和原来的不一样')
        if pred_path.exists():
            done = {r['sample_id'] for r in read_jsonl(pred_path)}

    left = seconds_left()
    if left is not None and left < margin(240):
        print(f'剩余 {left:.0f} 秒，不够加载模型再生成一批，留给下一个作业', flush=True)
        sys.exit(PARTIAL_EXIT)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    debug = args.debug_tiny_model is not None
    model_dir = args.debug_tiny_model if debug else args.model_dir
    mm = {}
    if not debug:
        if not torch.cuda.is_available():
            raise SystemExit('没有检测到 GPU')
        mp, mm = model_manifest(model_dir)
        if mm.get('model_id') != cfg['model_id'] or mm.get('revision') != cfg['revision']:
            raise SystemExit(f'模型记录 {mp} 缺失或版本不对，先跑 scripts/download_model.py')
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = '<|endoftext|>'
    prompts = {}
    for r in samples:
        text = tok.apply_chat_template(messages(r['text'], args.prompt), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        n = len(tok(text, add_special_tokens=False)['input_ids'])
        if n > cfg['max_input_tokens']:
            raise SystemExit(f'{r["sample_id"]}: 输入 {n} token 超过上限，停止而不截断')
        prompts[r['sample_id']] = text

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
    adapter_sha = None
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        adapter_sha = {p.name: sha(p) for p in sorted(args.adapter.iterdir())
                       if p.is_file() and p.name.startswith('adapter_')}
    model.eval()
    end_ids = [tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    if args.out.exists():
        old = read_json(args.out / 'run_manifest.json')
        if old.get('compute_dtype') != dtype_name or old.get('gpu') != gpu:
            raise SystemExit(f'--resume 换了显卡或精度（原 {old.get("gpu")}/{old.get("compute_dtype")}，'
                             f'现 {gpu}/{dtype_name}），这次推理要删掉重跑')

    if not args.out.exists():
        args.out.mkdir(parents=True)
        dump_json(args.out / 'run_manifest.json', {
            'status': 'running', 'purpose': args.purpose, 'prompt': args.prompt,
            'adapter': str(args.adapter) if args.adapter else None, 'adapter_files_sha256': adapter_sha,
            'inputs': str(args.inputs), 'inputs_sha256': sha(args.inputs), 'limit': args.limit,
            'config': cfg, 'protocol_sha256': artifacts(), 'model_dir': str(model_dir), 'model_manifest': mm,
            'decoding': 'greedy', 'compute_dtype': dtype_name, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'python': platform.python_version(), 'debug_tiny_model': debug,
            'gpu': gpu,
            'note': '批量生成（左侧补齐），不保证与逐条生成或其他硬件逐位一致'})
    todo = [r for r in samples if r['sample_id'] not in done]
    bs = args.batch_size or cfg.get('infer_batch_size_by_prompt', {}).get(args.prompt) or cfg['infer_batch_size']
    device = 'cpu' if debug else 'cuda'
    def generate(chunk):
        """生成一批；显存不够就把这一批对半拆开重试，拆到 1 条还不够才报错。"""
        enc = tok([prompts[r['sample_id']] for r in chunk], return_tensors='pt', padding=True,
                  add_special_tokens=False).to(device)
        start = time.time()
        try:
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=cfg['max_new_tokens'], do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.pad_token_id, eos_token_id=end_ids)
        except torch.OutOfMemoryError:
            if len(chunk) == 1:
                raise
            del enc
            torch.cuda.empty_cache()
            half = (len(chunk) + 1) // 2
            print(f'显存不够，这一批 {len(chunk)} 条拆成 {half} + {len(chunk) - half} 条重试', flush=True)
            return generate(chunk[:half]) + generate(chunk[half:])
        secs = round(time.time() - start, 3)
        recs = []
        for r, seq in zip(chunk, out[:, enc['input_ids'].shape[1]:]):
            ids = seq.tolist()
            n = len(ids)
            while n and ids[n - 1] == tok.pad_token_id:
                n -= 1
            recs.append({'sample_id': r['sample_id'],
                         'raw_response': tok.decode(ids[:n], skip_special_tokens=True).strip(),
                         'output_tokens': n, 'batch_seconds': secs, 'batch_size': len(chunk),
                         'hit_output_limit': n >= cfg['max_new_tokens']})
        return recs

    slowest = 0.0
    with pred_path.open('a', encoding='utf-8') as f:
        for i in range(0, len(todo), bs):
            left = seconds_left()
            if left is not None and left < max(slowest * 1.3, margin(150)) + margin(30):
                print(f'C1_INFER_PARTIAL 快到作业时限（剩 {left:.0f} 秒，最慢一批 {slowest:.0f} 秒），'
                      f'已完成 {i}/{len(todo)}，下一个作业接着跑', flush=True)
                sys.exit(PARTIAL_EXIT)
            t0 = time.time()
            recs = generate(todo[i:i + bs])
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            slowest = max(slowest, time.time() - t0)
            sizes = '/'.join(str(s) for s in sorted({rec['batch_size'] for rec in recs}))
            print(f'完成 {min(i + bs, len(todo))}/{len(todo)}（本批 {round(time.time() - t0, 3)} 秒，'
                  f'每次生成 {sizes} 条）', flush=True)

    rows = indexed(read_jsonl(pred_path))
    final = [rows[r['sample_id']] for r in samples]
    with (args.out / 'predictions.jsonl').open('w', encoding='utf-8') as f:
        for rec in final:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    meta = read_json(args.out / 'run_manifest.json')
    meta.update(status='completed', predictions_sha256=sha(args.out / 'predictions.jsonl'))
    dump_json(args.out / 'run_manifest.json', meta)
    print('C1_INFER_OK', args.out, flush=True)


if __name__ == '__main__':
    main()
