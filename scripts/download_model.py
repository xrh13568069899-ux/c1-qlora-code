"""下载固定版本的 Qwen3-8B，逐个核对文件的 sha256，全部一致才写模型记录（训练、推理会检查这份记录）。

  python scripts/download_model.py                       # 从 Hugging Face 下（国内先 export HF_ENDPOINT=https://hf-mirror.com）
  python scripts/download_model.py --source modelscope   # 从魔搭 ModelScope 下（先 pip install modelscope）
  python scripts/download_model.py --verify-only         # 模型已经在 C1_MODEL_DIR（或 --model-dir）里，只核对

默认下到 ~/models/Qwen3-8B（约 16GB）；放别处用 --model-dir 或环境变量 C1_MODEL_DIR，作业脚本里要设成同一个路径。
记录写在模型目录的上一级：<模型目录>/../model-manifest.json。
参照的校验值在 setup/qwen3_8b_reference_sha256.json（我们超算上实际用的那份权重），不论从哪里下载，内容必须完全一样。
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, read_json  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model-dir', type=Path, default=Path(os.environ.get('C1_MODEL_DIR', Path.home() / 'models/Qwen3-8B')))
    ap.add_argument('--source', choices=['huggingface', 'modelscope'], default='huggingface')
    ap.add_argument('--verify-only', action='store_true')
    args = ap.parse_args()
    cfg = read_json(ROOT / 'config/experiment.json')
    ref = read_json(ROOT / 'setup/qwen3_8b_reference_sha256.json')
    if ref['model_id'] != cfg['model_id'] or ref['revision'] != cfg['revision']:
        raise SystemExit('参照校验值和 config/experiment.json 的模型版本不一致')
    model_dir = args.model_dir.expanduser().resolve()
    want = list(ref['files_sha256'])

    if not args.verify_only:
        if args.source == 'huggingface':
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=cfg['model_id'], revision=cfg['revision'], local_dir=str(model_dir),
                              allow_patterns=want)
        else:
            from modelscope import snapshot_download
            try:
                snapshot_download(cfg['model_id'], local_dir=str(model_dir), allow_patterns=want)
            except TypeError:  # 旧版 modelscope 的参数名不同
                snapshot_download(cfg['model_id'], local_dir=str(model_dir), allow_file_pattern=want)

    bad = []
    for name, expect in ref['files_sha256'].items():
        p = model_dir / name
        got = sha256(p) if p.exists() else None
        print(f'{"一致" if got == expect else "不一致"}  {name}', flush=True)
        if got != expect:
            bad.append(name)
    if bad:
        raise SystemExit(f'有 {len(bad)} 个文件缺失或和参照不一致：{bad}。删掉这些文件重新下载；'
                         f'魔搭和 Hugging Face 的版本不同时，换另一个来源试试')
    manifest = {'model_id': cfg['model_id'], 'revision': cfg['revision'], 'path': str(model_dir),
                'source': 'verify-only' if args.verify_only else args.source,
                'files_sha256': {n: ref['files_sha256'][n] for n in want},
                'verified_against': 'setup/qwen3_8b_reference_sha256.json'}
    (model_dir.parent / 'model-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                                          encoding='utf-8')
    print('C1_MODEL_OK', model_dir, len(want), '个文件全部和参照一致')


if __name__ == '__main__':
    main()
