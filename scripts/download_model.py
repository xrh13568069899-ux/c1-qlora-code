"""下载固定版本的 Qwen3-8B 到 ~/models/Qwen3-8B，并写 ~/models/model-manifest.json（训练、推理会核对）。

  python scripts/download_model.py            # 约 16GB
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, read_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', type=Path, default=Path(os.environ.get('C1_MODEL_DIR', Path.home() / 'models/Qwen3-8B')))
    args = ap.parse_args()
    cfg = read_json(ROOT / 'config/experiment.json')
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=cfg['model_id'], revision=cfg['revision'], local_dir=str(args.model_dir))
    files = {}
    for p in sorted(Path(path).rglob('*')):
        if p.is_file() and '.cache' not in p.parts:
            h = hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1 << 24), b''):
                    h.update(chunk)
            files[str(p.relative_to(path))] = h.hexdigest()
    manifest = {'model_id': cfg['model_id'], 'revision': cfg['revision'], 'path': str(path), 'files_sha256': files}
    (args.model_dir.parent / 'model-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                                               encoding='utf-8')
    print('C1_MODEL_OK', path, len(files), '个文件')


if __name__ == '__main__':
    main()
