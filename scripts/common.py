"""Shared schema and conservative cleaning; standard library only.

由老师模型测试包的 common.py 复制；messages() 改为按提示词版本读取，artifacts() 改为本包的文件。"""
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ('分配', '程序', '管辖', '问责', '自主', '承认')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read_jsonl(path):
    records = []
    with Path(path).open(encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f'{path}:{n}: JSON格式错误') from exc
    return records


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return [{k: (v or '') if k in ('中文文本', '原文') else (v or '').strip()
                 for k, v in row.items()} for row in csv.DictReader(f)]


def write_csv(path, headers, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def indexed(rows, field='sample_id'):
    result = {}
    for row in rows:
        key = row.get(field)
        if not isinstance(key, str) or not key:
            raise ValueError(f'缺少编号 {field}')
        if key in result:
            raise ValueError(f'重复编号: {key}')
        result[key] = row
    return result


def clean_text(text):
    # NFC, not NFKC: preserve numeric/unit distinctions and original punctuation.
    result = unicodedata.normalize('NFC', text)
    result = result.replace('\ufeff', '').replace('\r\n', '\n').replace('\r', '\n')
    result = '\n'.join(re.sub(r'[ \t\u00a0\u3000]+', ' ', line).strip()
                       for line in result.split('\n'))
    return re.sub(r'\n{3,}', '\n\n', result).strip()


def parse_labels(row):
    labels = {}
    for label in LABELS:
        value = str(row.get(label, '')).strip()
        if value not in ('0', '1', '?'):
            raise ValueError(f'{row.get("样本编号", "")}: {label}必须填0/1/?，空白不是0')
        labels[label] = None if value == '?' else int(value)
    return labels


def parse_evidence(value):
    """Each nonempty line: 分配：a verbatim quote. Repeat label for multiple quotes."""
    out = {label: [] for label in LABELS}
    for line in value.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r'\s*(分配|程序|管辖|问责|自主|承认)\s*[:：]\s*(.+?)\s*', line)
        if not match:
            raise ValueError('依据每行按“类别：原文片段”填写，多段分行，不加外层引号')
        out[match[1]].append(clean_text(match[2]))
    return out


def validate_evidence(labels, evidence, text):
    for label in LABELS:
        if labels[label] == 1 and not evidence[label]:
            raise ValueError(f'{label}标1但没有原文依据')
        for quote in evidence[label]:
            if quote not in text:
                raise ValueError(f'{label}依据不是文本中的连续原句: {quote}')


def parse_response(raw):
    """Strict JSON: six explicit values; invalid answers are retained for scoring."""
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return None, '非严格JSON'
    if not isinstance(obj, dict) or set(obj) != {'labels', 'evidence', 'insufficient_information', 'uncertainty_note'}:
        return None, '顶层字段不符合约定'
    labels = obj['labels']
    if not isinstance(labels, dict) or set(labels) != set(LABELS):
        return None, '必须逐项输出六类标签'
    if any(not ((type(v) is int and v in (0, 1)) or v == '?') for v in labels.values()):
        return None, '标签只允许整数0/1或字符串?'
    evidence = obj['evidence']
    if not isinstance(evidence, dict) or set(evidence) != set(LABELS):
        return None, '必须逐项输出六类依据列表'
    if any(not isinstance(qs, list) or any(not isinstance(q, str) or not q.strip() for q in qs)
           for qs in evidence.values()):
        return None, '依据应为非空字符串组成的列表，可用空列表'
    if type(obj['insufficient_information']) is not bool or not isinstance(obj['uncertainty_note'], str):
        return None, '信息不足/说明字段类型错误'
    return obj, None


PROMPTS = ('p2', 'rules_v12')


def messages(text, prompt='p2'):
    if prompt not in PROMPTS:
        raise ValueError(f'未知提示词版本 {prompt}')
    d = ROOT / 'prompts' / prompt
    return [
        {'role': 'system', 'content': (d / 'system.txt').read_text(encoding='utf-8').strip()},
        {'role': 'user', 'content': (d / 'user.txt').read_text(encoding='utf-8').replace('{{TEXT}}', text).strip()},
    ]


def target_json(record):
    """训练目标：和 P2 输出格式完全一致的一行 JSON（字段顺序固定）。"""
    obj = {'labels': {l: record['labels'][l] for l in LABELS},
           'evidence': {l: list(record['evidence'][l]) for l in LABELS},
           'insufficient_information': record['insufficient_information'],
           'uncertainty_note': record.get('uncertainty_note', '') or ''}
    return json.dumps(obj, ensure_ascii=False)


def artifacts():
    paths = [ROOT / 'config/experiment.json']
    paths += sorted((ROOT / 'prompts').rglob('*.txt'))
    paths += sorted((ROOT / 'scripts').glob('*.py'))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths if p.exists()}


def resolve_dtype(torch, cfg):
    """返回 (torch dtype, 名称)。auto：支持 bf16 就用 bf16，否则 fp16。"""
    want = cfg.get('compute_dtype', 'auto')
    if want == 'auto':
        want = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
    if want not in ('bfloat16', 'float16'):
        raise ValueError(f'compute_dtype 只能是 auto、bfloat16、float16：{want}')
    return getattr(torch, want), want


def model_manifest(model_dir):
    """模型记录：GCP 上在 ~/models/model-manifest.json（模型目录的上一级）；
    超算部署目录里在 ~/c1-qwen3-deploy-20261020/model-manifest.json（上两级）。"""
    for p in (Path(model_dir).parent / 'model-manifest.json', Path(model_dir).parents[1] / 'model-manifest.json'):
        if p.exists():
            return p, read_json(p)
    return None, {}


# ---- 20 分钟作业的时间上限（2026-12-15：课程要求 V100 单卡、每个作业不超过 20 分钟） ----
PARTIAL_EXIT = 10  # 训练或推理到点主动停下（已存好进度）时的退出码，下一个作业接着跑


def deadline():
    """作业脚本把“必须结束的时刻”（Unix 秒）写进 C1_DEADLINE；没设就是不限时。"""
    import os
    v = os.environ.get('C1_DEADLINE')
    return float(v) if v else None


def margin(seconds):
    """各处的安全余量（秒）。本机自测时用 C1_MARGIN_SCALE 把余量按比例缩小，正式运行不要设。"""
    import os
    return seconds * float(os.environ.get('C1_MARGIN_SCALE', '1'))


def seconds_left():
    import time
    d = deadline()
    return None if d is None else d - time.time()
