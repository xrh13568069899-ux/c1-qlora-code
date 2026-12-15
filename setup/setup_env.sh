#!/bin/bash
# 装一次环境：在本包目录下建 .venv，装固定版本的依赖，检查显卡。
# 需要：Linux（或 Windows 的 WSL2）、NVIDIA 显卡（显存 24GB 及以上）、驱动支持 CUDA 12.6、Python 3.10—3.12。
# 在超算上：在登录节点运行即可（登录节点通常没有 GPU，会跳过显卡检查；需要先 module load python 的话先 load）。
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi || echo '这台机器上没有 nvidia-smi（超算登录节点常见），跳过显卡检查'
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r setup/requirements.txt
python - <<'PY'
import torch, transformers, peft, bitsandbytes
print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__,
      '| bitsandbytes', bitsandbytes.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print('GPU', p.name, round(p.total_memory / 2**30, 1), 'GB', '| bf16', torch.cuda.is_bf16_supported())
    if p.total_memory < 22 * 2**30:
        print('警告：显存不到 24GB，训练很可能显存不够')
else:
    print('这台机器上没有可用的 GPU（超算登录节点正常）；计算节点上的显卡会在作业日志开头打印')
PY
echo C1_SETUP_OK
