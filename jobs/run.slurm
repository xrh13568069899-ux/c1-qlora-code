#!/bin/bash
# 通用 Slurm 作业脚本（单卡）。提交前请按你们集群的规定改下面几行 #SBATCH：
#   -p 分区名（GPU 队列）、--gres（有的集群要写成 gpu:型号:1）、--time（单个作业的时限）。
# 作业会自己读出本作业的时限，快到点时把训练/推理进度存好后正常结束，并且（如果 C1_CHAIN_LEFT > 0）
# 在开头就排好下一个作业接着跑；全部完成或出错时取消已排上的下一个。所以时限短的集群也能跑完。
#
# 用法（在本包目录下）：
#   mkdir -p logs
#   sbatch --export=ALL,C1_CHAIN_LEFT=0  jobs/run.slurm --data data/train/v1 --smoke --seeds 42   # 冒烟测试
#   sbatch --export=ALL,C1_CHAIN_LEFT=40 jobs/run.slurm --data data/train/v1                     # 正式实验
# C1_CHAIN_LEFT 是最多再自动排几个作业（防止出错时无限重排）。时限长（比如 24 小时）时 5 就够；
# 时限只有 1 小时左右时设 40 左右。
#SBATCH -J c1
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o logs/c1-%j.out
#SBATCH -e logs/c1-%j.err
START=$(date +%s)
cd "$SLURM_SUBMIT_DIR"

# 读出本作业的时限（格式 [天-]时:分:秒 / 分:秒 / UNLIMITED）
LIMIT=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | tr -d ' ')
secs() {
  local t="$1" d=0 h=0 m=0 s=0
  case "$t" in ''|UNLIMITED|INVALID|NOT_SET) echo 0; return;; esac
  if [[ "$t" == *-* ]]; then d=${t%%-*}; t=${t#*-}; fi
  IFS=: read -r a b c <<< "$t"
  if [ -n "$c" ]; then h=$a; m=$b; s=$c; elif [ -n "$b" ]; then m=$a; s=$b; else m=$a; fi
  echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s ))
}
LIMIT_S=$(secs "$LIMIT")
if [ "$LIMIT_S" -gt 0 ]; then
  export C1_DEADLINE=$((START + LIMIT_S - 75))   # 留 75 秒给存盘和退出
  echo "本作业时限 $LIMIT（$LIMIT_S 秒），到点前自动存进度"
else
  echo "读不到作业时限（$LIMIT），不设自动停止"
fi

LEFT="${C1_CHAIN_LEFT:-0}"
NEXT=""
if [ "$LEFT" -gt 0 ]; then
  NEXT=$(sbatch --parsable -J "$SLURM_JOB_NAME" --dependency="afterany:$SLURM_JOB_ID" \
         --export="ALL,C1_CHAIN_LEFT=$((LEFT - 1))" jobs/run.slurm "$@") || NEXT=""
  echo "下一个作业：${NEXT:-（提交失败，需要手动再交一次同样的命令）}；还能再排 $((LEFT - 1)) 个"
fi

# ---- 环境：如果你们集群要先 module load（比如 cuda、python），加在这里 ----
source .venv/bin/activate
export HF_HUB_OFFLINE=1          # 计算节点通常不能上网；模型要先在登录节点下载好
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# 模型不在 ~/models/Qwen3-8B 时，取消下一行注释并改路径（和下载时用的 C1_MODEL_DIR 一致）
# export C1_MODEL_DIR=/path/to/models/Qwen3-8B
nvidia-smi --query-gpu=name,memory.total --format=csv

python -u scripts/pipeline.py "$@"
RC=$?
if [ "$RC" -eq 10 ]; then
  echo "C1_JOB_PARTIAL 本作业到点，进度已存；下一个作业 ${NEXT:-（没有排上，请手动再交一次同样的命令）} 接着跑"
  exit 0
fi
if [ -n "$NEXT" ]; then
  scancel "$NEXT" && echo "已取消下一个作业 $NEXT"
fi
if [ "$RC" -eq 0 ]; then
  echo "C1_JOB_DONE 全部完成"
else
  echo "C1_JOB_FAILED 退出码 $RC，看 logs/ 和 runs/logs/"
fi
exit "$RC"
