# C1 冲突识别：QLoRA 微调备用训练包

谢谢帮忙！这个包用来在一张 NVIDIA 显卡上微调 Qwen3-8B（QLoRA），并在固定的开发集、测试集上评分。整个流程一条命令就能跑完，中途断了重跑同一条命令会接着跑。

**代码在这个仓库里，数据单独发送。** clone 之后，把收到的 `c1-qlora-data-20261215.zip` 解压，把里面的 `data` 文件夹整个放到仓库根目录，得到 `data/split/` 和 `data/train/v1/`。

**数据不要提交到任何仓库、也不要公开**：`data/split/` 里有测试集的参考答案。`.gitignore` 已经排除了 `data/`。跑完后把结果发回给我们即可。

**用学校超算（Slurm）的话，直接看下面“在超算上跑”一节；用自己的机器看“步骤”。**

## 需要什么

- Linux 或 Windows 的 WSL2；**NVIDIA 显卡，显存 24GB 及以上**（3090、4090、A5000、A6000、A100 等）。16GB 的卡大概率不够。Mac 不行（4 位量化库不支持）。
- 驱动支持 CUDA 12.6（`nvidia-smi` 右上角的 CUDA Version ≥ 12.6）。
- Python 3.10—3.12，硬盘空 40GB 左右（模型 16GB，训练检查点几 GB）。

## 步骤

### 1. 装环境（一次，约 10 分钟）

```bash
cd c1-qlora-code   # clone 下来的仓库目录
bash setup/setup_env.sh
source .venv/bin/activate
```

最后打印 `C1_SETUP_OK` 就好了。

### 2. 下载模型（一次，约 16GB）

```bash
python scripts/download_model.py
```

默认下到 `~/models/Qwen3-8B`，版本是固定的。下载后会把 12 个文件逐个和 `setup/qwen3_8b_reference_sha256.json` 核对（那是我们超算上实际用的权重），全部一致才打印 `C1_MODEL_OK`。详细见下面“模型部署”。

### 3. 先跑冒烟测试（约 15—30 分钟）

```bash
python scripts/pipeline.py --data data/train/v1 --smoke --seeds 42
```

每次训练只走 2 步、每次推理只做 4 条，只是检查流程能不能通，分数不算数。最后打印 `C1_PIPELINE_OK` 就可以进行下一步。结果在 `runs/smoke/`，可以删掉。

### 4. 正式实验

建议在 `tmux` 或 `screen` 里跑（关掉终端也不会断）：

```bash
python scripts/pipeline.py --data data/train/v1
```

它会依次做：两个不微调的基线（B0、B1）→ A 组、AB 组各 3 个种子（42、43、44）的训练、选阶段、测试 → 汇总。

- 耗时估计（4090 级别的卡）：基线约 0.5—1 小时；每组每个种子训练 + 推理约 1.5—2 小时；全部约 10—12 小时。卡更慢就更久。
- 时间不够的话可以先只跑一个种子：`python scripts/pipeline.py --data data/train/v1 --seeds 42`，以后再跑完整命令，已经做完的部分会自动跳过。
- **中途断了（关机、报错、Ctrl+C）**：重新运行同一条命令即可，训练会从最近一次存档的阶段接着来，推理从做完的地方接着来。
- 全部完成时打印 `C1_PIPELINE_OK`，汇总在 `runs/summary.md`。

### 5. 把结果发回给我们

```bash
zip -r c1_results.zip runs logs -x "runs/train/*/checkpoint-*/*"
```

只要这个压缩包（几 MB）。训练好的 LoRA 权重（`runs/train/*/checkpoint-*`）很大，不用发；如果方便，可以先留着，我们可能会再要。

## 在超算上跑（Slurm）

1. **先看你们集群的规定**：用哪个 GPU 分区、单个作业最长多久、能不能多卡（本包只用 1 张卡）。显卡要 24GB 显存以上（V100 32GB、A100、A800、3090、4090 等都可以）。
2. **在登录节点装环境、下模型**（登录节点能上网，计算节点通常不能）：

   ```bash
   cd c1-qlora-code   # clone 下来的仓库目录
   # 如果要先 module load python / cuda，先 load
   bash setup/setup_env.sh
   source .venv/bin/activate
   ```

   然后按下面“模型部署”一节把 Qwen3-8B 下好、核对好。
3. **改 `jobs/run.slurm` 开头的几行 `#SBATCH`**：`-p` 改成你们的 GPU 分区名；`--gres` 按集群要求写（有的要写 `gpu:型号:1`）；`--time` 改成允许的时限；需要 `module load` 的加在脚本里标注的位置。
4. **冒烟测试**：

   ```bash
   mkdir -p logs
   sbatch --export=ALL,C1_CHAIN_LEFT=0 jobs/run.slurm --data data/train/v1 --smoke --seeds 42
   ```

   日志在 `logs/c1-作业号.out`，最后有 `C1_JOB_DONE` 就通过了。
5. **正式实验**：

   **推荐：分成 7 条同时排队**（每条一张卡，互不干扰，比一条串着跑快得多）：

   ```bash
   sbatch -J c1-base  --export=ALL,C1_CHAIN_LEFT=40 jobs/run.slurm --only baselines
   sbatch -J c1-A42   --export=ALL,C1_CHAIN_LEFT=40 jobs/run.slurm --data data/train/v1 --only finetune --conditions A  --seeds 42
   sbatch -J c1-AB42  --export=ALL,C1_CHAIN_LEFT=40 jobs/run.slurm --data data/train/v1 --only finetune --conditions AB --seeds 42
   sbatch -J c1-A43   --export=ALL,C1_CHAIN_LEFT=40 jobs/run.slurm --data data/train/v1 --only finetune --conditions A  --seeds 43
   sbatch -J c1-AB43  --export=ALL,C1_CHAIN_LEFT=40 jobs/run.slurm --data data/train/v1 --only finetune --conditions AB --seeds 43
   sbatch -J c1-A44   --export=ALL,C1_CHAIN_LEFT=40 jobs/run.slurm --data data/train/v1 --only finetune --conditions A  --seeds 44
   sbatch -J c1-AB44  --export=ALL,C1_CHAIN_LEFT=40 jobs/run.slurm --data data/train/v1 --only finetune --conditions AB --seeds 44
   ```

   7 条日志最后都是 `C1_JOB_DONE` 之后，在登录节点汇总：`python scripts/summarize.py --runs runs`（结果在 `runs/summary.md`）。
   集群限制同时排队的作业数、或者不想占太多卡的话，也可以只交一条，按顺序全部跑完：

   ```bash
   sbatch --export=ALL,C1_CHAIN_LEFT=40 jobs/run.slurm --data data/train/v1
   ```

   - 作业会自己读出时限，快到点时把训练/推理进度存好后正常结束，并在开头就排好下一个作业接着跑，直到全部完成（日志最后是 `C1_JOB_DONE`）。所以时限短（比如 1 小时）也能跑完，只是要多排几次队。
   - 如果日志里出现“提交失败，需要手动再交一次同样的命令”（有的集群不允许在作业里提交作业），等这个作业结束后手动再交一次同样的 `sbatch` 命令即可，进度不会丢。
   - **同一组同一个种子只能有一条在跑**（不要把上面某一行交两次）。
   - 估计（V100）：每条训练约 96 步、每步约 80 秒，共 2 小时出头，再加推理约 1 小时；基线约 1 小时。
   - **所有组必须在同一种显卡上跑**（分数才可比）；分区里有不同型号的卡时，用 `--gres=gpu:型号:1` 或 `--constraint` 固定型号。
6. 结果打包方法同上面第 5 步。

## 模型部署（Qwen3-8B，一次）

训练和推理都在本地加载 Qwen3-8B（4 位量化，不需要另外部署服务），只要把模型文件下到一个目录、核对好就行。**在能上网的节点（超算一般是登录节点或数据传输节点）上做**，计算节点不用联网。

1. 选目录：模型约 16GB，训练检查点和结果另需几 GB。家目录空间小的话放到大空间目录，例如：

   ```bash
   export C1_MODEL_DIR=/大空间目录/models/Qwen3-8B
   ```

   不设就默认 `~/models/Qwen3-8B`。

2. 下载（三选一，下完都会自动核对）：

   ```bash
   source .venv/bin/activate
   # A. Hugging Face 国内镜像（我们超算就是这样下的）
   export HF_ENDPOINT=https://hf-mirror.com
   python scripts/download_model.py
   # B. 魔搭 ModelScope
   pip install modelscope
   python scripts/download_model.py --source modelscope
   # C. 你们集群已经有 Qwen3-8B（公共模型目录）或者别处拷来的：放到 C1_MODEL_DIR 后只核对
   python scripts/download_model.py --verify-only
   ```

   最后一行是 `C1_MODEL_OK … 12 个文件全部和参照一致` 就好了。如果报“不一致”，说明那个来源的文件版本和我们用的不同，**不要用**，删掉不一致的文件换另一种方式下载。核对通过后会在模型目录的上一级写 `model-manifest.json`，训练、推理开始前会检查它。

3. 作业里指定同一个路径：如果设了 `C1_MODEL_DIR`，在 `jobs/run.slurm` 里取消 `export C1_MODEL_DIR=...` 那行的注释，改成同一个路径。

4. 微调出来的 LoRA 不用单独部署：训练完会存在 `runs/train/<组>-s<种子>/checkpoint-*`，选阶段和测试集推理时脚本自动加载。

## 可能遇到的问题

- **训练时显存不够（CUDA out of memory）**：告诉我们卡的型号和报错，不要自己改 `config/experiment.json`（改了配置，前后结果就不能比了）。推理时显存不够会自动把一批拆小重试，不用管。
- **下载模型失败**：多半是网络问题，换用“模型部署”里的另一种方式，重新运行时已下载的部分会保留。
- **报“模型记录缺失或版本不对”**：说明模型没用 `scripts/download_model.py` 下载或核对，或者作业里的 `C1_MODEL_DIR` 和下载时不一样。
- 其他报错：把终端最后几十行和 `runs/logs/` 里对应的日志发给我们。

## 实验设计（供参考）

| 组 | 做法 |
| --- | --- |
| B0 | 不微调 + P2 提示词 |
| B1 | 不微调 + V1.2 规则提示词 |
| A | QLoRA，只用 A 版（第一人称）文本训练，3 个种子 |
| AB | QLoRA，A、B 两版（第一人称、第三人称）一起训练，3 个种子 |

- 训练集：252 个事件（A 组 252 条，AB 组 504 条），标签来自 DeepSeek 老师模型、经人工抽检定稿。
- 开发集：20 个事件（40 条），只用来选训练阶段；测试集：48 个事件（96 条），选好阶段后只评一次。
- 训练：4 位量化（nf4）的 Qwen3-8B 加 LoRA（r=16、alpha=32），学习率 2e-4、余弦衰减，等效批大小 16，3 个阶段；A、AB 两组更新步数相同。样本顺序按种子事先排好，中途续跑和一次跑完结果一致。
- 精度自动选择：显卡支持 bf16 就用 bf16，否则用 fp16；实际用的显卡和精度会写进每次运行的记录。
- **关于 V100 的精度**：代码注释和 `config/experiment.json` 里写的是“V100 用 fp16”，这是写错了。PyTorch 的 `torch.cuda.is_bf16_supported()` 把软件模拟也算作支持，所以在 V100 上 `auto` 实际会选 **bf16**。我们在交大超算 V100 上的冒烟测试、两个基线也都是 bf16（运行记录里写的是 `bfloat16`），README 里“每步约 80 秒、一组约 3—3.5 小时”的估算就是按 bf16 实测的。**请不要改成 fp16**：保持 bf16，结果才能和我们已有的基线对上；fp16 训练也更容易出现 NaN。只要所有组都在同一种卡上用同一种精度，`summarize.py` 就能正常汇总。
