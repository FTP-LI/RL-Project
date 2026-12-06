# 第一次在电脑上训练XGO-Duck

这节练习从GitHub上的工程开始，最后得到两份自己训练的检查点、两个ONNX模型，以及同一组行走指令下的评分和录像。第一次按下面顺序操作，先完成基线评估，第二遍再比较修改组。全程只用电脑。[返回全流程学习手册](../../../docs/training/sim2real_learning_guide.md)

## 1　先认清两个目录

在GitHub仓库首页选择“Code→Download ZIP”，完整解压，再用VS Code打开有`project.json`的`XGO-Duck`文件夹。用Git下载时可在PowerShell执行下面两行，已有下载副本可跳过。第一行在当前目录新建`RL-Project`。

```powershell
git -c core.autocrlf=false clone --depth 1 --branch main https://github.com/FTP-LI/RL-Project.git
Set-Location RL-Project/XGO-Duck
```

在这个文件夹的PowerShell终端执行以下检查。看到True表示目录正确。发行版列表应有Ubuntu且VERSION列为2。若尚未安装WSL或还没有Linux用户名，先完成首次部署说明中的Windows安装、重启和Ubuntu首次登录，再回到这里。[首次配置WSL与Ubuntu](../../../docs/runbooks/essential_pc_workflow.md)

```powershell
Test-Path ./project.json
wsl --list --verbose
wsl -d Ubuntu-24.04 --cd "$PWD"
```

接下来都是Linux终端中的Bash命令。发行版名称按上一步实际输出填写。把以下三行保存起来；**重新打开终端时**，从Windows工程目录进入WSL，再执行这三行。

```bash
duck_project="$PWD"
source "$duck_project/scripts/setup/project_environment.sh"
work="$HOME/XGO-Duck/workspace/xgoduck_rl"
```

`duck_project`是你下载的工程，保存配方和记录。`work`是安装脚本稍后在Linux文件系统创建的训练副本，保存虚拟环境和检查点。如果提示找不到文件，执行`pwd`。输出以`/mnt/c/`开头通常表示在Windows的C盘；以`/home/`开头表示在Linux用户目录。

## 2　装好环境再开训练

```bash
cd "$duck_project"
command -v python3 git curl nvidia-smi
python3 scripts/setup/prepare_training_copy.py --verify-only
bash scripts/setup/bootstrap_linux.sh --plan-only
bash scripts/setup/bootstrap_linux.sh --mirror
```

工具检查应打印四个程序的路径。若缺少Git，先在Ubuntu中安装`git`；显卡命令缺失时，回到首次部署说明核对Windows显卡驱动和WSL2。源码校验输出应包含`Archive verified: 390 files`和本工程锁定的上游提交。带`--plan-only`的命令会打印运行目录。最后一条使用清华镜像安装锁定依赖，自动写入`records/deployment/<日期>/linux-bootstrap-*.log`。安装过程可以打开这个日志观察。重试前先看日志末尾，显卡信息、包下载、CUDA测试是不同的步骤。本次安装时，`Downloading torch (858.1MiB)`后曾有一段时间没有新行，随后依次出现`Downloaded`。等待时可在VS Code打开这份日志。等到`BOOTSTRAP_EXIT_CODE=0`再继续。若提示已有训练副本的源码哈希不同，先查清自己的实验改动，并保留副本，再为本练习准备干净工作目录。

![环境部署日志截图](environment.png)

## 3　先完成一次短训练，再找对检查点

```bash
cd "$duck_project"
bash scripts/training/run_smoke.sh baseline
```

看到`SMOKE_EXIT_CODE=0`后进入这次新建的`records/experiments/baseline_smoke_…`，打开`training-request.json`，复制`run_name`的值。以下第一行的引号中填入该值。在Linux终端中执行，预期只列出这次运行的一个文件。

```bash
run_name="填入这次运行的run_name"
cd "$work"
find logs/rsl_rl/xgoduck_velocity -path "*${run_name}/model_4.pt"
```

编号从0开始，5次迭代的最后一个检查点名为`model_4.pt`。训练时可以在VS Code打开本次运行的`training.log`看迭代；终端中迭代开始前还会有仿真内核初始化输出。

下图是本次基线训练的终端原图。看到`Episode_Termination/fell_over`，表示采样过程中发生过摔倒。这一行属于训练器的统计，完整的前进与转向评分要在下一节用固定指令单独测。

![基线训练终端](training-window.png)

![短训练日志截图](train.png)

## 4　导出模型，分别检查数值和动作

沿用上面的`run_name`。第一个命令保存检查点路径。如果未找到唯一一个文件，请核对运行名称再继续。

```bash
cd "$work"
ckpt=$(find logs/rsl_rl/xgoduck_velocity -path "*${run_name}/model_4.pt")
onnx="${ckpt%.pt}-walk.onnx"
test -f "$ckpt" && test ! -e "$onnx" && uv run --locked --offline python scripts/export.py Mjlab-Velocity-Flat-XgoDuck --checkpoint-file "$ckpt" --num-envs 1 --onnx-file "$onnx"
```

导出完成会打印`Written`和ONNX路径。再次运行前确认目标文件名；已导出同一模型时可以直接使用它。下面第一条让ONNX驱动仿真，并把相同观测交给原网络，逐帧对比动作。第二条独立检查站立和运动，每条指令2个环境、各2秒。

```bash
uv run --locked --offline python "$duck_project/scripts/validation/validate_export.py" --checkpoint "$ckpt" --onnx "$onnx" --output-dir "$duck_project/records/evaluations/export-$run_name" --steps 1000 --seed 42
bash "$duck_project/scripts/validation/run_fixed_evaluation.sh" --preflight --onnx "$(realpath "$onnx")"
```

第一项打开输出目录的`export-validation.json`，核对`steps_completed`、`mismatch_frames`和`status`。第二项跟随终端最后的`EVALUATION completed`路径，打开`evaluation.json`和`videos/forward_env0.mp4`。录像只展示第一个环境，表中的生存率统计两个环境。完成两秒代表这一小段存活，速度误差还要另看。

本次评估启动时，ONNX Runtime输出过`GPU device discovery failed`。评估脚本指定CPU计算ONNX动作、CUDA运行物理仿真。遇到同一条提示，查看后面的帧数是否递增，再用最终状态和退出码判断本次有没有跑完。

仿真画面打不开时，先确认第2节CUDA测试通过，再用上面的评估脚本生成MP4。该脚本使用EGL离屏渲染。它会把标准输出同步保存到`records/evaluations/console-*.log`。

![导出与核验日志截图](export.png)

## 5　只改奖励权重，做一次对照

在训练副本执行下列命令。补丁把线速度跟踪奖励从3.0调到3.3，两组都用256个环境、种子42和5次更新。

```bash
cd "$work"
git apply --check "$duck_project/configs/experiments/velocity_tracking.patch" &&
git apply "$duck_project/configs/experiments/velocity_tracking.patch" &&
bash "$duck_project/scripts/training/run_smoke.sh" candidate
```

读取这次`candidate_smoke_…`的`run_name`，重复第3节的检查点查找和第4节的导出、数值核验。做固定指令对照时，两组使用同一份原始仿真配置。以下命令先还原本次补丁，再运行候选的短评估。

```bash
cd "$work"
git apply --reverse --check "$duck_project/configs/experiments/velocity_tracking.patch" &&
git apply --reverse "$duck_project/configs/experiments/velocity_tracking.patch" &&
bash "$duck_project/scripts/validation/run_fixed_evaluation.sh" --preflight --onnx "$(realpath "$onnx")"
```

## 本次实测结果

输入为GitHub提交`4bcadd8`的电脑端源码、配方与脚本。我们从远端新建独立的浅克隆，按目录检出电脑端材料，并允许Git复用本机已有对象。WSL2、Ubuntu、NVIDIA驱动和uv已安装。保留下载缓存，在独立Linux目录新建训练副本和虚拟环境，使用清华镜像同步依赖。两组使用同一张显卡，分别从冻结配方开始短训练。完整过程可从本机工程的`records/experiments/pc-first-run-20261206/`复查。

按安装日志的开始时间和写完时间，本机部署约380秒。按训练请求到退出码落盘计，基线约53秒，候选约33秒，包含启动开销。两组均完成5次更新。分别导出各自的最后一个检查点，每组1000帧闭环检查均有0帧动作超出容差。下表另用固定指令评估，每格只统计两个仿真环境的首次回合。平面速度误差按实际速度与指令速度之差的向量长度逐时刻平均，再对回合取平均。前进指令为0.15m/s。转向还需看机器可读结果中的角速度误差`yaw_mae_rad_s`。

| 指令 | 基线存活数 | 候选存活数 | 基线平面速度误差（m/s） | 候选平面速度误差（m/s） |
| --- | ---: | ---: | ---: | ---: |
| 停止 | 2/2 | 0/2 | 0.0028 | 0.2238 |
| 前进 | 2/2 | 0/2 | 0.1469 | 0.3422 |
| 后退 | 2/2 | 0/2 | 0.1008 | 0.1834 |
| 左转 | 2/2 | 0/2 | 0.0032 | 0.1967 |
| 右转 | 2/2 | 0/2 | 0.0045 | 0.2387 |

**亲手判读。** 先看两组前进录像，再比较上表中的前进误差。同一组能撑满2秒，也可能一直偏离指令速度。这里只测一个评估种子，每条指令各测两个短回合，比较奖励权重对稳定步态的影响还需独立种子和更长评估。[基线前进录像](baseline-forward.mp4) · [候选前进录像](candidate-forward.mp4) · [训练配方、模型指纹及逐指令评分](results.json)

| 基线前进，1.96秒 | 候选前进，1.20秒 |
| --- | --- |
| ![基线前进录像末段](forward-end-baseline.png) | ![候选前进录像末段](forward-end-candidate.png) |

两张图取自各自首次回合的末段，时间标在左上角。基线的两个环境都撑满2秒，但前进速度误差接近指令本身。候选的两个环境均摔倒。

各条件已从保存的轨迹独立复算评分，并逐帧解码录像。训练终端图直接截自本次可见窗口。带标题的日志图截取自浏览器打开的实际日志选段。两张仿真图分别取自对应模型的前进录像。实机操作留在全流程手册第7课。
