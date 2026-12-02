# Forestcraft 训练环境维护指南

以下命令在训练工作站的仓库根目录执行。工作站使用已登录的 Colab ADC、用户级 systemd，以及 `~/.cache/forestcraft-colab-v30` 中的控制脚本、运行包、实例登记和恢复记录。G4 运行 PPO learner 及本地采集器，TPU v6e-1 接收权重、做推理并回传采样轨迹。模型和轨迹走云端直连。

当前 0.114.0 训练环境选用 RitsuLib 官方 dev 构建 `fb707e2a`。核对 `mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll` 时，SHA-256 应为 `7efabd67071354aaeb2d5686645a2874b547944a379c1390396fe1a444145b12`。G4 初始化器识别旧训练包中的 0.6.16.1，在独立目录准备新版，由新的模拟进程加载。启动器为模拟器指定私有临时目录，避免 RitsuLib 启动时遍历 Colab 共用的 `/tmp`。Windows 采集端使用同一份官方 ZIP。[上游构建](https://github.com/BAKAOLC/STS2-RitsuLib/actions/runs/46062646500)

## 刷新 G4 后

```sh
python3 game-v0.114.0/tools/colab/init_g4.py
```

1. 脚本核对分配记录、实例启动标识和运行版本。新分配的 G4 通过已有 Colab SSH 管理连接传入经过校验、可续训的恢复包，恢复模型、Adam、Muon、EMA 及课程状态，再接回采集器。相同实例上重复执行可修复模拟器。
2. 在 Notebook 的 `jupyter-children` cgroup 中，启动器从实际物理内存及 cgroup 的 `memory.max`、`memory.high` 取有效上限，将十六进制字节数传给 `DOTNET_GCTotalPhysicalMemory`。2026-12-01 实测 .NET 9.0.23 在自动探测这个上限时收到 SIGSEGV，Python 端随后出现 EOF 或 BrokenPipe。每次刷新都应重新读取上限。
3. 脚本用候选启动器完成三次原生开局、十二步行动，然后原子切换 .NET 路径。卡在游戏启动前的旧引擎由所属采集进程重建。最终输出中的 `healthy` 为真，且 `local_ranks` 包含 0–7，表示八个本地采集进程都已向新的 PPO 更新贡献样本。[初始化脚本](game-v0.114.0/tools/colab/init_g4.py) · [模拟器自检](game-v0.114.0/tools/colab/g4_runtime.py)

当前 G4 配置给 learner 保留两个物理核，八个采集进程各管 30 个环境。每局重置前用 `STS2_ACTOR_ENGINE_RECYCLE_MIB=560` 检查引擎匿名内存。实际训练参数以 G4 的 `/content/sv_rl/memory-update/train-config.json` 和已登记的 release 为准。

下一次启动妖精 Downfall 整局训练时，使用[下一轮训练配置](game-v0.114.0/tools/colab/forestcraft_downfall_config.json)。血量变化系数 `run_hp_shaping` 从 0.3 调为 0.03，非 Boss 战净掉血系数 `combat_dmg_coef` 从 0.1 调为 0.001。远端采集器在本地计算奖励，切换时同步其启动配置中的这两个系数。

工作站的验证记录以 `game-v0.114.0/python/runs/forestcraft_colab/performance_5000/` 为根目录。

**验证编译版**时，在初始化命令后加 `--require-compile`。它会检查真实 PPO 前向执行的后端。新版训练器在 `status.json` 中写入 `ppo_forward_backend` 和 `inductor_graph_calls`。整局 BF16 训练当前使用 eager。历史全模型 Inductor 对照出现过 PPO 梯度偏差，通过数值校验的局部编译方案在相同回放上的提交速度也低于普通 eager。数值验证（`downfall-deterministic-inductor/causality/verification.json`） · 提交步数测速（`downfall-deterministic-inductor/regional/natural-boundary/verification.json`）

## 持续申请同可用区的 G4 和 TPU v6e-1

```sh
python3 game-v0.114.0/tools/colab/init_tpu_v6e.py ensure
python3 game-v0.114.0/tools/colab/init_tpu_v6e.py status
```

`ensure` 检查当前采集器包和课程摘要，登记三个用户服务并启动云端直连管理。重复执行复用同名服务和正在处理的申请。用户服务管理器下次启动时会再次加载它们。工作站需保留上述缓存和登录状态；Colab 刷新只更换云端实例。[部署入口](game-v0.114.0/tools/colab/init_tpu_v6e.py)

| 用户服务 | 职责 |
| --- | --- |
| `forestcraft-colab-continue-allocation` | 核对实际分配和用量。v6e-1 申请超时或普通失败后等 12 秒再试。Colab 返回 HTTP 400、401、403、412 或 429 时等 4 分钟。 |
| `forestcraft-colab-attach-interim-pair` | 新 TPU 与当前 G4 的完整可用区名称一致时，在该 TPU 部署采集器。 |
| `forestcraft-colab-migrate-interim-pair` | TPU 落在其他可匹配区时，配合分配器寻找该区的替换 G4，通过检查点交接迁移 learner。 |
| `forestcraft-campaign-direct` | 维护登记在案的 G4 与 TPU 的直连，检查运行节点和连接状态。 |

两端必须是 **G4 与单芯片 v6e-1，并且 zone 完全相同**。等待期间现有 G4 继续训练。候选机由原分配器管理，最多同时持有三个实例。迁移流程核对恢复状态和目标机器上的实际训练，再按既有流程释放旧机。`status` 中的 `last_tpu_request` 给出最近一次请求及结果，`next_eligible` 给出下一次可申请时间；服务运行与实际分配分别显示。

## 部署和验收 v6e-1

后台服务会自动部署。下面的命令分别用于上机前检查、已分配同区设备的手动部署或修复、以及只读验收。

```sh
python3 game-v0.114.0/tools/colab/init_tpu_v6e.py check
python3 game-v0.114.0/tools/colab/init_tpu_v6e.py deploy
python3 game-v0.114.0/tools/colab/init_tpu_v6e.py verify
```

1. **核对实例和资源。** 部署器复查两端的 zone、端点和启动标识，检查 TPU 的单芯片设备及可用 CPU。现有 240 环境的配置要求至少 40 个可用 vCPU。遇到交接锁或已有迁移，由持锁的后台服务继续。
2. **恢复运行栈。** 按当前 G4 的原生引擎和轨迹版本选取采集器包，核对归档、采集器配置及整局课程的 SHA-256。优先使用通过真机探测的已有 PJRT 环境。需要隔离安装时，现有部署脚本使用兼容的 Python、PyTorch 2.9.0 CPU 轮子和 `torch-xla[tpu]==2.9.0`，计算后端由 PJRT 选择 TPU。
3. **验证设备推理。** 用当前课程生成八个原生 A10 第一幕开局，核对 v30 观测、首领路线、模型和卡池。在一台可寻址 TPU 设备上运行实际采集策略，检查合法动作输出、价值输出及 XLA 的执行计数。成功后启动一个 rank 900，管理 240 个环境。[节点部署与启动](game-v0.114.0/tools/colab/tpu_v6e/paired_tpu.py) · [真机验证程序](game-v0.114.0/tools/colab/tpu_v6e/tpu_native_probe.py)
4. **验证轨迹进入训练。** `verify` 要求当前连接和权重版本有效，G4 的 PPO 日志与按 rank 记账的日志相符，至少三次提交使用了 rank 900 的新策略样本，并有原生整局结束记录。成功输出 `state=verified`。`deploy` 和 `verify` 遇到尚待分配、交接、SSH 或首批样本时输出相应状态并以 2 退出；后台申请继续运行。

## 查看进度、备份和故障

- **训练进度。** 用 `status` 取得已登记的 learner 名称。下面的命令读取远端状态到临时文件。连续查看 `version`、`total_steps`、`sps` 与 `pid` 可判断训练是否推进。正式评测以同一冻结 EMA 的独立 40 局为一轮，目前达标条件为连续三轮各至少 28 胜。累计步数和课程达标分别记录。[评测验证](game-v0.114.0/tools/colab/verify_downfall_run_mastery.py)

  ```sh
  learner=$(python3 -c 'import json,pathlib; print(json.loads((pathlib.Path.home()/".cache/forestcraft-colab-v30/campaign-ownership.json").read_bytes())["learner_session"])')
  status_file=$(mktemp)
  colab --auth=adc download -s "$learner" /content/sv_rl/runs/forestcraft/status.json "$status_file" && python3 -m json.tool "$status_file"
  ```

- **备份。** 常规策略每两小时同步一次完整检查点，每十分钟增量同步日志，达标时额外保存。工作站镜像在 `game-v0.114.0/python/runs/forestcraft_colab/`，实际成功时间见其中 `.sync.json` 的 `last_checkpoint`。冷恢复还校验运行包、模型、优化器与 EMA。管理 SSH 暂时不可用时，当前临时 G4 有官方 Notebook/Contents 常规备份路径。用 `systemctl --user list-timers --all 'forestcraft-colab-*'` 检查调度，用下方日志确认真正写入的版本。2026-12-01 的 v61970 已在工作站独立恢复，核对了 793 个运行文件，并恢复了正在进行的 v61838 评测快照。[备份实现](game-v0.114.0/tools/colab/sync_forestcraft.py) · 冷恢复记录（`downfall-full-run/native-953a664c3206/g4-cold-restore.json`）
- **申请和部署日志。** 在 `~/.cache/forestcraft-colab-v30/throughput5000/tpu-recovery-20261130/` 查看 `official-pair-search.jsonl`、`attach-interim-pair.log`、`migrate-interim-pair.log` 和 `ordinary-contents-backup.log`。请求超时后由同一个分配器重新查询库存并退避重试。
- **SSH 占用。** 若 `status` 显示 `g4_admin_ssh=false`，查看 `~/.cache/forestcraft-colab-v30/tunnel-<learner名称>.log`。Colab 报 `Already-active SSH session (HTTP 429)` 时，断开自己占用该实例的旧 SSH 或 IDE 会话。控制服务会重连。等待期间可用官方 Notebook 接口查看训练进度。
- **PPO 有更新但本机采集异常。** 检查每次提交的 rank 和 `runs/forestcraft/engine.log`。只有 GCE 的 rank 500–502 在贡献时，重新运行 G4 初始化入口。TPU 侧则检查 `verify` 返回的 rank 900 提交和整局记录。历史实测可对照修复后的 G4 采样记录（`downfall-post-expiry-bb02c9f3-141/g4-readonly-v61006.json`）。
