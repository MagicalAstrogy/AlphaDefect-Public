# Forestcraft 训练运维源码

本目录保存本机 Forestcraft 训练期间编写的部署、采样、监控、性能实验和恢复脚本，沿用运行缓存的相对目录。这些脚本按各阶段留存，执行时需要对应实例的状态目录、授权和运行库。

G4 刷新后的恢复步骤、后端检查、同区 v6e-1 持续申请及部署、备份和故障处理统一维护在[训练环境维护指南](../../../../env_guide.md)。

工作站的验证记录以 `game-v0.114.0/python/runs/forestcraft_colab/performance_5000/` 为根目录。

在 v40915 把 G4 迁到与 TPU 相同的 `europe-west4-a`，两台后端的位置码均为 `euw4a`。沿用同一引擎和 TPU 采样进程，迁移前 10 分钟的有效采样速度为 4,784 步/秒，迁移后三个连续 10 分钟窗口分别为 5,330、5,198、5,025 步/秒。TPU 确认安装新权重的中位间隔从 8.08 秒降到 3.14 秒。迁移前记录（`tpu-zone-replacement/same-runtime-before-migration.json`） · 迁移后记录（`tpu-zone-replacement/same-runtime-after-migration.json`）

妖精先在通常首领模式下达标，再从同一份参评权重开启影之诗首领。两个阶段都按全部 210 种四体系组合评测。[首领课程与观测](../shadowverse_boss_curriculum.md)

TPU 以 rank 900 运行 240 个环境。GCE 在 `europe-west4-a` 运行三个采集进程，rank 500、501、502 各负责 10 个环境。AWS 在新加坡运行 rank 600 和 601，各负责 10 个环境。云端连接与实际 PPO 贡献（`shadowverse-bosses/cluster-direct.json`）

文件摘要和版本见 工作站归档的 `source_manifest.json`。带有本机或云账户标识的原件在本地保留，由本目录的 Git 忽略规则标记。训练权重和日志由原有同步流程写入 `game-v0.114.0/python/runs/forestcraft_colab/`。
