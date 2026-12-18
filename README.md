# EI-multitask 训练脚本

本仓库只收录 EI-SRNN（independent-matrix conductance-based E/I recurrent network）的**训练相关脚本**，
用于让后续的代码修改有版本记录。它不包含数据、checkpoint、日志与运行产物。

## 目录

| 路径 | 内容 |
|---|---|
| `EI_Multitask/train_independent_ei.py` | **BPTT 主训练器**（`--rule all` 20 任务 / 单任务，Adam/Muon，lr schedule，结构模块度、率正则、噪声探针等）|
| `EI_Multitask/train_independent_ei_backup_20261028_191122.py` | 600k 模型（2026-10-25 训练完成）当时那版训练器，442 行；用于对照修改记录 |
| `EI_Multitask/train_ei.py`, `train_slow_synapse.py`, `slow_synapse_variant.py`, `run_resilient.py` | 更早的训练入口 / 慢突触变体 / 断点续跑包装 |
| `EI_Multitask/validate_*.py` | 梯度与 BPTT 的数值验证脚本 |
| `EI_Multitask/{independent_ei_network,ei_network,ei_independent_triton,ei_triton}.py` | 网络动力学（电导型 LIF、独立 4 块耦合、Triton 反向）|
| `EI_Multitask/toolkit/` | 任务采样、损失、性能、优化器分组、梯度裁剪（`training.py` 等）|
| `pytorch/config.py`, `task.py`, `task_shorter.py`, `analysis/clustering.py` | 任务与超参定义（`TASK_SET=short` 用 `task_shorter.py`）|
| `EI_Multitask/goal_delay_maintenance/phase3/eprop/` | **eprop 训练包**：`cli.py`/`trainer.py`（eprop/STDP/群体率）、`learning.py`、`traces.py`、`hemostasis.py`、`models.py`、`readout.py`、`tasks.py`、`spikes.py`、`bptt.py`、`struct_q_train.py`、`stdp_train.py` 及诊断探针 |
| `EI_Multitask/goal_delay_maintenance/phase3/train_eprop_compare.py` | eprop 训练旧路径兼容入口 |
| `.../phase3/legacy/train_eprop_compare_pre_refactor.py` | 重构前的 eprop 单文件训练器（归档）|

## 环境

- Python 3.10，CUDA + Triton（`strategy=triton`）、numpy、torch、scikit-learn、networkx
- 环境变量：`TASK_SET=short`（本项目的 20 任务均用 short 版）、`KMP_DUPLICATE_LIB_OK=TRUE`、`PYTHONIOENCODING=utf-8`
- 运行 BPTT 时工作目录为 `EI_Multitask/`；运行 eprop 时工作目录为 `EI_Multitask/goal_delay_maintenance/phase3/`，并把 `EI_Multitask/` 与仓库根加入 `PYTHONPATH`

## 训练入口

### BPTT（20 任务）

```
cd EI_Multitask
set TASK_SET=short
python train_independent_ei.py --rule all --n_e 205 --n_i 51 --dt 0.5 --strategy triton --window 0 \
  --lr 4e-3 --g_lr 4e-3 --batch 8 --seed 1 --steps 400000 \
  --g_normalized --g_ref_ee 0.006 --g_ref_ie 0.012 --g_ref_ei 0.099 --g_ref_ii 0.1783 \
  --tau_de 100 --tau_di 120 --tau_r 0.001 --rate_reg 0.1 --rate_target_hz 25 \
  --steady_pool 512 --steady_refresh 5000 --steady_chunk 32 --block 400 \
  --task_bias "dmsnogo=5.0,contextdm1=5.0,dmsgo=5.0,dm2=5.0,multidm=5.0,contextdelaydm2=5.0,dm1=5.0,contextdelaydm1=5.0" \
  --init_mode gauss --init_sigma 0.4 --out <run_dir>
```

600k 模型的完整配方见 `train_independent_ei_backup_20261028_191122.py` 同期的
`goal_delay_maintenance/phase2_tau100_120/ckpt_bundle_600k_20261026/README.md`：
lr 4e-3 → 1e-3 → 2e-3 → 5e-4 → 2e-4 分段续训，共 600k 步，20 任务均值 0.9203（8-batch 协议）。

### eprop / STDP

```
cd EI_Multitask/goal_delay_maintenance/phase3
python -m eprop.cli --run_dir <cfg_dir> --out <run_dir> --steps 20000 --batch 8 --seed 1 \
  --rules fdgo reactgo ... dmcnogo --task_default_delays --arms eprop_i_feedback \
  --lr 1e-4 --g_lr 1e-4 --init_sigma 0.2 --input_shift 0.5 --task_adam \
  --stdp --stdp_post_adam --stdp_floor 0.1 --stdp_wmax 2.0 \
  --stdp_plus_ms 20 --stdp_minus_ms 20 --stdp_history_ms 500 \
  --population_e 0.1 --population_i 0.001 --population_e_hz 25 --population_i_hz 35 \
  --ckpt_every 1000 --eval_every 1000 --eval_trials 8 --device cuda
```

纯 STDP（无误差）预训练：`python -m eprop.stdp_train --run_dir <cfg_dir> --out <run_dir> --rule official --optimizer adam --ltd 1.0 --lr 1e-4 --steps 20000 --batch 8 --duration_ms 1000 --ckpt_every 1000 --seed 1`

结构模块度 Q 预训练：`python -m eprop.struct_q_train --run_dir <cfg_dir> --cluster_json <labels.json> --out <run_dir> --steps 6000 --lr 1e-3 --fr_weight 1.0 --fr_target 3.0 --q_ratio 1.0 --q_scope ee`

## 修改记录 / 复现说明

- `train_independent_ei.py` 相对 2026-10-28 备份（442 行）已增至约 2100 行，新增约 90 个可选参数与约 45 个函数；**已有参数默认值未改动**，老命令仍可运行。
- 2026-10-25 的 600k 训练的 **lr 分段切换步数没有记录**（arguments.json 只保留最后一段：resume 起点 582017、lr 2e-4、17983 步），因此只能“按配方”复现，不能逐位复现；GPU 非确定性同样存在。
- `--fr_homeo_*`、`--struct_q_*`、`--background_only`、`--input_shift` 等为后续加入的选项，默认关闭，不影响旧实验。