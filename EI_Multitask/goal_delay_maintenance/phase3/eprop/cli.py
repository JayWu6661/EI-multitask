"""命令行入口（保留旧参数名，废弃参数接受但忽略，保证旧命令可用）。"""
import argparse
import sys
from pathlib import Path

# 从 phase3 直接运行 python -m eprop.cli 时也能找到 EI_Multitask。
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch

from .trainer import train
from .models import METHODS


def build_parser():
    ap = argparse.ArgumentParser(
        description='E/I 多任务训练与 BPTT 对照',
        epilog='STDP-eprop 推荐起点 --arms eprop_i_feedback --stdp --task_adam '
               '--population_e 0.1 --population_i 0.001 --population_i_hz 35。'
               '仅方向调制用 --stdp_beta_s 0。关闭两项 beta 可核对原始任务梯度。')
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--rule', default='delaydm1')
    ap.add_argument('--rules', nargs='+', default=None,
                    help='多任务：按 step 轮换任务列表（覆盖 --rule）')
    ap.add_argument('--delays', type=float, nargs=4, default=[200., 600., 1000., 1400.])
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--g_lr', type=float, default=2e-4)
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt_every', type=int, default=1000)
    ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument('--eval_trials', type=int, default=32)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--arms', nargs='+', choices=list(METHODS), default=None)
    ap.add_argument('--poisson_hz', type=float, default=None)
    ap.add_argument('--grad_ema_beta', type=float, default=0.0)
    ap.add_argument('--warmup_ms', type=float, default=0.0)
    ap.add_argument('--task_loss_weight', type=float, default=1.0)
    ap.add_argument('--no_input_noise', action='store_true')
    ap.add_argument('--eprop_gamma', type=float, default=1.0)
    ap.add_argument('--firing_homeo_reg', type=float, default=0.0)
    ap.add_argument('--firing_homeo_target_e_hz', type=float, default=15.0)
    ap.add_argument('--firing_homeo_target_i_hz', type=float, default=20.0)
    ap.add_argument('--firing_homeo_lambda', type=float, default=0.98)
    ap.add_argument('--firing_homeo_only_e', action='store_true')
    ap.add_argument('--fr_grad_weight', type=float, default=0.0)
    ap.add_argument('--stdp', action='store_true',
                    help='仅调制 e-prop 的 EE 任务迹。同一 trial 内统计配对，不减基线')
    ap.add_argument('--stdp_post_adam', action='store_true',
                    help='配合 --stdp，按关联和权重调制 EE 的 Adam 净位移，替代资格迹倍率')
    ap.add_argument('--stdp_floor', type=float, default=.1, help='保留的最小更新比例')
    ap.add_argument('--stdp_wmax', type=float, default=2., help='增强软上界，以 g_ref_ee 为单位')
    ap.add_argument('--stdp_pair_lr', type=float, default=0.,
                    help='正值配合 --stdp 使用成对 STDP，按 g_ref_ee 为单位直接更新，替代旧倍率')
    ap.add_argument('--stdp_beta_s', type=float, default=.8)
    ap.add_argument('--stdp_beta_d', type=float, default=.2)
    ap.add_argument('--stdp_plus_ms', type=float, default=20.)
    ap.add_argument('--stdp_minus_ms', type=float, default=20.)
    ap.add_argument('--stdp_history_ms', type=float, default=500.)
    ap.add_argument('--stdp_kappa', type=float, default=1., help='旧配置兼容参数，新倍率不使用')
    ap.add_argument('--task_adam', action='store_true', help='共享权重，按任务保存 Adam 状态')
    ap.add_argument('--population_e', type=float, default=None, help='E 群体均值平方偏差权重，B 取 0.1')
    ap.add_argument('--population_i', type=float, default=None, help='I 群体单侧超限平方权重')
    ap.add_argument('--population_e_hz', type=float, default=25.)
    ap.add_argument('--population_i_hz', type=float, default=35.)
    ap.add_argument('--steady_pool', type=int, default=0)
    ap.add_argument('--steady_warmup_ms', type=float, default=-1.0)
    ap.add_argument('--steady_refresh', type=int, default=20000)
    ap.add_argument('--i_grad_scale', type=float, default=1.0)
    ap.add_argument('--task_default_delays', action='store_true')
    ap.add_argument('--task_bias', default='')
    ap.add_argument('--cluster_json', default='')
    ap.add_argument('--external_scale', type=float, default=1.0)
    ap.add_argument('--input_shift', type=float, default=None,
                    help='整流前减去的固定偏移，未指定时沿用配置，旧配置默认为 0')
    ap.add_argument('--encoder_scale', type=float, default=1.0)
    ap.add_argument('--init_sigma', type=float, default=0.2)
    ap.add_argument('--tonic_e', type=float, default=0.0)
    ap.add_argument('--eprop_readout', choices=['count', 'ema'], default=None,
                    help='e-prop 读出模式：count=40微步计数率（默认，需 rate_count），ema=state[9]')
    ap.add_argument('--paired_baseline', action='store_true',
                    help='配对基线：同一噪声种子先跑 x=0，读出前减去自发率')
    ap.add_argument('--paired_baseline_full', action='store_true',
                    help='配对基线的精确版：资格迹也做 e_task - e_{x=0}（成本约 2×）')
    ap.add_argument('--eager_trace', action='store_true', help='关闭 Triton 编译的资格迹（调试用）')
    ap.add_argument('--selfcheck', action='store_true', help='运行梯度数值自检（不训练）')
    # ---- 已废弃参数：接受但忽略（旧命令行兼容） ----
    for name in ('no_audit', 'pretrain_noise', 'micro_readout', 'reset_tonic'):
        ap.add_argument('--' + name, action='store_true', help=argparse.SUPPRESS)
    for name in ('audit_every', 'noise_probe_every'):
        ap.add_argument('--' + name, type=int, default=0, help=argparse.SUPPRESS)
    for name in ('task_rate_budget_reg', 'task_i_rate_reg', 'homeo_tonic_gain',
                 'homeo_tonic_hi_hz', 'homeo_target_hz', 'homeo_tonic_cap',
                 'tonic_target_hz', 'mean_rate_reg', 'mean_rate_hz',
                 'min_rate_reg', 'min_rate_hz'):
        ap.add_argument('--' + name, type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument('--firing_homeo_gain', type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument('--firing_homeo_gain_i', type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument('--task_rate_caps', type=float, nargs=4, default=[10., 10., 10., 10.],
                    help=argparse.SUPPRESS)
    ap.add_argument('--task_i_rate_cap_hz', type=float, default=30.0, help=argparse.SUPPRESS)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.selfcheck:
        from .selfcheck_grad import run_selfcheck
        sys.exit(0 if run_selfcheck(args) else 1)
    train(args)


if __name__ == '__main__':
    main()
