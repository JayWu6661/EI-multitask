"""e-prop 训练包（对齐 IGITUGraz/eligibility_propagation 的结构）。

模块划分：
- spikes: 替代梯度 psi（surrogate pseudo-derivative）
- lif:    E/I 电导突触 LIF 的动力学入口（复用 independent_ei_network 的实现）
- traces: 资格迹（epsilon_x/epsilon_g/epsilon_v/e_trace），Triton 编译 + eager 参考
- learning: 学习信号（delta -> L_E -> L_I feedback）与三因子梯度
- homeostasis: firing-rate homeostasis（精确资格迹梯度）
- readout: task-step 计数率 / EMA 读出特征、masked loss、性能
- models: 网络子类、构建、优化器、config 加载
- tasks: 任务批量生成与评估
- trainer: 训练循环、ckpt/resume、日志
- cli: 命令行入口
"""
ALGORITHM = 'explicit_eligibility_traces_v2'
METHODS = ('bptt', 'eprop', 'eprop_i_feedback')
EPROP = dict(bptt=0, eprop=1, eprop_i_feedback=2)
TAGS = ('ee', 'ie', 'ei', 'ii')
LABELS = dict(ee='E->E', ei='E->I', ie='I->E', ii='I->I')
