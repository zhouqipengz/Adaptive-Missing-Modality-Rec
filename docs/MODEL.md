# Model implementation map

调用链为 `CompletionRec → PreferenceAlignedRec → MaskAwareSpectralRec`，它们共同实现一个推荐模型。三层对应模块复用和历史迭代关系，不代表三个独立创新。

1. `models/spectral.py`：屏蔽隐藏特征，投影并归一化可见模态，沿潜在表示维度FFT。频带门利用内容统计与可见性计算相对贡献和保留强度，构建训练共现/可见内容支持的物品图。协同表示由训练用户—物品图传播获得。
2. `models/preference.py`：组织内容方向与强度接口、训练历史内容聚合、偏好对齐损失及协同/内容表示组合。
3. `models/completion.py`：由训练交互构建top30供体支持，检索估计与协同表示MLP预测构成两条内容来源。当前最终配置 `fusion_rule=support` 使用支持条件化的自适应来源分配；保留覆盖与方向一致性形成的幅度变化，在预算内接入物品和用户历史表示。不是把 `predictor_mix` 直接当成固定最终融合比例；它参与来源预算和初始化定义。

完整模型默认 `fusion=fft_gate`、`completion_block=full`、`completion_sources=dual`。TikTok支持图像/文本/音频，当前冻结配置中 `partial_missing_weight=1` 开启按缺失比例受控注入；其他数据集为双模态，其具体参数见各JSON。

正式评价调用 `prepare_prediction()` 缓存最终表示，再由 `full_sort_predict()` 给出所有候选物品得分。训练调用 `loss()`，默认使用BPR及配置中启用的偏好/预测/去噪辅助项；历史原型中的可选项以冻结参数为准。

消融由 `engine.runtime.apply_arm()` 显式应用：`mean05/mean1`整体替代融合，`no_completion`整体旁路补全及专属损失。按替代版本重新训练，不能将Full的已训练权重直接切换结构后当成同一种消融。

频域FFT作用于学习到的潜在坐标，不能直接称为原图像/文本的物理频率。门值、支持覆盖和方向一致性是确定性控制量；当前方案未进行概率校准。模块的实验收益边界见已有测试主表与消融记录。
