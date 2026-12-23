# 面向模态缺失的自适应多模态推荐

当商品缺图、缺文本或两者同时缺失时，哪些内容仍然可信？本项目用可见特征做频域融合，再结合邻居检索和协同预测补全缺失信息。模型根据可用证据调整补全强度。

## 方法

1. [频域融合](models/spectral.py) 将可见模态映射到统一空间，通过 FFT 和可学习滤波器提取频带表示，以可见性、频带能量和跨模态一致性控制融合。
2. [双来源补全](models/completion.py) 从相似物品检索内容方向，同时由协同表示预测缺失内容。结合供体覆盖、方向一致性和协同支持分配权重，限制补全残差。
3. [偏好对齐](models/preference.py) 将用户行为与物品内容联系起来。训练使用 LightGCN、BPR 排序及辅助损失，模型选择只看验证集。

详见[模型说明](docs/MODEL.md)与[评估协议](docs/PROTOCOL.md)。

## 测试集结果

与复现的 DGMRec 相比，表中为三个随机种子测试指标均值的相对变化。各数据集独立计算。

| 数据集 | Recall@20 | NDCG@20 |
|---|---:|---:|
| Baby | +6.99% | +6.37% |
| Sports | +8.98% | +10.78% |
| Clothing | +5.73% | +7.18% |
| TikTok | −3.06% | −2.38% |

三个 Amazon 数据集均有提升，TikTok 三模态实验低于基线。参见[完整对比](docs/full_vs_dgm.md)。这些结果来自已有实验，下面的合成数据测试只检查训练和评估流程。

## 无需下载数据的快速测试

使用独立的 Python 3.9 环境。首次准备加载器需要连接 GitHub。

```bash
python -m pip install -r requirements.txt
python prepare_loaders.py
python tests/smoke.py
```

[准备脚本](prepare_loaders.py) 从 [DGMRec](https://github.com/ptkjw1997/DGMRec) 的固定提交获取两个数据模块，核验 Git 文件哈希，并移除预提取特征不需要的图像与 LMDB 导入。测试覆盖六种模型配置、梯度、两轮训练、检查点恢复和测试入口。

## 训练与评估

按[数据说明](docs/DATA.md)准备有权使用的交互、预提取特征和固定缺失掩码。以 Baby 为例，在 `data/baby/` 放置 `baby.inter`、`image_feat.npy`、`text_feat.npy`、`mask_uniform.npy`。仅从可信来源加载包含 Python 对象的掩码及检查点。

```bash
python data/prepare.py --dataset baby
python train.py --config configs/baby.json --seed 999 --output outputs/baby/full_seed999
python evaluate.py --checkpoint outputs/baby/full_seed999/best.pt --output outputs/baby/full_seed999/test
```

训练集构建协同图，验证集按 Recall@20 选模，独立测试入口恢复最佳检查点。运行消融实验：

```bash
python scripts/run_ablation.py --dataset baby --seed 666 --output outputs/baby/ablation_seed666 --evaluate-test
```

仓库不含数据、训练日志或预训练权重。第三方数据和工具来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
