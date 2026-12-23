# Dataset format and origin

每个数据集目录包含 `<dataset>.inter`、`image_feat.npy`、`text_feat.npy`、固定缺失掩码、`groups.npz`。TikTok还包含 `audio_feat.npy`。特征行为物品ID，交互至少包含整数 `userID/itemID/x_label`；不重新编号或拆分。

Amazon Baby/Sports/Clothing使用已有DGMRec来源特征与交互，实验当前固定 `mask_uniform.npy`；TikTok使用已有MMHCL作者提供的图像/文本/音频特征、DGMRec来源交互和 `mask_official.npy`。数据是特征矩阵，不包含原始商品图像或视频。

TikTok MMHCL特征版本：`7c5f435183175c2470a381d593fe36b40526da35`，https://huggingface.co/datasets/Xu-SII-BNU/MMHCL/tree/main/Tiktok 。DGMRec交互/掩码来源：https://github.com/ptkjw1997/DGMRec 。MMHCL的 `test.json` 对应本协议验证 `x_label=1`，`val.json` 对应本协议测试 `x_label=2`；本仓库始终按inter标签，不根据JSON名称互换。

双模态掩码键为 `t/v/all`；三模态为 `t/v/a/tv/ta/va/all`（支持将tv写为vt）。各集合互斥，表示缺失的模态组合，`all`表示全部模态缺失。缺失特征在模型输入接口置零；模型仅保留可见内容，不把隐藏真实值用于图或补全。

`groups.npz`的训练热度字段在Amazon为 `degree`，在TikTok为 `train_counts`，均来自训练交互；`tail`沿用固定训练热度排序中最低70%物品定义，pandas平分排序约定也影响边界物品。完整/缺失分组由固定掩码定义。评价分组统计全物品排名中的组内目标命中，不先过滤推荐候选。

已整理文件是原冻结输入的普通副本；执行 `data/prepare.py` 可生成包含文件哈希、特征形状和分组统计的 `integrity.json`。重新导入的数据应提供固定mask；没有groups时脚本按训练交互生成。不会自动重新采样mask来改善结果。
