# NCLIPv3.2

**NCLIP: Anomaly Detection with CLIP**

## 项目简介

本项目是基于 CLIP (Contrastive Language-Image Pre-training) 的异常检测方法，通过引入多个创新模块（Adapter、MultiFusion、Discriminator）来提升异常检测性能。

## 主要特性

- ✅ 基于 CLIP 的零样本/少样本异常检测
- ✅ 支持多种数据集（MVTec、VisA、RealIAD 等）
- ✅ 模块化设计，易于扩展
- ✅ 提供完整的训练和测试脚本
- ✅ 支持模型复杂度分析（FLOPs、Params）

## 项目结构

```
NCLIPv3.2/
├── CLIP_surgery/          # 核心模型代码
│   ├── Adaper.py         # 适配器模块
│   ├── MultiFusion/      # 多尺度融合模块
│   ├── Discriminator/    # 判别器模块
│   └── Prompt_Learner/   # 提示学习模块
├── dataset/              # 数据集处理
├── utils/                # 工具函数
│   ├── metrics.py       # 评估指标
│   ├── process_utils.py # 处理流程
│   └── visualization.py # 可视化工具
├── smiyc_test/          # SMIYC 数据集测试
├── train.py             # 训练脚本
├── test.py              # 测试脚本
├── test_realiad.py      # RealIAD 数据集测试
└── 11_benchtest.py      # 性能基准测试
```

## 安装

### 1. 克隆仓库

```bash
git clone https://github.com/你的用户名/NCLIPv3.2.git
cd NCLIPv3.2
```

### 2. 创建虚拟环境

```bash
conda create -p ./env python=3.8 -y
conda activate ./env
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 下载预训练模型

下载 CLIP 预训练模型并放置到指定目录：
- ViT-L/14@336px 模型

## 快速开始

### 训练

```bash
# 在 VisA 数据集上训练
bash train.sh

# 或使用自定义配置
python train.py \
  --pretrain_clip_root /path/to/clip \
  --dataset_name visa \
  --dataset_path /path/to/visa \
  --adapter_name RA \
  --multifusion_name RFM \
  --discriminator_name MHAM
```

### 测试

```bash
# 测试单个数据集
bash test.sh

# 测试 RealIAD 数据集
bash 04_test_realiad_local.sh

# 性能基准测试
bash 10_benchtest.sh
```

## 模型配置

本项目支持多种配置组合：

### Adapter 类型
- `RA`: ResAdapter (推荐)
- `NA`: No Adapter (基础模型)

### MultiFusion 类型
- `RFM`: Residual Fusion Module (推荐)
- `GLCF`: Global-Local Context Fusion
- `NF`: No Fusion

### Discriminator 类型
- `MHAM`: Multi-Head Attention Module (推荐)
- `TTA`: Test-Time Adaptation
- `ori`: Original CLIP

## 模型复杂度分析

运行基准测试会自动输出模型复杂度：

```bash
bash 10_benchtest.sh
```

输出示例：
```
Parameter Count by Component:
  CLIP Model: 427.94 M
  Adapter: 0.59 M
  MultiFusion: 9.44 M
  Discriminator: 3.25 M
  Prompt Learner: 0.04 M
  Total: 441.27 M

Estimated Complexity (input size: 336x336):
  FLOPs: 192.35 G
  Params: 441.27 M
```

## 支持的数据集

- MVTec AD
- VisA
- RealIAD
- SMIYC
- 以及其他自定义数据集

## 评估指标

- Image-level: AUROC, AP, F1-max
- Pixel-level: AUROC, AP, F1-max

## 实验结果

### VisA 数据集

| Method | Image AUROC | Pixel AUROC |
|--------|-------------|-------------|
| NCLIP (Base) | XX.X | XX.X |
| NCLIP (Full) | XX.X | XX.X |

### RealIAD 数据集

| Category | Image AUROC | Pixel AUROC |
|----------|-------------|-------------|
| Average | XX.X | XX.X |

（请根据实际实验结果更新表格）

## 可视化

项目支持生成异常图可视化：

```bash
python test.py --need_visualization True --save_fig_dir ./results/figures
```

## 依赖项

主要依赖：
- Python >= 3.8
- PyTorch >= 1.9.0
- torchvision >= 0.10.0
- CLIP
- numpy
- Pillow
- opencv-python
- thop (可选，用于 FLOPs 计算)

完整依赖列表见 `requirements.txt`

## 常见问题

### Q1: 如何添加新的数据集？
参考 `dataset/dataset.py` 和 `dataset/generate_dataset_json/` 中的实现。

### Q2: 如何调整模型配置？
修改对应的 shell 脚本或直接传递命令行参数。

### Q3: 如何使用预训练权重？
下载权重文件后，通过 `--checkpoint_path` 参数指定。

## 引用

如果你使用了本项目，请引用：

```bibtex
@misc{nclip2024,
  author = {你的名字},
  title = {NCLIPv3.2: Anomaly Detection with CLIP},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/你的用户名/NCLIPv3.2}
}
```

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 致谢

- [CLIP](https://github.com/openai/CLIP)
- [WinCLIP](https://github.com/caiyuanhao1998/WinCLIP)

## 联系方式

- 作者：你的名字
- 邮箱：your.email@example.com
- GitHub：https://github.com/你的用户名

## 更新日志

### v1.0.0 (2024-XX-XX)
- 初始版本发布
- 支持 VisA、MVTec、RealIAD 数据集
- 实现完整的训练和测试流程

---

**注意**：请根据你的实际情况更新上述内容，特别是：
1. 实验结果数据
2. 作者信息
3. GitHub 用户名
4. 邮箱地址
5. 具体的依赖版本
