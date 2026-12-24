# Ghost-Imaging-3D

**Physics-guided 3D reconstruction from low-sampling ghost imaging**

三维鬼成像物理仿真与轻量重建网络。给定少量模拟桶探测测量值，恢复二维深度切片，并通过多视角几何反投影重建汽车点云。

[📊 实验结果](#results) · [▶ 3D 重建预览](#reconstruction) · [系统架构](#method) · [复现实验](#quick-start)

> **48** 辆 ShapeNet 汽车 · **384** 个观察视角 · **3** 档低采样率 · **4** 种算法对照  
> LiteUnfold V3 在 5% 采样率下达到 **0.957 IoU**；相较本项目的 TransUNet64 基线，FP32 推理约快 **8.9×**。

<a id="reconstruction"></a>

## 3D Reconstruction · 三维重建

### GI / TV / LiteUnfold V3

![Actual held-out ShapeNet car point clouds: reference, GI, TV and LiteUnfold V3 at 1%, 2% and 5% sampling](results/paired_cars.png)

同一辆独立测试汽车，由 8 个视角与已知深度分箱生成的实际点云。三行分别为 1%、2%、5% 采样率；四列分别为参考点云、GI、TV、LiteUnfold V3。统一尺度与观察方向，直接呈现背景噪点与轮廓恢复。

### TransUNet64 · FP32

![Actual held-out ShapeNet car point clouds: reference and TransUNet64 at 1%, 2% and 5% sampling](results/transunet_paired_cars.png)

同一测试汽车的 TransUNet64 对照。两张图均直接提取自原始 Colab 已保存的正式实验输出（不是重新生成的效果图）；参考点云来自已知深度分箱下的栅格化表面。

[LiteUnfold V3 / GI / TV 原始输出](https://colab.research.google.com/drive/1N94iLv1I58M_uUeLnal5s7oIv5yhiu_9#scrollTo=1dyI27yjHOBC) · [TransUNet64 FP32 原始输出与日志](https://colab.research.google.com/drive/1N94iLv1I58M_uUeLnal5s7oIv5yhiu_9#scrollTo=YOwZT__KPAKx)

<a id="method"></a>

## Method · 物理模型与网络设计

### 01 · Why

传统相关鬼成像（GI）在极低采样率下容易产生背景噪点；TV 正则化可以改善重建，但需要多次迭代。大参数量的深度学习网络又带来较高的训练和推理开销。

本项目测试一条更轻量的技术路线：在可解释的测量模型中嵌入可学习卷积先验，使网络在每次迭代中同时利用测量一致性与图像结构信息。

### 02 · Pipeline

```mermaid
flowchart LR
    A["ShapeNet 3D mesh"] --> B["Multi-view rasterization"]
    B --> C["Depth-bin slices"]
    C --> D["Gaussian sensing: b = Ax + noise"]
    D --> E["GI / TV / LiteUnfold / TransUNet"]
    E --> F["Occupancy masks"]
    F --> G["Back-projection + voxel fusion"]
    G --> H["3D point cloud"]
    H --> I["F-score"]
    F --> J["Slice IoU"]
```

- **物理仿真**：通过正交相机栅格化网格，构造已知深度分箱的占据切片；高斯散斑矩阵 (A) 与切片 (x) 生成桶测量 (b)。
- **LiteUnfold V3**：3 次展开迭代，测量残差反投影结合共享膨胀卷积先验；通过 sigmoid、前景加权 BCE 和 Dice 损失改善稀疏前景恢复。
- **TransUNet64**：5 级卷积编码、6 层 16 头注意力及 U-Net 跳连解码，适配 64×64 输入并修正 attention 的 batch 维度。
- **三维恢复**：使用已知的相机姿态及深度箱中心，反投影预测掩膜并进行体素去重，输出 PLY 点云。

<a id="results"></a>

## Results · 实验结果

**实验日期：2026-12-24 · Tesla T4 · 独立测试集 8 辆车**

| 实验设置 | 参数 |
| --- | --- |
| 训练 / 验证 / 测试 | 32 / 8 / 8，按对象划分 |
| 视角与深度 | 每辆 8 视角 × 28 个已知深度分箱 |
| 分辨率 | 64 × 64 |
| 非空切片 | 4,845 |
| 测量次数 | 41 / 82 / 205（约 1% / 2% / 5%） |
| 测量噪声 | 2% 相对 RMS 高斯噪声 |
| 训练 | 12 epochs；最佳验证集 checkpoint |
| 评价 | 同一测试矩阵与噪声；仅在验证集选阈值 |

<p align="center">
  <img src="results/benchmark.svg" alt="Comparison of GI, TV, LiteUnfold V3 and TransUNet64 on held-out cars at 1%, 2% and 5% sampling rates" width="900">
</p>

### 2D Slice IoU ↑

| Sampling | GI | TV | TransUNet64 | **LiteUnfold V3** |
| --- | ---: | ---: | ---: | ---: |
| 1% | 0.111 | 0.080 | 0.417 | **0.463** |
| 2% | 0.208 | 0.372 | 0.632 | **0.741** |
| 5% | 0.391 | 0.773 | 0.808 | **0.957** |

### 3D Point-cloud F-score ↑

距离容差为归一化车身长度的 0.035。

| Sampling | GI | TV | TransUNet64 | LiteUnfold V3 |
| --- | ---: | ---: | ---: | ---: |
| 1% | 0.244 | 0.536 | **0.911** | 0.807 |
| 2% | 0.298 | 0.717 | **0.959** | 0.934 |
| 5% | 0.614 | 0.915 | 0.984 | **0.988** |

### Model Efficiency

| Model | Parameters | FP32 inference / slice |
| --- | ---: | ---: |
| LiteUnfold V3 | **11,449** | **≈ 0.23 ms** |
| TransUNet64 | 101,365,569 | ≈ 2.04 ms |

**结论：** LiteUnfold V3 在三档采样率的二维切片 IoU 均领先，而且更轻量；TransUNet64 在 1% 和 2% 采样率的三维点云 F-score 则更高。二维切片精度与整车几何完整性是两个不同的评价维度。

**实验迭代。** TransUNet 初版 AMP 训练从第 2 轮出现 NaN。改用 FP32、AdamW 学习率 0.0003 和有限梯度检查后，完成全部 12 轮训练，最佳验证 checkpoint 为第 11 轮。LiteUnfold V3 采用学习率 0.001，第 10 轮验证表现最佳。

[完整对照 CSV](results/benchmark.csv) · [LiteUnfold 训练记录](results/liteunfold_training.csv) · [TransUNet 训练记录](results/transunet_training.csv)

<a id="quick-start"></a>

## Quick Start · 复现实验

**环境：** Python、CUDA 兼容的 PyTorch 环境（完整训练在 T4 上完成），以及已获批的 [ShapeNetCore](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) 访问权限。请通过环境变量或 Colab Secrets 设置自己的 `HF_TOKEN`，不要将令牌写入源码。

```bash
git clone https://github.com/meowmeow-lab/Ghost-Imaging-3D.git
cd Ghost-Imaging-3D
pip install -r requirements.txt

# 1. Build a disjoint train/validation/test dataset
python -m src.dataset

# 2. Train both networks
python -m src.experiment train --model liteunfold
python -m src.experiment train --model transunet

# 3. Evaluate all four methods and export results
python -m src.experiment evaluate
```

预期输出：`DATASET_READY`、各网络的训练记录，以及 `runs/comparison/` 下的点云、对照图、`test_metrics.csv` 和 `test_summary.json`。数据与实验输出目录可通过 `GHOST_DATA_ROOT` 和 `GHOST_RUN_ROOT` 自定义。

> 原始 Colab 实验已完成 GPU 验证；本仓库为模块化整理版，已进行 Python 语法检查，尚未在全新环境端到端重跑。ShapeNet 下载仅获取授权的 OBJ 区间；服务器若不支持 Range，程序会停止而非下载整包。

## Project Structure

```text
Ghost-Imaging-3D/
├── src/
│   ├── dataset.py         # 数据集、正交栅格化、深度分箱
│   ├── models.py          # GI、TV、LiteUnfold、TransUNet
│   └── experiment.py      # 训练、阈值选择、独立评估、点云导出
├── results/
│   ├── paired_cars.png    # GI / TV / LiteUnfold 实际点云对照
│   ├── transunet_paired_cars.png # TransUNet 实际点云对照
│   ├── benchmark.svg      # 四种方法的对照曲线
│   ├── benchmark.csv      # 真实测试指标
│   ├── liteunfold_training.csv
│   └── transunet_training.csv
└── requirements.txt
```

## Scope & Attribution

- 本项目是已知相机姿态与深度分箱下的物理仿真，不是从无深度信息的桶测量直接推断绝对深度，也未验证真实光学硬件。
- 数据仅覆盖 48 辆汽车；单训练种子、单独立测试矩阵、固定 TV 迭代预算（100 步，λ=0.005）。结论不外推至所有物体类别或真实传感器。
- 原始项目：[Carjz/Ghost_Image](https://github.com/Carjz/Ghost_Image)。TransUNet64 是独立实现的低分辨率结构适配，并非上游 512×512 权重或结果的复现。
- ShapeNet 数据遵循其访问和使用许可，不在仓库分发原始数据、派生 PLY 或访问令牌。LiteUnfold 私有实验 ZIP 中有权重；TransUNet 权重未持久归档。本仓库尚未单独声明开源许可证。

---

**Research & engineering by [MeowMeow Lab](https://github.com/meowmeow-lab).**
