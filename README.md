# Ghost Imaging 3D | 三维鬼成像重建

**Physics-guided low-sampling reconstruction · PyTorch · ShapeNetCore · Google Colab**

在低采样率下，从模拟的单像素桶探测信号恢复二维深度切片，再将多视角切片反投影为三维点云。项目从传统相关成像和 TV 正则化开始，独立实现轻量物理引导展开网络 LiteUnfold V3，并适配原始项目的 TransUNet 网络结构进行对照。原始项目：[Carjz/Ghost_Image](https://github.com/Carjz/Ghost_Image)。本项目的实验采用已知深度分箱，不声称能从无深度信息的测量恢复绝对深度。

## Results · 2026-12-24

同一 ShapeNetCore 汽车类别的 48 辆车（训练 32、验证 8、独立测试 8），每辆 8 个视角、28 个深度分箱、64×64 切片，合计 384 个视角和 4,845 个非空切片。三个采样率共享嵌套散斑矩阵，并加入 2% 相对 RMS 高斯测量噪声。各方法使用相同测试信号；阈值仅在验证集选择。

![Four-method benchmark chart](results/benchmark.svg)

### 2D slice IoU ↑

| Sampling | GI | TV | TransUNet64 | LiteUnfold V3 |
| --- | ---: | ---: | ---: | ---: |
| 1% (41) | 0.111 | 0.080 | 0.417 | **0.463** |
| 2% (82) | 0.208 | 0.372 | 0.632 | **0.741** |
| 5% (205) | 0.391 | 0.773 | 0.808 | **0.957** |

### 3D point-cloud F-score ↑ (tolerance = 0.035 normalized vehicle lengths)

| Sampling | GI | TV | TransUNet64 | LiteUnfold V3 |
| --- | ---: | ---: | ---: | ---: |
| 1% | 0.244 | 0.536 | **0.911** | 0.807 |
| 2% | 0.298 | 0.717 | **0.959** | 0.934 |
| 5% | 0.614 | 0.915 | 0.984 | **0.988** |

### Efficiency

| Network | Trainable parameters | FP32 T4 per slice |
| --- | ---: | ---: |
| LiteUnfold V3 | 11,449 | ~0.23 ms |
| TransUNet64 | 101,365,569 | ~2.04 ms |

LiteUnfold V3 在切片 IoU 和计算效率上领先，推理约快 8.9 倍；但在 1%、2% 极低采样率下，TransUNet64 的三维 F-score 更高。二者说明局部切片精度和整车几何完整性并非同一个评价维度。

### Reconstruction preview and raw records

- [Colab: GI / TV / LiteUnfold V3 点云对照图](https://colab.research.google.com/drive/1N94iLv1I58M_uUeLnal5s7oIv5yhiu_9#scrollTo=1dyI27yjHOBC)
- [Colab: TransUNet64 点云对照与完整训练日志](https://colab.research.google.com/drive/1N94iLv1I58M_uUeLnal5s7oIv5yhiu_9#scrollTo=YOwZT__KPAKx)
- [四组算法结果 CSV](results/benchmark.csv) · [LiteUnfold 训练日志](results/liteunfold_training.csv) · [TransUNet 训练日志](results/transunet_training.csv)

点云图来自真实模拟测量后的预测掩膜，不使用真实逐像素深度回填。Colab 私有笔记本中有可下载的结果 ZIP，包含实际三维 PLY、指标及对照图；仓库不重新分发受限 ShapeNet 派生数据。TransUNet 406 MB 权重曾生成，但未持久归档。LiteUnfold 的私有实验 ZIP 包含权重。上表数值来自已完成的 Colab GPU 实验；GI/TV/V3 为日志保留的小数位，0.00 ms 是其显示精度而非零耗时。

## Architecture

```text
ShapeNet car mesh → multi-view orthographic rasterization → known-depth occupancy slices
                 → Gaussian sensing matrix A → bucket signal b = Ax + noise
                 → GI / TV / LiteUnfold V3 / TransUNet64
                 → binary mask (validation-selected threshold)
                 → back-project & voxel deduplicate → point cloud → IoU / F-score
```

- **GI:** centered second-order correlation; vectorized matrix multiplication.
- **TV:** 100 primal-dual steps, λ = 0.005, fixed pilot budget, not convergence-tuned.
- **LiteUnfold V3:** three unfolded iterations, measurement residual backprojection and a shared dilated convolutional prior; smooth logits/sigmoid, foreground-weighted BCE + Dice.
- **TransUNet64:** five convolutional stages (64/128/256/512/1024), six 16-head attention blocks, U-Net skip connections with stride-2 upsampling; corrected batch-first axis. First mixed-precision experiment became nonfinite after epoch 1; FP32 rerun with AdamW LR 0.0003 and finite gradient checks trained all 12 epochs. V3 used LR 0.001.

Both learned networks ran 12 epochs, each selecting its best validation checkpoint (V3 epoch 10, TransUNet64 epoch 11). This is a **64×64 adaptation**, not a reproduction of the upstream 512×512 model, weights, or published performance; upstream does not provide a directly comparable benchmark.

## Reproduce

The source is a modular refactoring of the executed Colab code. For the exact executed notebook and its logged outputs, use the links above. The modular CLI has been syntax-checked; a separate end-to-end rerun of this repository has not been performed. CUDA/PyTorch is required for the full experiment.

```bash
pip install -r requirements.txt
# Obtain official ShapeNetCore approval at https://huggingface.co/datasets/ShapeNet/ShapeNetCore
# Set HF_TOKEN securely in your environment (or in Colab Secrets).
python -m src.dataset
python -m src.experiment train --model liteunfold
python -m src.experiment train --model transunet
python -m src.experiment evaluate
```

生成的 masked-slice cache、训练权重、PLY、实验日志写入 `data/` 与 `runs/`，默认不进入 Git。下载仅通过 HTTP Range 获取指定汽车 OBJ；若上游 ZIP 不支持 Range，程序失败退出，不会回退到整包下载。ShapeNetCore 访问、使用与再分发须遵从数据集许可。

## Repository

- `src/dataset.py`: object-disjoint dataset generation, camera calibration geometry, range download.
- `src/models.py`: four reconstruction methods.
- `src/experiment.py`: training, validation-only threshold selection, paired evaluation and point-cloud export.
- `results/`: aggregate benchmark, training curves and experiment records.

## Limitations

Small car-only simulation, known camera poses and depth-bin boundaries, one held-out sensing matrix, fixed TV iteration budget, single training seed; no experimental optical hardware validation or broad cross-category generalization. The result demonstrates engineering feasibility under this specific protocol, not unknown-depth recovery or real-world optical performance.
