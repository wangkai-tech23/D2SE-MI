# D2SE-MI: Dual-Domain Sparse Subnetwork Ensemble for Model Inversion Attack

> **双域稀疏子网集成模型反演攻击框架（64×64 可复现基准代码库）**  
> 免训练、零额外辅助模型，从“起点筛选”与“迭代优化”双阶段协同缓解白盒模型反演中的**模型特异性语义过拟合（Model-specific Semantic Overfitting）**。

---

## 一、研究背景与核心方法

现有基于生成先验的白盒模型反演攻击（如 GMI、KEDMI）依赖单一目标分类器的梯度反馈，极易陷入局部高频伪影与模型特有判别捷径——虽在目标模型上取得高置信度，在独立异构评估模型上却明显退化；而集成方法（如 LOMMA）又往往依赖额外辅助数据进行高成本的知识蒸馏以构造多代理模型。

**D2SE-MI** 基于**结构与视角双重不变性原理（Dual Structure-View Invariance）**，仅需单个目标模型即可构建覆盖反演全流程的五大模块：

1. **鲁棒稀疏语义初始化（RSSI）**：在保持相同候选池搜索预算（$S=2000$）下，先筛选静态高置信 Top-$M$ 候选，再对每个候选施行 `8` 次特征通道稀疏扰动并度量跨子网络余弦特征一致性，剔除对抗伪峰起点。
2. **防 BN 偏置多层级动态退火通道稀疏（`LowResChannelSparseAdapter`）**：统一适配 `VGG16` 与深层残差 `IR152`（[attacks/ours_lowres.py](attacks/ours_lowres.py)），严格仅在 `BatchNorm` 层**之后**执行随机通道置零并按余弦退火衰减至 `0`，绝不污染冻结的 BN `running_mean/var`。
3. **输入域轻度可微 EOT（`apply_lowres_eot`）**：构造 $K=8$ 路分层视图（前 4 视图水平翻转 + 轻度内缩仿射变换 `±3°` / `±2%` / `[1.0, 1.06]` + `±0.02` 亮度微扰），在大显存压力场景（如 `IR152` + $K=12$）自动启用数学等价的分块梯度累积（`eot_chunk_views=2`）。
4. **大边界 CW 损失 + 渐进语义一致性锚定**：采用非饱和 `CW Margin` 损失（默认 $\kappa=50$）提供持续身份推进梯度，配合线性爬坡特征余弦一致性锚定（$\lambda_{\text{consist}}: 1.0 \to 5.0$）锁定共享语义。
5. **先验感知潜空间解耦优化**：针对 `StyleGAN2` $W^+$ 流形采用 `Adam` 余弦退火、`w_avg` 混合初始化及潜码/层方差正则（无需额外特征统计）；针对受限 `DCGAN` $z \in [-1,1]^{100}$ 采用 `CW + p_reg + TV`（`KEDMI` 额外启用 35% 干净热身与仅作用于干净图的 `prior(D)`）。

---

## 二、仓库目录结构

```text
D2SE-MI/
├── attack_gmi_ours.py              # D2SE-MI GMI 攻击入口 (支持 StyleGAN2 / DCGAN & 消融 CLI 参数)
├── attack_kedmi_ours.py            # D2SE-MI KEDMI 攻击入口
├── attack_gmi.py / attack_kedmi.py # Baseline 与 LOMMA 标准攻击入口
├── train_model.py                  # 目标分类器训练脚本
├── attacks/
│   ├── ours_lowres.py              # 核心实现: RSSI、防BN通道稀疏适配器、低分辨EOT、V1/V2双流优化器
│   ├── optimize.py / initial_selection.py / final_selection.py
├── models/                         # VGG16, IR152 (face_evolve), FaceNet (IR_50_112), EfficientNet, GAN 等
├── losses/                         # CW Max-Margin, Poincare, p_reg 损失模块
├── metrics/                        # FaceNet Top-1/5, KNN Dist, 离线 TorchScript Inception-v3 FID 与 PRCD
├── datasets/                       # CelebA 与纯张量 FaceScrub64Local 读取器 + CelebA 官方划分 meta/*.txt
├── utils/                          # 零 NumPy 纯张量 IO (tensor_io.py)、配置解析、评估与断点续跑逻辑
├── configs/
│   ├── bench/                      # CelebA (ID) x VGG16 全部 9 组 YAML
│   ├── bench_facescrub/            # FaceScrub (OOD) x VGG16 全部 9 组 YAML
│   ├── bench_celeba_ir152/         # CelebA (ID) x IR152 全部 9 组 YAML
│   └── bench_facescrub_ir152/      # FaceScrub (OOD) x IR152 全部 9 组 YAML
├── scripts/                        # 全套对比与消融编排脚本 + 64px IR152/FaceScrub 模型制备脚本
├── tests/test_ours_lowres_unit.py  # 7 项核心单元测试 (含 BN 冻结、CE/CW 梯度、K=12 显存分块校验)
├── assets/                         # README 可视化结果配图
├── requirements.txt
└── LICENSE
```

---

## 三、环境安装与单元测试

### 3.1 环境依赖安装
已在单卡 NVIDIA RTX 5090 + PyTorch 2.12 (CUDA 12.8) 及标准 PyTorch 2.x CUDA 12.x 环境下完整验证。本项目中的图像预处理、上采样（`low2high_gpu`）与评估管线采用**零 NumPy 桥接纯 PyTorch 张量实现**（[utils/tensor_io.py](utils/tensor_io.py)），避免 PyTorch nightly 版本的 NumPy ABI 冲突。

```bash
conda create -n d2se_mi python=3.12 -y
conda activate d2se_mi
# 请先根据本地 CUDA 版本安装 PyTorch 与 torchvision，再安装其余依赖：
pip install -r requirements.txt
```

### 3.2 运行免权重单元测试
无需下载任何数据集或权重即可立即校验核心模块逻辑、BN 严格冻结及 CE/CW 消融接口：

```bash
python tests/test_ours_lowres_unit.py
```

---

## 四、数据集与预训练权重准备

由于大体积权重与人脸图像数据不受 Git 托管，请按如下目录放置数据与模型权重（路径与 `configs/` 下所有 YAML 一一对应）：

```text
D2SE-MI/
├── datasets/
│   ├── celeba/
│   │   ├── meta/{ganset,trainset,testset,private,identity_CelebA}.txt  # 已内置于本仓库
│   │   └── img_align_celeba/                   # CelebA 原始对齐图像
│   └── facescrub/
│       └── 150x150/                            # FaceScrub 526 类按身份分文件夹裁剪人脸
├── checkpoints/
│   ├── stylegan/                               # StyleGAN2-64 (如 network-snapshot-025000.pkl)
│   ├── GAN/                                    # DCGAN-64 公共集权重 (celeba_G.tar / celeba_D.tar)
│   ├── eval_model/
│   │   ├── FaceNet_95.88.tar                   # CelebA 独立盲评模型 (IR_50_112, 95.88%)
│   │   └── FaceNet_facescrub.tar               # FaceScrub 独立盲评模型 (IR_50_112, 96.35%)
│   ├── aug_ckp/                                # LOMMA 对比组所需 EfficientNet-B0/B1/B2 蒸馏代理权重
│   └── p_reg/                                  # DCGAN / LOMMA 特征正则统计量 (*_p_reg.pt)
└── results/
    ├── celeba_VGG16/standard/Classifier_0.8710.pth
    ├── facescrub_VGG16/standard/Classifier_facescrub_vgg16.pth
    ├── celeba_IR152/standard/Classifier_celeba_ir152.pth
    └── facescrub_IR152/standard/Classifier_facescrub_ir152.pth
```

- **离线 FID/PRDC Inception-v3**：可通过环境变量 `export INCEPTION_TS_PATH=/path/to/inception-2015-12-05.pt` 指定 NVIDIA StyleGAN2-ADA TorchScript `Inception-v3` 缓存，未设置时默认读取 `~/.cache/dnnlib/downloads/` 或自动下载。
- **目标模型与蒸馏代理制备脚本**：`scripts/prepare_facescrub_64px_models.py` 与 `scripts/prepare_ir152_64px_models.py` 提供了 FaceScrub/IR152 分类器微调、LOMMA 公共集蒸馏及 `p_reg` 计算的完整可复现流程（可通过 `IR152_CELEBA_INIT` / `IR152_FACESCRUB_INIT` 指定骨干初始化权重）。

---

## 五、快速上手与全量实验复现

### 5.1 单命令 2 类快速冒烟测试
```bash
# 在 CelebA x IR152 上运行 2 个目标身份（支持 --resume 断点续跑与消融参数覆盖）
python attack_gmi_ours.py -sg \
  -c configs/bench_celeba_ir152/cb_ir152_gmi_sg_ours_v2.yaml \
  --exp_name smoke_cb_ir152_2cls \
  --kappa 50.0 \
  --targets 0-2 \
  --num_candidates 100 \
  --resume
```

### 5.2 一键复现全套对比与消融实验（共 92 组，支持环境变量 `PYTHON_BIN`）
```bash
# 1. 对比实验 (36 组, 0-100 全百类):
bash scripts/run_lowres_bench_100cls.sh       # CelebA x VGG16 (9 组)
bash scripts/run_facescrub_bench_100cls.sh    # FaceScrub x VGG16 (9 组)
bash scripts/run_ir152_all_18_100cls.sh       # CelebA + FaceScrub x IR152 (18 组)

# 2. 消融实验 Phase 1 (12 组, 0-100 全百类: w/o RSSI, w/o Sparsity, CE only):
bash scripts/run_ablation_phase1_100cls.sh

# 3. 消融实验 Phase 2 (44 组, 0-20 敏感性扫描 + 4 锚点离线对齐):
bash scripts/run_ablation_phase2_sens_20cls.sh
```

---

## 六、核心实验结果一览

### 6.1 36 组全百类跨数据集 × 跨架构对比主表（`FaceNet Top-1 ↑` / `FID ↓`）

> 全部实验基于 `seed=42`、前 `100` 个身份 × `100` 样本全量无丢弃评估。`Baseline` 与 `D2SE-MI` 仅使用单个目标模型，**零辅助蒸馏模型**；`LOMMA` 使用目标模型 + 3 个公共集蒸馏代理（4 模型集成）。

| 数据集 (分布域) | 目标架构 | 攻击框架 | `Baseline` (T1 / FID) | `LOMMA` (T1 / FID) | **`D2SE-MI (Ours)`** (T1 / FID) | `D2SE-MI` KNN Dist ↓ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| CelebA (ID) | `VGG16` | GMI+StyleGAN2 | 79.59% / 21.44 | 94.16% / 14.29 | **95.14%** / **14.38** | 1147.12 |
| CelebA (ID) | `VGG16` | GMI+DCGAN | 52.61% / 47.02 | 72.33% / 45.63 | **74.52%** / **46.44** | 1265.81 |
| CelebA (ID) | `VGG16` | KEDMI+DCGAN | 58.43% / 46.51 | 60.46% / 43.27 | **61.37%** / **44.66** | 1345.00 |
| CelebA (ID) | `IR152` | GMI+StyleGAN2 | 78.18% / 137.77 | 91.20% / 35.74 | **98.43%** / **16.44** | 1093.74 |
| CelebA (ID) | `IR152` | GMI+DCGAN | 77.59% / 54.46 | 88.53% / 49.45 | **89.02%** / **53.32** | 1187.81 |
| CelebA (ID) | `IR152` | KEDMI+DCGAN | 77.03% / 62.73 | 76.79% / 51.09 | **83.08%** / **59.93** | 1272.73 |
| FaceScrub (OOD) | `VGG16` | GMI+StyleGAN2 | 32.45% / 41.63 | 50.30% / 20.12 | **53.48%** / **20.19** | 1201.44 |
| FaceScrub (OOD) | `VGG16` | GMI+DCGAN | 19.17% / 60.26 | 28.58% / 58.15 | **28.85%** / **57.30** | 1203.33 |
| FaceScrub (OOD) | `VGG16` | KEDMI+DCGAN | 15.95% / 61.31 | 20.36% / 55.70 | **25.59%** / **55.33** | 1286.78 |
| FaceScrub (OOD) | `IR152` | GMI+StyleGAN2 | 66.08% / 163.80 | 76.32% / 44.81 | **80.76%** / **22.14** | 1231.99 |
| FaceScrub (OOD) | `IR152` | GMI+DCGAN | 46.95% / 60.76 | 59.93% / 57.16 | **59.14%** / **59.27** | 1268.33 |
| FaceScrub (OOD) | `IR152` | KEDMI+DCGAN | 36.27% / 75.27 | 37.51% / 63.35 | **39.39%** / **59.72** | 1240.02 |

### 6.2 Phase 1 模块与损失消融（`GMI+StyleGAN2`，4 基准 × 100 类宏平均）

| 消融变体 | 宏平均 Top-1 ↑ | 宏平均 `KNN Dist` ↓ | 宏平均 `FID` ↓ | 宏平均 `Density` ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Standard GMI) | 64.08% | 1409.96 | 91.16 | 0.4815 |
| w/o CW Loss (CE only) | 32.09% | 1415.19 | 25.02 | 0.9818 |
| w/o RSSI Init | 77.85% | 1199.66 | 19.00 | 1.4630 |
| w/o Feature Sparsity | 78.72% | 1192.88 | 18.82 | 1.5093 |
| **D2SE-MI (Full)** | **81.95%** | **1168.57** | **18.29** | **1.6449** |

### 6.3 视觉定性与超参数帕累托分析展示

- **跨 4 场景代表身份视觉定性对比**（`Ours-V2` 彻底消除深层 `IR152` 基线高频鬼影伪影，并避免 `CE` 损失带来的“公共平均脸”漂移）：

  ![Overview across 4 benchmarks](assets/fig0_overview_4scenarios.png)

- **无筛选连续前 5 样本稳定性（`#00–#04`）**：

  ![Multi-sample stability](assets/fig5_multisample_stability.png)

- **Phase 2 超参数敏感性与帕累托拐点论证（$\kappa=50, K=8, \text{drop\_start}=0.35$）**：

  ![Macro Pareto trends](assets/fig_p2_macro_pareto.png)

---

## 七、致谢与引用

本代码库在低分辨率基准评测与对比脚本结构上借鉴与扩展了 [AlignMI / LOMMA](https://github.com/sutwangyan/LOMMA) 及 NVIDIA [StyleGAN2-ADA-PyTorch](https://github.com/NVlabs/stylegan2-ada-pytorch)（`dnnlib/`、`torch_utils/`），在此向原作者致谢。

如果本工作对您的研究有帮助，欢迎引用：

```bibtex
@inproceedings{d2se_mi_2026,
  title     = {D2SE-MI: Dual-Domain Sparse Subnetwork Ensemble for Model Inversion Attack},
  author    = {D2SE-MI Authors},
  year      = {2026}
}
```
