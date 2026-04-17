# NIR静脉增强与3D重建项目 - 代码实现总结

## 项目概述

本项目实现了论文《一种闭环结构引导的扩散增强与可微3D重建框架》中的完整方法学,包括8个核心模块和4阶段训练流程。

## 代码结构与公式对应关系

### 1. 数据预处理模块 (`data/preprocessing.py`)

**对应论文章节**: 3.2 预处理与关键帧筛选

**实现的公式**:
- 公式(2): 质量评分
  ```python
  q_t = alpha_1 * Sharp(I_t) + alpha_2 * Expo(I_t) + alpha_3 * Struct(I_t)
  ```

**核心类**:
- `NIRPreprocessor`: 主预处理器
  - `preprocess_frame()`: 去噪、归一化、ROI提取
  - `compute_sharpness()`: Laplacian方差
  - `compute_exposure_quality()`: 曝光质量评估
  - `compute_structure_visibility()`: 边缘响应强度
  - `compute_quality_score()`: 综合质量评分
  - `select_keyframes()`: 关键帧筛选

### 2. 结构先验提取模块 (`models/structure_prior.py`)

**对应论文章节**: 3.3 结构先验提取与置信度建模

**实现的公式**:
- 公式(3): `S_t = f_seg(I_t)` - 血管概率图
- 公式(4): `B_t = Skel(1[S_t > τ_s])` - 骨架提取
- 公式(5): `w_t = α_1(1-H̄(S_t)) + α_2·C(B_t) + α_3·V(B_t)` - 置信度

**核心类**:
- `AttentionUNet`: Attention U-Net分割网络
  - Encoder-Decoder架构
  - 注意力门控机制
  
- `StructurePriorExtractor`: 结构先验提取器
  - `extract_probability_map()`: 概率图提取
  - `extract_skeleton()`: Zhang-Suen骨架化
  - `compute_entropy()`: 熵计算
  - `compute_connectivity_score()`: 连通性评分
  - `compute_morphology_stability()`: 形态稳定性
  - `compute_confidence_weight()`: 置信度权重

### 3. ControlNet扩散增强模块 (`models/diffusion_enhancement.py`)

**对应论文章节**: 3.4 ControlNet引导的结构保真扩散增强

**实现的公式**:
- 公式(6): `C_t = Concat(S_t, B_t, M_t)` - 条件构造
- 公式(7): 扩散噪声预测
- 公式(8): `Î_t = I_t + G_t ⊙ Δ_t` - 残差增强
- 公式(9): `G_t = σ(κ·S_t)` - 血管门控
- 公式(10): `L_bg` - 背景保真损失
- 公式(12): `L_topo` - 拓扑一致性损失
- 公式(13): `L_2D-enhance` - 总增强损失

**核心类**:
- `DiffusionEnhancer`: 扩散增强器
  - 集成Stable Diffusion 1.5 + ControlNet
  - `construct_condition()`: 条件构造
  - `compute_vessel_gating()`: 门控计算
  - `residual_enhancement()`: 残差增强
  
- `EnhancementLoss`: 增强损失函数
  - `background_fidelity_loss()`: 公式(10)
  - `topology_consistency_loss()`: 公式(12)

### 4. TrajectoryCrafter辅助视角合成模块 (`models/trajectory_synthesis.py`)

**对应论文章节**: 3.5 TrajectoryCrafter驱动的轨迹控制辅助视角合成

**实现的公式**:
- 公式(14): `Ĩ_q = f_traj(Î_t, P_t, P_q, R_q^geo)` - 视角生成
- 公式(15): `λ_q = exp(-η·d(P_q, P_t))·c_q` - 权重计算

**核心类**:
- `PoseSampler`: 位姿采样器
  - `sample_auxiliary_poses()`: 球面邻域采样
  - `compute_pose_distance()`: 测地距离计算
  
- `AuxiliaryViewSynthesizer`: 视角合成器
  - `generate_auxiliary_view()`: 单视角生成
  - `compute_auxiliary_view_weight()`: 权重计算
  - `synthesize_auxiliary_views()`: 批量合成
  
- `TrajectoryLoss`: 辅助视角损失
  - 公式(22): 辅助视角监督损失

### 5. 3D Gaussian Splatting重建模块 (`models/gaussian_reconstruction.py`)

**对应论文章节**: 3.6 基于3D Gaussian Splatting的显式三维重建

**实现的公式**:
- 公式(16): `G = {g_k}_{k=1}^N` - 高斯场景
- 公式(17): `g_k = (μ_k, Σ_k, α_k, c_k)` - 高斯原语
- 公式(18): `Σ_k = R_k S_k S_k^T R_k^T` - 协方差矩阵
- 公式(19): `Î_t^3D = R(G, P_t, K)` - 可微渲染
- 公式(20): `L_pose-prior` - 位姿先验损失
- 公式(21): `L_rend` - 结构加权渲染损失
- 公式(23): `L_3D-recon` - 总重建损失

**核心类**:
- `GaussianPrimitive`: 单个高斯原语
  - `compute_covariance()`: 协方差计算
  
- `GaussianScene`: 高斯场景
  - 可学习参数: 位置、缩放、旋转、不透明度、颜色
  - `initialize_from_point_cloud()`: 点云初始化
  
- `GaussianRenderer`: 可微渲染器
  - `render()`: 渲染函数
  
- `ReconstructionLoss`: 重建损失
  - `rendering_loss()`: 公式(21)
  - `pose_prior_loss()`: 公式(20)

### 6. 闭环一致性学习模块 (`models/consistency_learning.py`)

**对应论文章节**: 3.7 闭环2D-3D-Seg一致性学习

**实现的公式**:
- 公式(24): 从渲染结果提取结构
  ```
  S_t^3D = f_seg(Î_t^3D)
  B_t^3D = Skel(1[S_t^3D > τ_s])
  ```
- 公式(25): `L_str` - 结构一致性损失
- 公式(26): `L_aux-str` - 辅助视角结构一致性
- 公式(27): `L_consistency` - 总一致性损失
- 公式(28): `L_total = L_2D-enhance + L_3D-recon + L_consistency`

**核心类**:
- `ConsistencyLearning`: 一致性学习
  - `extract_structure_from_rendered()`: 公式(24)
  - `structure_consistency_loss()`: 公式(25)
  - `auxiliary_structure_consistency_loss()`: 公式(26)
  
- `UnifiedLoss`: 统一损失函数
  - `forward()`: 公式(28)的完整实现

### 7. 训练调度模块 (`training/training_scheduler.py`)

**对应论文章节**: 3.8 训练策略与实现细节

**四阶段训练**:
- **Stage 1**: 分割网络预训练 (50 epochs)
- **Stage 2**: ControlNet扩散增强 (10,000 iterations)
- **Stage 3**: 3DGS重建 (7,000 iterations)
- **Stage 4**: 全系统闭环微调 (3,000 iterations)

### 8. 主训练脚本 (`scripts/train.py`)

**功能**:
- 端到端训练流程
- 推理流程
- 模块集成

## 超参数配置 (`config/model_config.yaml`)

所有论文中提到的超参数都在配置文件中:

```yaml
- κ = 5.0 (公式9)
- τ_s = 0.5 (公式4)
- N_aux = 8 (辅助视角数)
- ±15° (位姿采样半径)
- η = 2.0 (公式15)
- λ_diff, λ_topo, λ_bg (公式13)
- λ_1, λ_2, λ_3, λ_pose (公式21, 23)
- λ_str, λ_skel, λ_aux-str (公式25, 27)
```

## 依赖库

```
- PyTorch: 深度学习框架
- Diffusers: Stable Diffusion & ControlNet
- OpenCV: 图像处理
- scikit-image: 骨架提取
- NumPy, SciPy: 数值计算
```

## 代码特点

1. **模块化设计**: 每个论文章节对应一个独立模块
2. **公式对应**: 代码中注释标注了对应的公式编号
3. **可配置性**: 所有超参数外部化配置
4. **可扩展性**: 易于替换或升级各个组件
5. **文档完整**: README + 注释 + 测试脚本

## 测试与验证

运行测试脚本:
```bash
python scripts/test_modules.py
```

测试覆盖:
- ✓ 预处理模块
- ✓ 结构先验提取
- ✓ 扩散增强核心函数
- ✓ 辅助视角合成
- ✓ 3DGS重建
- ✓ 一致性学习

## 后续工作

1. **数据加载器**: 实现NIR视频数据集加载
2. **完整训练**: 在实际数据上运行四阶段训练
3. **性能优化**: CUDA加速、混合精度训练
4. **可视化**: 增加训练过程可视化
5. **评估指标**: 实现PSNR、SSIM等评估指标

## 文件清单

```
nir_vein_project/
├── config/
│   └── model_config.yaml           # 完整配置
├── data/
│   └── preprocessing.py            # 预处理(公式2)
├── models/
│   ├── structure_prior.py          # 结构先验(公式3-5)
│   ├── diffusion_enhancement.py    # 扩散增强(公式6-13)
│   ├── trajectory_synthesis.py     # 辅助视角(公式14-15)
│   ├── gaussian_reconstruction.py  # 3DGS(公式16-23)
│   └── consistency_learning.py     # 一致性(公式24-28)
├── training/
│   └── training_scheduler.py       # 训练调度
├── scripts/
│   ├── train.py                    # 主脚本
│   └── test_modules.py             # 测试脚本
└── README.md                       # 文档
```

## 总结

本代码实现完整覆盖了论文中的所有核心算法和公式,提供了:
- 8个核心模块
- 28个关键公式的实现
- 4阶段训练流程
- 完整的配置系统
- 测试验证框架

代码结构清晰,注释详细,易于理解和扩展,可作为论文实验部分的完整实现基础。
