# NIR静脉成像原理与数据处理说明

## 📸 近红外（NIR）静脉成像原理

### 物理原理

**1. 光的吸收与散射**
- **近红外光** (700-1000nm，常用850nm)
  - 可穿透皮肤表层（1-3mm）
  - 在组织中散射和吸收

**2. 血红蛋白的光学特性**
- **还原血红蛋白**（静脉血中，Hb）
  - 在850nm波段**强烈吸收**NIR光
  - 吸光度高 → 反射光少 → 图像中呈现**暗色/黑色**

- **氧合血红蛋白**（动脉血中，HbO₂）
  - 在850nm波段吸收较弱
  - 不明显显示

**3. 组织的反射**
- 皮肤、肌肉、骨骼**反射**NIR光
- 反射光多 → 图像中呈现**亮色/白色**

### 成像结果

```
NIR相机采集到的图像:
┌─────────────────────────────┐
│  ░░░░░░░░░░░░░░░░░░░░░░░   │  白色/亮色
│  ░░░░░██████░░░░░░░░░░░░   │  ↑ 皮肤（反射光）
│  ░░░██░░░░░░██░░░░░░░░░░   │
│  ░██░░░░░░░░░░██░░░░░░░░   │
│  ░█░░░░░░░░░░░░█░░░░░░░░   │  黑色/暗色
│  ░░██░░░░░░░░██░░░░░░░░░   │  ↓ 血管（吸收光）
│  ░░░░██████████░░░░░░░░░   │
│  ░░░░░░░░░░░░░░░░░░░░░░░   │
└─────────────────────────────┘
```

## 🎯 数据处理流程

### 步骤1: 原始图像特征
- **输入**: NIR相机拍摄的灰度图
- **血管**: 像素值低（0-100，黑色）
- **背景**: 像素值高（150-255，白色）

### 步骤2: 图像预处理
```python
# 1. 读取灰度图
image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

# 2. 归一化到[0, 1]
image = image / 255.0

# 此时:
# - 血管: 值接近0 (暗/黑)
# - 背景: 值接近1 (亮/白)
```

### 步骤3: 生成分割Mask

**目标**: 提取血管区域，保持与原图相同的颜色
- Mask中血管=**黑色(0)** ← 与原图一致
- Mask中背景=**白色(1)** ← 与原图一致

**方法**:
```python
# 原图: 血管是暗色（像素值低）
image_uint8 = (image * 255).astype(np.uint8)

# 自适应阈值分割
# THRESH_BINARY: 高于阈值->255(白), 低于阈值->0(黑)
mask = cv2.adaptiveThreshold(
    image_uint8,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    blockSize=15,
    C=-5
)

# 形态学操作
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # 填充
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # 去噪

# 最终mask:
# - 血管区域: 0 (黑色) - 与原图一致
# - 背景区域: 1 (白色) - 与原图一致
```

## 🔍 关键概念对比

| 概念 | 原始图像 | 分割Mask | 说明 |
|------|----------|----------|------|
| **血管** | 黑色(0) | 黑色(0) | 保持一致 |
| **背景** | 白色(1) | 白色(1) | 保持一致 |
| **优点** | 物理成像 | 视觉统一 | 更直观 |

## 📊 可视化示例

```
原始NIR图像              分割Mask               叠加显示
(血管暗/黑)              (血管也是黑)            (血管红色高亮)

░░░░░░░░░              ░░░░░░░░░              ░░░░░░░░░
░░███░░░░              ░░███░░░░              ░░🔴🔴🔴░░░░
░██░██░░░              ░██░██░░░              ░🔴🔴░🔴🔴░░░
░█░░░█░░░     →        ░█░░░█░░░      →       ░🔴░░░🔴░░░
░░██░█░░░              ░░██░█░░░              ░░🔴🔴░🔴░░░
░░░███░░░              ░░░███░░░              ░░░🔴🔴🔴░░░
░░░░░░░░░              ░░░░░░░░░              ░░░░░░░░░

物理成像结果            颜色一致               血管标注
```

## 💻 代码中的实现

### 1. 数据加载
```python
# nir_dataset.py
def _generate_pseudo_mask(self, image):
    """
    生成伪标签mask
    
    输入: image (归一化，血管暗)
    输出: mask (血管=0, 背景=1)
    """
    # 直接对原图进行阈值分割
    image_uint8 = (image * 255).astype(np.uint8)
    
    # 自适应阈值
    # THRESH_BINARY: 暗的->0(黑), 亮的->255(白)
    mask = cv2.adaptiveThreshold(
        image_uint8,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=-5
    )
    
    return mask / 255.0  # 血管=0, 背景=1
```

### 2. 分割网络
```python
# structure_prior.py
def extract_probability_map(self, image):
    """
    输入: NIR图像 (血管暗)
    输出: 概率图 (血管区域=低概率值)
    """
    prob_map = self.seg_net(image)
    
    # prob_map[i,j] = 该像素是背景的概率
    # 低概率区域 → 血管 (黑色)
    # 高概率区域 → 背景 (白色)
    
    return prob_map
```

### 3. 可视化
```python
# 原图: 血管黑
plt.imshow(image, cmap='gray')

# Mask: 血管也是黑
plt.imshow(mask, cmap='gray')

# 叠加: 血管用红色标记
overlay = np.stack([image, image, image], axis=2)
vessel_mask = mask < 0.5  # 找到血管区域（值接近0）
overlay[vessel_mask] = [1.0, 0.0, 0.0]  # 红色
plt.imshow(overlay)
```

## ⚙️ 数据集配置

### 目录结构
```
D:\Vein_database\Database\NiR\
├── 001/
│   ├── image_001.png  ← 黑色血管
│   ├── image_002.png
│   └── ... (共12张)
├── 002/
│   └── ... (共12张)
└── ... (共500个文件夹)
```

### 加载配置
```yaml
# config/model_config.yaml
dataset:
  root_dir: "D:\\Vein_database\\Database\\NiR"
  num_folders: 500
  images_per_folder: 12
  train_ratio: 0.8
```

## 🎓 总结

**核心理解**:
1. **物理层面**: 血红蛋白吸光 → NIR图像中血管呈现**黑色**
2. **数据处理**: 为保持视觉一致 → Mask中血管也标记为**黑色(0)**
3. **优点**: 原图和mask颜色统一，更加直观

**记忆口诀**:
```
原图血管黑，因为吸收光
Mask血管黑，保持颜色同
视觉更统一，理解更轻松
```

**重要说明**:
- 传统语义分割中，目标通常标记为1（白色）
- 但在本项目中，为了视觉统一，血管标记为0（黑色）
- 训练时需要注意损失函数的定义

## 📚 参考文献

1. Lin, C. L., & Fan, K. C. (2004). Biometric verification using thermal images of palm-dorsa vein patterns. IEEE Transactions on Circuits and Systems for Video Technology.

2. Kumar, A., & Prathyusha, K. V. (2009). Personal authentication using hand vein triangulation and knuckle shape. IEEE Transactions on Image Processing.

3. 近红外成像技术在静脉识别中的应用研究
