# Mask定义更新说明

## 变更内容

根据用户要求，将分割mask的定义从"血管=白色"改为"血管=黑色"，与原始NIR图像保持颜色一致。

## 新的Mask定义

```
原始图像:              新Mask定义:
血管 = 黑色(0)    →    血管 = 黑色(0)
背景 = 白色(1)    →    背景 = 白色(1)
```

**优点**: 视觉统一，更加直观

## 代码修改清单

### ✅ 已修改的文件

1. **data/nir_dataset.py**
   - `_generate_pseudo_mask()`: 改为直接阈值分割，不反转
   - `visualize_sample()`: 更新可视化逻辑

2. **scripts/test_dataset.py**
   - 更新验证逻辑
   - 更新说明文字

3. **docs/NIR_IMAGING_PRINCIPLE.md**
   - 更新所有说明和示例

### ⚠️ 需要注意的地方

由于mask定义变更，以下模块在训练时需要特别注意：

#### 1. 损失函数计算

**传统做法** (目标=1):
```python
# BCE Loss
loss = -target * log(pred) - (1-target) * log(1-pred)
# 当target=1(血管)时，希望pred也接近1

# Dice Loss
intersection = pred * target
dice = 2 * intersection / (pred + target)
# 当target=1时，pred也应该大
```

**新做法** (目标=0):
```python
# 需要反转或重新定义
# 方式1: 在计算损失前反转mask
target_inverted = 1 - target  # 血管从0变1
loss = criterion(pred, target_inverted)

# 方式2: 修改损失函数
# 让网络预测"背景概率"而非"血管概率"
```

#### 2. 评估指标

```python
# IoU / Dice计算时需要明确定义
# 选项1: 计算血管区域的IoU (mask==0的部分)
vessel_mask = (mask < 0.5)
vessel_pred = (pred < 0.5)
iou = calculate_iou(vessel_pred, vessel_mask)

# 选项2: 反转后计算
iou = calculate_iou(1-pred, 1-mask)
```

#### 3. 网络输出解释

```python
# 如果网络输出经过sigmoid，值域[0, 1]
output = sigmoid(logits)

# 传统理解: output接近1 → 血管
# 新理解: output接近0 → 血管
#         output接近1 → 背景

# 建议: 将网络理解为"预测背景概率"
# 这样逻辑保持一致
```

## 推荐的训练策略

### 方案A: 保持网络输出语义不变（推荐）

在训练和推理时，对mask进行反转：

```python
# 训练时
def train_step(image, mask):
    # mask: 血管=0, 背景=1
    
    # 反转mask: 血管=1, 背景=0
    mask_inverted = 1.0 - mask
    
    # 网络预测"血管概率"
    pred = model(image)  # 血管应该接近1
    
    # 标准损失函数
    loss = bce_loss(pred, mask_inverted)
    
    return loss

# 推理时
def inference(image, mask):
    pred = model(image)  # 血管概率
    
    # 转回原始定义: 血管=0
    final_mask = 1.0 - pred
    
    return final_mask  # 血管=0, 背景=1
```

### 方案B: 修改网络语义

让网络直接预测"背景概率"：

```python
# 训练时
def train_step(image, mask):
    # mask: 血管=0, 背景=1
    
    # 网络预测"背景概率"
    pred = model(image)  # 背景应该接近1
    
    # 直接用mask作为target
    loss = bce_loss(pred, mask)
    
    return loss

# 推理时
def inference(image):
    pred = model(image)  # 背景概率
    # pred本身就是: 血管=0, 背景=1
    return pred
```

## 建议

**推荐使用方案A**，原因：
1. ✅ 符合传统语义分割习惯（预测目标）
2. ✅ 便于理解（网络找血管，而非找背景）
3. ✅ 只需在输入输出时转换，网络内部逻辑不变
4. ✅ 评估指标计算更直观

## 示例实现

```python
class MaskWrapper:
    """Mask转换包装器"""
    
    @staticmethod
    def to_network_format(mask):
        """
        转换为网络训练格式
        输入: mask (血管=0, 背景=1)
        输出: target (血管=1, 背景=0)
        """
        return 1.0 - mask
    
    @staticmethod
    def to_display_format(pred):
        """
        转换为可视化格式
        输入: pred (血管概率，接近1表示血管)
        输出: mask (血管=0, 背景=1)
        """
        return 1.0 - pred

# 使用示例
mask_original = dataset[0]['mask']  # 血管=0
mask_for_training = MaskWrapper.to_network_format(mask_original)

# 训练
pred = model(image)
loss = criterion(pred, mask_for_training)

# 推理可视化
pred = model(image)
mask_for_display = MaskWrapper.to_display_format(pred)
```

## 总结

虽然更改了mask的定义，但通过适当的转换，可以：
- ✅ 保持训练逻辑不变
- ✅ 使可视化更直观
- ✅ 符合NIR成像的物理直觉

关键在于在**数据加载**和**结果输出**时进行转换，训练过程保持标准做法。
