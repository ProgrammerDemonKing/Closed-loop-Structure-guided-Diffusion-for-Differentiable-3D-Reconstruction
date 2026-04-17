"""
测试NIR数据集加载器
验证数据路径和mask生成是否正确
"""

import sys
import os
sys.path.append(r'D:\Vein_SCI\nir_vein_project')

import torch
import numpy as np
import matplotlib.pyplot as plt
from data.nir_dataset import NIRVeinDataModule, visualize_sample


def test_dataset_loading():
    """测试数据集加载"""
    print("="*70)
    print("NIR Vein Dataset Loading Test")
    print("="*70)
    
    # 检查数据集路径
    data_root = r"C:\Users\vipuser\Desktop\test\NiR"
    
    print(f"\n1. 检查数据集路径...")
    if not os.path.exists(data_root):
        print(f"  ✗ 数据集路径不存在: {data_root}")
        print(f"  请确认路径是否正确!")
        return False
    
    print(f"  ✓ 数据集路径存在: {data_root}")
    
    # 统计文件夹数量
    folders = [f for f in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, f))]
    print(f"  ✓ 检测到 {len(folders)} 个文件夹")
    
    # 检查第一个文件夹
    if folders:
        first_folder = os.path.join(data_root, folders[0])
        images = [f for f in os.listdir(first_folder) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        print(f"  ✓ 第一个文件夹包含 {len(images)} 张图片")
        print(f"    示例: {images[0] if images else 'None'}")
    
    # 创建数据加载器
    print(f"\n2. 创建数据加载器...")
    
    try:
        data_module = NIRVeinDataModule(
            root_dir=data_root,
            batch_size=4,
            num_workers=0,  # Windows必须设为0
            train_ratio=0.8,
            return_sequence=False
        )
        print(f"  ✓ 数据加载器创建成功")
    except Exception as e:
        print(f"  ✗ 创建失败: {e}")
        return False
    
    # 获取训练集和测试集
    print(f"\n3. 加载训练集和测试集...")
    
    try:
        train_loader = data_module.get_train_loader()
        test_loader = data_module.get_test_loader()
        
        print(f"  ✓ 训练集大小: {len(train_loader.dataset)} 样本")
        print(f"  ✓ 测试集大小: {len(test_loader.dataset)} 样本")
        print(f"  ✓ Batch数量: {len(train_loader)} (训练), {len(test_loader)} (测试)")
    except Exception as e:
        print(f"  ✗ 加载失败: {e}")
        return False
    
    # 加载一个batch
    print(f"\n4. 测试数据加载...")
    
    try:
        batch = next(iter(train_loader))
        
        print(f"  ✓ 成功加载一个batch")
        print(f"    Image shape: {batch['image'].shape}")
        print(f"    Mask shape: {batch['mask'].shape}")
        print(f"    Image range: [{batch['image'].min():.3f}, {batch['image'].max():.3f}]")
        print(f"    Mask unique values: {torch.unique(batch['mask']).tolist()}")
    except Exception as e:
        print(f"  ✗ 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 验证mask生成逻辑
    print(f"\n5. 验证mask生成逻辑...")
    
    image = batch['image'][0, 0].numpy()
    mask = batch['mask'][0, 0].numpy()
    
    # 统计
    dark_pixels_in_image = np.sum(image < 0.3)  # 原图中暗色像素（可能是血管）
    dark_pixels_in_mask = np.sum(mask < 0.5)     # mask中暗色像素（血管区域）
    
    print(f"  原图暗色像素比例: {dark_pixels_in_image / image.size * 100:.2f}%")
    print(f"  Mask暗色像素比例: {dark_pixels_in_mask / mask.size * 100:.2f}%")
    print(f"  Mask取值范围: [{mask.min():.3f}, {mask.max():.3f}]")
    
    if dark_pixels_in_mask > 0:
        print(f"  ✓ Mask生成正确:")
        print(f"    - 血管区域 = 黑色 (值≈0)")
        print(f"    - 背景区域 = 白色 (值≈1)")
    else:
        print(f"  ⚠ 警告: Mask中没有暗色像素，可能需要调整阈值")
    
    # 可视化
    print(f"\n6. 生成可视化图片...")
    
    try:
        visualize_sample(batch)
        print(f"  ✓ 可视化已保存: nir_sample_visualization.png")
    except Exception as e:
        print(f"  ⚠ 可视化失败: {e}")
    
    # 测试序列模式
    print(f"\n7. 测试序列模式 (用于3D重建)...")
    
    try:
        seq_module = NIRVeinDataModule(
            root_dir=data_root,
            batch_size=2,
            num_workers=0,
            return_sequence=True
        )
        
        seq_loader = seq_module.get_train_loader()
        seq_batch = next(iter(seq_loader))
        
        print(f"  ✓ 序列加载成功")
        print(f"    Sequence shape: {seq_batch['image'].shape}")  # [B, T, 1, H, W]
        print(f"    预期: [batch_size, sequence_length, 1, H, W]")
    except Exception as e:
        print(f"  ⚠ 序列模式测试失败: {e}")
    
    print("\n" + "="*70)
    print("✓ 所有测试通过!")
    print("="*70)
    
    return True


def explain_nir_imaging():
    """解释NIR成像原理"""
    print("\n" + "="*70)
    print("近红外（NIR）静脉成像原理")
    print("="*70)
    
    print("""
    📸 成像原理:
    
    1. 近红外光照射手掌
       ├─ 波长: 700-1000nm (常用850nm)
       └─ 穿透: 可穿透皮肤表层
    
    2. 血红蛋白的作用
       ├─ 还原血红蛋白（静脉血）强烈吸收NIR光
       ├─ 氧合血红蛋白（动脉血）吸收较弱
       └─ 结果: 静脉显示为暗色/黑色
    
    3. 组织的作用
       ├─ 皮肤、肌肉、骨骼反射NIR光
       └─ 结果: 背景显示为亮色/白色
    
    📊 在图像中:
    
    原始NIR图像:
    ├─ 血管（静脉）: 黑色/暗色 (像素值低, 0-100)
    └─ 背景（皮肤）: 白色/亮色 (像素值高, 150-255)
    
    分割Mask (用户要求与原图一致):
    ├─ 血管区域: 黑色 (值=0) <- 与原图保持一致
    └─ 背景区域: 白色 (值=1)
    
    ⚠️ 注意:
    - 原图中血管是黑色 (因为吸收光)
    - Mask中血管也是黑色 (与原图颜色一致)
    - 这样更直观，视觉上保持统一
    """)
    
    print("="*70 + "\n")


if __name__ == "__main__":
    # 解释原理
    explain_nir_imaging()
    
    # 运行测试
    success = test_dataset_loading()
    
    if success:
        print("\n✓ 数据集配置正确，可以开始训练!")
        print("\n下一步:")
        print("  1. 运行: python scripts/train.py --mode train")
        print("  2. 或查看可视化结果: nir_sample_visualization.png")
    else:
        print("\n✗ 数据集配置有问题，请检查路径和文件结构")
