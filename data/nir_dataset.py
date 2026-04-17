"""
NIR Vein Dataset Loader
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict
import random


class NIRVeinDataset(Dataset):
    """
    NIR静脉数据集
    
    数据集结构:
    - 根目录下有500个文件夹
    - 每个文件夹包含12张NIR图像
    
    注意: NIR图像中，血管是黑色的（血红蛋白吸收光）
    """
    
    def __init__(
        self,
        root_dir: str = r"C:\Users\vipuser\Desktop\test\NiR",
        split: str = "train",
        train_ratio: float = 0.8,
        image_size: Tuple[int, int] = (512, 512),
        transform=None,
        return_sequence: bool = False,
        sequence_length: int = 12,
        invert_mask_for_training: bool = True
    ):
        """
        Args:
            root_dir: 数据集根目录
            split: 'train' 或 'test'
            train_ratio: 训练集比例
            image_size: 目标图像尺寸
            transform: 数据增强
            return_sequence: 是否返回序列（用于3D重建）
            sequence_length: 序列长度
            invert_mask_for_training: 是否反转mask用于训练
                True: 返回mask中血管=1 (网络预测血管)
                False: 返回mask中血管=0 (与原图一致，用于可视化)
        """
        self.root_dir = root_dir
        self.split = split
        self.image_size = image_size
        self.transform = transform
        self.return_sequence = return_sequence
        self.sequence_length = sequence_length
        self.invert_mask_for_training = invert_mask_for_training
        
        # 获取所有文件夹
        all_folders = sorted([
            f for f in os.listdir(root_dir) 
            if os.path.isdir(os.path.join(root_dir, f))
        ])
        
        # 划分训练/测试集
        num_train = int(len(all_folders) * train_ratio)
        
        if split == "train":
            self.folders = all_folders[:num_train]
        else:
            self.folders = all_folders[num_train:]
        
        # 如果是序列模式，每个文件夹是一个样本
        # 如果是单帧模式，每张图片是一个样本
        if return_sequence:
            self.samples = self.folders
        else:
            # 展开所有图片
            self.samples = []
            for folder in self.folders:
                folder_path = os.path.join(root_dir, folder)
                images = sorted([
                    os.path.join(folder_path, f)
                    for f in os.listdir(folder_path)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
                ])
                self.samples.extend(images)
        
        print(f"NIR Vein Dataset [{split}]:")
        print(f"  Total folders: {len(all_folders)}")
        print(f"  {split} folders: {len(self.folders)}")
        print(f"  {split} samples: {len(self.samples)}")
    
    def __len__(self):
        return len(self.samples)
    
    def _load_and_preprocess(self, image_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载并预处理单张图像
        
        Returns:
            image: 预处理后的图像 [H, W], 范围[0, 1]
            mask: 伪标签mask [H, W], 血管=0(黑), 背景=1(白)
        """
        # 读取图像（灰度）
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Resize
        image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_LINEAR)
        
        # 归一化到[0, 1]
        image = image.astype(np.float32) / 255.0
        
        # 生成伪标签mask
        mask = self._generate_pseudo_mask(image)
        
        return image, mask
    
    def _generate_pseudo_mask(self, image: np.ndarray) -> np.ndarray:
        """
        生成伪标签mask
        
        NIR成像原理:
        - 血管（静脉）吸收近红外光 -> 暗色/黑色 (低像素值)
        - 背景（皮肤）反射近红外光 -> 亮色/白色 (高像素值)
        
        用户要求:
        - 低像素值区域 -> 血管 -> mask=0 (黑色)
        - 高像素值区域 -> 背景 -> mask=1 (白色)
        
        这样mask与原图保持一致的颜色
        
        Args:
            image: 归一化图像 [0, 1]
        
        Returns:
            mask: 二值mask, 血管=0(黑色), 背景=1(白色)
        """
        # 1. 直接对原图进行阈值分割
        # 转换为uint8
        image_uint8 = (image * 255).astype(np.uint8)
        
        # 2. 自适应阈值分割
        # THRESH_BINARY: 高于阈值->255(白), 低于阈值->0(黑)
        mask = cv2.adaptiveThreshold(
            image_uint8,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=-5
        )
        
        # 3. 形态学操作去噪
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # 4. 转换为[0, 1]
        mask = (mask / 255.0).astype(np.float32)
        
        return mask
    
    def __getitem__(self, idx):
        if self.return_sequence:
            # 返回序列（用于3D重建）
            folder = self.samples[idx]
            folder_path = os.path.join(self.root_dir, folder)
            
            # 获取该文件夹下所有图片
            images = sorted([
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
            ])
            
            # 随机选择sequence_length张
            if len(images) > self.sequence_length:
                start_idx = random.randint(0, len(images) - self.sequence_length)
                images = images[start_idx:start_idx + self.sequence_length]
            
            # 加载所有图片
            image_list = []
            mask_list = []
            
            for img_path in images:
                img, mask = self._load_and_preprocess(img_path)
                image_list.append(img)
                mask_list.append(mask)
            
            # 转换为tensor
            images_tensor = torch.from_numpy(np.stack(image_list, axis=0))
            masks_tensor = torch.from_numpy(np.stack(mask_list, axis=0))
            
            images_tensor = images_tensor.unsqueeze(1)
            masks_tensor = masks_tensor.unsqueeze(1)
            
            return {
                'image': images_tensor,
                'mask': masks_tensor,
                'folder': folder
            }
        
        else:
            # 返回单帧（用于分割网络训练）
            image_path = self.samples[idx]
            image, mask = self._load_and_preprocess(image_path)
            
            # 数据增强
            if self.transform:
                pass
            
            # 转换为tensor
            image = torch.from_numpy(image).unsqueeze(0)
            mask = torch.from_numpy(mask).unsqueeze(0)
            
            # 如果需要反转mask用于训练
            if self.invert_mask_for_training:
                mask = 1.0 - mask
            
            return {
                'image': image,
                'mask': mask,
                'path': image_path
            }


class NIRVeinDataModule:
    """数据模块，统一管理训练/测试数据加载"""
    
    def __init__(
        self,
        root_dir: str = r"C:\Users\vipuser\Desktop\test\NiR",
        batch_size: int = 8,
        num_workers: int = 4,
        train_ratio: float = 0.8,
        image_size: Tuple[int, int] = (512, 512),
        return_sequence: bool = False
    ):
        self.root_dir = root_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_ratio = train_ratio
        self.image_size = image_size
        self.return_sequence = return_sequence
    
    def get_train_loader(self) -> DataLoader:
        """获取训练集DataLoader"""
        dataset = NIRVeinDataset(
            root_dir=self.root_dir,
            split="train",
            train_ratio=self.train_ratio,
            image_size=self.image_size,
            return_sequence=self.return_sequence
        )
        
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_test_loader(self) -> DataLoader:
        """获取测试集DataLoader"""
        dataset = NIRVeinDataset(
            root_dir=self.root_dir,
            split="test",
            train_ratio=self.train_ratio,
            image_size=self.image_size,
            return_sequence=self.return_sequence
        )
        
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )


def visualize_sample(sample: Dict):
    """可视化样本"""
    import matplotlib.pyplot as plt
    
    image = sample['image'][0, 0].numpy()
    mask = sample['mask'][0, 0].numpy()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原图（血管是黑色）
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original NIR Image (Veins are DARK)', fontsize=12)
    axes[0].axis('off')
    
    # Mask（血管也是黑色）
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title('Vessel Mask (Veins=BLACK=0)', fontsize=12)
    axes[1].axis('off')
    
    # 叠加显示
    overlay = np.stack([image, image, image], axis=2)
    vessel_mask_binary = mask < 0.5
    overlay[vessel_mask_binary, 0] = 1.0
    overlay[vessel_mask_binary, 1] = 0.0
    overlay[vessel_mask_binary, 2] = 0.0
    
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay (Vessels in RED)', fontsize=12)
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('nir_sample_visualization.png', dpi=150, bbox_inches='tight')
    print("Visualization saved: nir_sample_visualization.png")
    print("  - Original: Veins are BLACK (dark)")
    print("  - Mask: Veins are BLACK (value=0)")
    plt.close()


if __name__ == "__main__":
    print("="*50)
    print("Testing NIR Vein Dataset Loader")
    print("="*50)
    
    data_module = NIRVeinDataModule(
        root_dir=r"D:\Vein_database\Database\NiR",
        batch_size=4,
        num_workers=0,
        train_ratio=0.8,
        return_sequence=False
    )
    
    train_loader = data_module.get_train_loader()
    
    print("\nLoading first batch...")
    sample = next(iter(train_loader))
    
    print(f"\nBatch info:")
    print(f"  Image shape: {sample['image'].shape}")
    print(f"  Mask shape: {sample['mask'].shape}")
    print(f"  Image range: [{sample['image'].min():.3f}, {sample['image'].max():.3f}]")
    print(f"  Mask unique values: {torch.unique(sample['mask'])}")
    
    print("\nGenerating visualization...")
    visualize_sample(sample)
    
    print("\n✓ Dataset loader test completed!")