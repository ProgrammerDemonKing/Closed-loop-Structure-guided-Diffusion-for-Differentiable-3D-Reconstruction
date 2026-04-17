"""
Data Preprocessing and Keyframe Selection Module
实现公式(2)的质量评分和关键帧筛选
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Tuple, Dict
from scipy import ndimage


class NIRPreprocessor:
    """NIR静脉图像预处理器"""
    
    def __init__(self, config: dict):
        self.config = config
        self.image_size = tuple(config['image_size'])
        self.quality_threshold = config['quality_threshold']
        self.alpha_1 = config['quality_weights']['alpha_1']
        self.alpha_2 = config['quality_weights']['alpha_2']
        self.alpha_3 = config['quality_weights']['alpha_3']
    
    def preprocess_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        单帧预处理: 去噪、归一化、ROI提取
        
        Args:
            frame: 原始NIR图像 [H, W] 或 [H, W, 1]
        
        Returns:
            processed_frame: 预处理后的图像 [H, W]
            roi_mask: ROI mask [H, W]
        """
        # 确保单通道
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. 基础去噪 (双边滤波保边去噪)
        denoised = cv2.bilateralFilter(frame, d=5, sigmaColor=50, sigmaSpace=50)
        
        # 2. 强度归一化到[0, 1]
        normalized = (denoised - denoised.min()) / (denoised.max() - denoised.min() + 1e-8)
        
        # 3. Resize到标准尺寸
        resized = cv2.resize(normalized, self.image_size, interpolation=cv2.INTER_LINEAR)
        
        # 4. ROI mask提取 (基于Otsu阈值分割前景)
        roi_mask = self._extract_roi_mask(resized)
        
        return resized, roi_mask
    
    def _extract_roi_mask(self, image: np.ndarray) -> np.ndarray:
        """
        提取手背/前臂ROI区域
        
        Args:
            image: 归一化图像 [H, W]
        
        Returns:
            mask: 二值ROI mask [H, W]
        """
        # 转换到uint8
        img_uint8 = (image * 255).astype(np.uint8)
        
        # Otsu阈值分割
        _, binary = cv2.threshold(img_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 形态学操作去除噪声
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # 填充孔洞
        mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
        
        return mask
    
    def compute_sharpness(self, image: np.ndarray, mask: np.ndarray = None) -> float:
        """
        计算图像清晰度 (Laplacian方差)
        
        Args:
            image: 图像 [H, W]
            mask: 可选的ROI mask
        
        Returns:
            sharpness_score: 清晰度分数
        """
        # Laplacian算子
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        
        if mask is not None:
            laplacian = laplacian * mask
            variance = np.var(laplacian[mask > 0])
        else:
            variance = np.var(laplacian)
        
        # 归一化到[0, 1]
        sharpness_score = np.clip(variance / 100.0, 0, 1)
        
        return sharpness_score
    
    def compute_exposure_quality(self, image: np.ndarray, mask: np.ndarray = None) -> float:
        """
        计算曝光质量 (基于直方图分布)
        
        Args:
            image: 图像 [H, W], 范围[0, 1]
            mask: 可选的ROI mask
        
        Returns:
            exposure_score: 曝光质量分数
        """
        if mask is not None:
            pixels = image[mask > 0]
        else:
            pixels = image.flatten()
        
        # 计算均值和标准差
        mean_intensity = np.mean(pixels)
        std_intensity = np.std(pixels)
        
        # 过曝/欠曝检测
        over_exposed = np.sum(pixels > 0.95) / len(pixels)
        under_exposed = np.sum(pixels < 0.05) / len(pixels)
        
        # 理想曝光: 均值接近0.5, 标准差适中, 极值像素少
        mean_penalty = 1.0 - 2.0 * abs(mean_intensity - 0.5)
        std_quality = np.clip(std_intensity / 0.3, 0, 1)  # 理想std约0.3
        extreme_penalty = 1.0 - (over_exposed + under_exposed)
        
        exposure_score = 0.4 * mean_penalty + 0.3 * std_quality + 0.3 * extreme_penalty
        exposure_score = np.clip(exposure_score, 0, 1)
        
        return exposure_score
    
    def compute_structure_visibility(self, image: np.ndarray, mask: np.ndarray = None) -> float:
        """
        计算结构可见性 (基于边缘响应强度)
        
        Args:
            image: 图像 [H, W]
            mask: 可选的ROI mask
        
        Returns:
            structure_score: 结构可见性分数
        """
        # Sobel边缘检测
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        if mask is not None:
            gradient_magnitude = gradient_magnitude * mask
            mean_gradient = np.mean(gradient_magnitude[mask > 0])
        else:
            mean_gradient = np.mean(gradient_magnitude)
        
        # 归一化
        structure_score = np.clip(mean_gradient / 0.5, 0, 1)
        
        return structure_score
    
    def compute_quality_score(self, image: np.ndarray, mask: np.ndarray) -> float:
        """
        计算综合质量评分 (公式2)
        
        q_t = α_1 * Sharp(I_t) + α_2 * Expo(I_t) + α_3 * Struct(I_t)
        
        Args:
            image: 图像 [H, W]
            mask: ROI mask [H, W]
        
        Returns:
            quality_score: 综合质量分数
        """
        sharp_score = self.compute_sharpness(image, mask)
        expo_score = self.compute_exposure_quality(image, mask)
        struct_score = self.compute_structure_visibility(image, mask)
        
        quality_score = (
            self.alpha_1 * sharp_score +
            self.alpha_2 * expo_score +
            self.alpha_3 * struct_score
        )
        
        return quality_score
    
    def select_keyframes(
        self, 
        frames: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[int], List[float]]:
        """
        关键帧筛选
        
        Args:
            frames: 原始视频帧列表
        
        Returns:
            keyframes: 选中的关键帧
            roi_masks: 对应的ROI masks
            indices: 关键帧在原序列中的索引
            scores: 对应的质量分数
        """
        keyframes = []
        roi_masks = []
        indices = []
        scores = []
        
        for i, frame in enumerate(frames):
            # 预处理
            processed, mask = self.preprocess_frame(frame)
            
            # 计算质量分数
            quality_score = self.compute_quality_score(processed, mask)
            
            # 筛选
            if quality_score >= self.quality_threshold:
                keyframes.append(processed)
                roi_masks.append(mask)
                indices.append(i)
                scores.append(quality_score)
        
        print(f"Selected {len(keyframes)}/{len(frames)} keyframes")
        
        return keyframes, roi_masks, indices, scores


def load_nir_video(video_path: str) -> List[np.ndarray]:
    """
    加载NIR视频
    
    Args:
        video_path: 视频文件路径
    
    Returns:
        frames: 帧列表
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    
    cap.release()
    print(f"Loaded {len(frames)} frames from {video_path}")
    
    return frames


if __name__ == "__main__":
    # 测试代码
    import yaml
    
    with open("/home/claude/nir_vein_project/config/model_config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    preprocessor = NIRPreprocessor(config['preprocessing'])
    
    # 生成测试数据
    test_frames = [np.random.randint(0, 255, (480, 640), dtype=np.uint8) for _ in range(10)]
    
    keyframes, masks, indices, scores = preprocessor.select_keyframes(test_frames)
    
    print(f"Keyframe indices: {indices}")
    print(f"Quality scores: {[f'{s:.3f}' for s in scores]}")
