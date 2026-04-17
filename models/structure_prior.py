"""
Structure Prior Extraction Module
实现公式(3-5): 血管概率图、骨架先验、置信度建模
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from skimage.morphology import skeletonize
from scipy.ndimage import label


class AttentionBlock(nn.Module):
    """注意力门控单元"""
    
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionUNet(nn.Module):
    """
    Attention U-Net for vessel segmentation
    实现公式(3): S_t = f_seg(I_t)
    """
    
    def __init__(self, in_channels=1, out_channels=1, base_channels=64):
        super(AttentionUNet, self).__init__()
        
        # Encoder
        self.enc1 = self._conv_block(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = self._conv_block(base_channels * 2, base_channels * 4)
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = self._conv_block(base_channels * 4, base_channels * 8)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = self._conv_block(base_channels * 8, base_channels * 16)
        
        # Decoder with Attention
        self.up4 = nn.ConvTranspose2d(base_channels * 16, base_channels * 8, 2, stride=2)
        self.att4 = AttentionBlock(F_g=base_channels * 8, F_l=base_channels * 8, F_int=base_channels * 4)
        self.dec4 = self._conv_block(base_channels * 16, base_channels * 8)
        
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.att3 = AttentionBlock(F_g=base_channels * 4, F_l=base_channels * 4, F_int=base_channels * 2)
        self.dec3 = self._conv_block(base_channels * 8, base_channels * 4)
        
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.att2 = AttentionBlock(F_g=base_channels * 2, F_l=base_channels * 2, F_int=base_channels)
        self.dec2 = self._conv_block(base_channels * 4, base_channels * 2)
        
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.att1 = AttentionBlock(F_g=base_channels, F_l=base_channels, F_int=base_channels // 2)
        self.dec1 = self._conv_block(base_channels * 2, base_channels)
        
        # Output
        self.out = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    
    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool4(e4))
        
        # Decoder with Attention
        d4 = self.up4(b)
        e4 = self.att4(g=d4, x=e4)
        d4 = torch.cat([e4, d4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        e3 = self.att3(g=d3, x=e3)
        d3 = torch.cat([e3, d3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        e2 = self.att2(g=d2, x=e2)
        d2 = torch.cat([e2, d2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        e1 = self.att1(g=d1, x=e1)
        d1 = torch.cat([e1, d1], dim=1)
        d1 = self.dec1(d1)
        
        # Output probability map
        out = self.sigmoid(self.out(d1))
        
        return out


class StructurePriorExtractor:
    """
    结构先验提取器
    实现公式(3-5)
    """
    
    def __init__(self, config: dict, device='cuda'):
        self.config = config
        self.device = device
        self.tau_s = config['skeleton']['probability_threshold']
        
        # 置信度权重 (公式5)
        self.alpha_1 = config['confidence']['alpha_1']
        self.alpha_2 = config['confidence']['alpha_2']
        self.alpha_3 = config['confidence']['alpha_3']
        
        # 初始化分割网络
        self.seg_net = AttentionUNet(
            in_channels=config['seg_network']['in_channels'],
            out_channels=config['seg_network']['out_channels'],
            base_channels=config['seg_network']['base_channels']
        ).to(device)
    
    def load_pretrained_weights(self, checkpoint_path: str):
        """加载预训练权重"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.seg_net.load_state_dict(checkpoint['model_state_dict'])
        self.seg_net.eval()
        print(f"Loaded pretrained segmentation network from {checkpoint_path}")
    
    def extract_probability_map(self, image: torch.Tensor) -> torch.Tensor:
        """
        提取血管概率图 (公式3)
        
        S_t = f_seg(I_t), S_t ∈ [0,1]^{H×W}
        
        Args:
            image: 输入图像 [B, 1, H, W]
        
        Returns:
            prob_map: 血管概率图 [B, 1, H, W]
        """
        with torch.no_grad():
            prob_map = self.seg_net(image)
        
        return prob_map
    
    def extract_skeleton(self, prob_map: np.ndarray) -> np.ndarray:
        """
        提取骨架先验 (公式4)
        
        B_t = Skel(1[S_t > tau_s])
        
        Args:
            prob_map: 血管概率图 [H, W], 范围[0, 1]
        
        Returns:
            skeleton: 骨架图 [H, W], 二值
        """
        # 阈值化
        binary = (prob_map > self.tau_s).astype(np.uint8)
        
        # Zhang-Suen细化算法
        skeleton = skeletonize(binary).astype(np.uint8)
        
        return skeleton
    
    def compute_entropy(self, prob_map: np.ndarray) -> float:
        """
        计算概率图平均熵 (公式5中的H̄(S_t))
        
        Args:
            prob_map: 血管概率图 [H, W]
        
        Returns:
            mean_entropy: 平均熵
        """
        # 避免log(0)
        p = np.clip(prob_map, 1e-8, 1 - 1e-8)
        entropy = -p * np.log(p) - (1 - p) * np.log(1 - p)
        mean_entropy = np.mean(entropy)
        
        # 归一化到[0, 1]
        normalized_entropy = mean_entropy / np.log(2)  # 最大熵为log(2)
        
        return normalized_entropy
    
    def compute_connectivity_score(self, skeleton: np.ndarray) -> float:
        """
        计算骨架连通性评分 (公式5中的C(B_t))
        
        Args:
            skeleton: 骨架图 [H, W]
        
        Returns:
            connectivity_score: 连通性分数
        """
        # 连通域分析
        labeled, num_components = label(skeleton)
        
        if num_components == 0:
            return 0.0
        
        # 计算最大连通分量占比
        component_sizes = [np.sum(labeled == i) for i in range(1, num_components + 1)]
        max_component_size = max(component_sizes)
        total_size = np.sum(skeleton)
        
        if total_size == 0:
            return 0.0
        
        connectivity_score = max_component_size / total_size
        
        return connectivity_score
    
    def compute_morphology_stability(self, skeleton: np.ndarray) -> float:
        """
        计算形态稳定性评分 (公式5中的V(B_t))
        
        Args:
            skeleton: 骨架图 [H, W]
        
        Returns:
            stability_score: 形态稳定性分数
        """
        if np.sum(skeleton) == 0:
            return 0.0
        
        # 计算骨架像素的局部密度标准差
        kernel = np.ones((5, 5), dtype=np.float32)
        local_density = cv2.filter2D(skeleton.astype(np.float32), -1, kernel)
        
        # 仅在骨架位置计算
        densities = local_density[skeleton > 0]
        
        if len(densities) == 0:
            return 0.0
        
        # 标准差越小,形态越稳定
        std = np.std(densities)
        stability_score = np.exp(-std / 5.0)  # 归一化
        
        return stability_score
    
    def compute_confidence_weight(
        self, 
        prob_map: np.ndarray, 
        skeleton: np.ndarray
    ) -> float:
        """
        计算结构置信度权重 (公式5)
        
        w_t = α_1(1 - H̄(S_t)) + α_2·C(B_t) + α_3·V(B_t)
        
        Args:
            prob_map: 血管概率图 [H, W]
            skeleton: 骨架图 [H, W]
        
        Returns:
            confidence_weight: 置信度权重
        """
        entropy = self.compute_entropy(prob_map)
        connectivity = self.compute_connectivity_score(skeleton)
        stability = self.compute_morphology_stability(skeleton)
        
        confidence_weight = (
            self.alpha_1 * (1.0 - entropy) +
            self.alpha_2 * connectivity +
            self.alpha_3 * stability
        )
        
        return confidence_weight
    
    def extract_structure_prior(
        self, 
        image: torch.Tensor
    ) -> dict:
        """
        完整的结构先验提取流程
        
        Args:
            image: 输入图像 [B, 1, H, W]
        
        Returns:
            structure_dict: {
                'prob_map': 血管概率图 [B, 1, H, W]
                'skeleton': 骨架图 [B, H, W]
                'confidence': 置信度权重 [B]
            }
        """
        batch_size = image.shape[0]
        
        # 1. 提取概率图 (公式3)
        prob_map = self.extract_probability_map(image)
        
        # 2. 提取骨架和置信度
        skeletons = []
        confidences = []
        
        for i in range(batch_size):
            prob_np = prob_map[i, 0].cpu().numpy()
            
            # 提取骨架 (公式4)
            skeleton = self.extract_skeleton(prob_np)
            
            # 计算置信度 (公式5)
            confidence = self.compute_confidence_weight(prob_np, skeleton)
            
            skeletons.append(skeleton)
            confidences.append(confidence)
        
        skeletons = np.stack(skeletons, axis=0)
        confidences = np.array(confidences)
        
        return {
            'prob_map': prob_map,
            'skeleton': torch.from_numpy(skeletons).float().to(self.device),
            'confidence': torch.from_numpy(confidences).float().to(self.device)
        }


if __name__ == "__main__":
    # 测试代码
    import yaml
    
    with open("/home/claude/nir_vein_project/config/model_config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    extractor = StructurePriorExtractor(config['structure_prior'], device='cpu')
    
    # 测试数据
    test_image = torch.randn(2, 1, 512, 512)
    
    structure = extractor.extract_structure_prior(test_image)
    
    print(f"Probability map shape: {structure['prob_map'].shape}")
    print(f"Skeleton shape: {structure['skeleton'].shape}")
    print(f"Confidence weights: {structure['confidence']}")
