"""
Closed-Loop 2D-3D-Seg Consistency Learning Module
实现公式(24-28): 闭环一致性优化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class ConsistencyLearning(nn.Module):
    """
    闭环一致性学习
    实现2D-3D-Seg一致性约束
    """
    
    def __init__(self, config: dict, seg_network):
        """
        Args:
            config: 一致性配置
            seg_network: 分割网络 (用于从渲染结果提取结构)
        """
        super(ConsistencyLearning, self).__init__()
        
        self.seg_network = seg_network
        
        # 损失权重 (公式27)
        self.lambda_str = config['loss_weights']['lambda_str']
        self.lambda_skel = config['loss_weights']['lambda_skel']
        self.lambda_aux_str = config['loss_weights']['lambda_aux_str']
    
    def extract_structure_from_rendered(
        self, 
        rendered_image: torch.Tensor,
        tau_s: float = 0.5
    ) -> Dict[str, torch.Tensor]:
        """
        从渲染图像提取结构 (公式24)
        
        S_t^3D = f_seg(Î_t^3D)
        B_t^3D = Skel(1[S_t^3D > tau_s])
        
        Args:
            rendered_image: 渲染图像 [B, 1, H, W]
            tau_s: 概率阈值
        
        Returns:
            structure_dict: {
                'prob_map': 概率图 [B, 1, H, W]
                'skeleton': 骨架图 [B, H, W]
            }
        """
        # 提取概率图
        with torch.no_grad():
            prob_map = self.seg_network(rendered_image)
        
        # 提取骨架 (简化实现: 直接阈值化)
        skeleton = (prob_map.squeeze(1) > tau_s).float()
        
        return {
            'prob_map': prob_map,
            'skeleton': skeleton
        }
    
    def dice_coefficient(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor, 
        smooth: float = 1e-5
    ) -> torch.Tensor:
        """
        计算Dice系数
        
        Args:
            pred: 预测 [B, H, W] or [B, 1, H, W]
            target: 目标 [B, H, W] or [B, 1, H, W]
        
        Returns:
            dice: Dice系数 [B]
        """
        # 展平
        pred_flat = pred.view(pred.shape[0], -1)
        target_flat = target.view(target.shape[0], -1)
        
        # 计算交集和并集
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        # Dice系数
        dice = (2.0 * intersection + smooth) / (union + smooth)
        
        return dice
    
    def structure_consistency_loss(
        self,
        rendered_prob_map: torch.Tensor,
        original_prob_map: torch.Tensor,
        rendered_skeleton: torch.Tensor,
        original_skeleton: torch.Tensor
    ) -> torch.Tensor:
        """
        结构一致性损失 (公式25)
        
        L_str = Σ(1 - Dice(S_t^3D, S_t)) + λ_skel·Σ(1 - Dice(B_t^3D, B_t))
        
        Args:
            rendered_prob_map: 渲染结果的概率图 [B, 1, H, W]
            original_prob_map: 原始概率图 [B, 1, H, W]
            rendered_skeleton: 渲染结果的骨架 [B, H, W]
            original_skeleton: 原始骨架 [B, H, W]
        
        Returns:
            loss: 结构一致性损失
        """
        # 概率图一致性
        dice_prob = self.dice_coefficient(rendered_prob_map, original_prob_map)
        loss_prob = (1.0 - dice_prob).mean()
        
        # 骨架一致性
        dice_skel = self.dice_coefficient(rendered_skeleton, original_skeleton)
        loss_skel = (1.0 - dice_skel).mean()
        
        # 总损失
        total_loss = loss_prob + self.lambda_skel * loss_skel
        
        return total_loss
    
    def auxiliary_structure_consistency_loss(
        self,
        rendered_aux_views: torch.Tensor,
        generated_aux_views: torch.Tensor
    ) -> torch.Tensor:
        """
        辅助视角结构一致性损失 (公式26)
        
        L_aux-str = Σ λ_q (1 - Dice(f_seg(R(G, P_q)), f_seg(Ĩ_q)))
        
        Args:
            rendered_aux_views: 渲染的辅助视角 [N_aux, 1, H, W]
            generated_aux_views: 生成的辅助视角 [N_aux, 1, H, W]
        
        Returns:
            loss: 辅助视角结构一致性损失
        """
        # 提取结构
        with torch.no_grad():
            rendered_prob = self.seg_network(rendered_aux_views)
            generated_prob = self.seg_network(generated_aux_views)
        
        # Dice损失
        dice = self.dice_coefficient(rendered_prob, generated_prob)
        loss = (1.0 - dice).mean()
        
        return loss
    
    def forward(
        self,
        rendered_images: torch.Tensor,
        original_prob_maps: torch.Tensor,
        original_skeletons: torch.Tensor,
        rendered_aux_views: torch.Tensor = None,
        generated_aux_views: torch.Tensor = None,
        aux_weights: torch.Tensor = None
    ) -> Dict[str, torch.Tensor]:
        """
        完整的一致性损失 (公式27)
        
        L_consistency = λ_str·L_str + λ_aux-str·L_aux-str
        
        Args:
            rendered_images: 3D渲染图像 [B, 1, H, W]
            original_prob_maps: 原始概率图 [B, 1, H, W]
            original_skeletons: 原始骨架 [B, H, W]
            rendered_aux_views: 渲染的辅助视角 [N_aux, 1, H, W] (可选)
            generated_aux_views: 生成的辅助视角 [N_aux, 1, H, W] (可选)
            aux_weights: 辅助视角权重 [N_aux] (可选)
        
        Returns:
            loss_dict: 损失字典
        """
        # 从渲染结果提取结构 (公式24)
        rendered_structure = self.extract_structure_from_rendered(rendered_images)
        
        # 主视角结构一致性 (公式25)
        loss_str = self.structure_consistency_loss(
            rendered_structure['prob_map'],
            original_prob_maps,
            rendered_structure['skeleton'],
            original_skeletons
        )
        
        # 辅助视角结构一致性 (公式26)
        loss_aux_str = 0.0
        if rendered_aux_views is not None and generated_aux_views is not None:
            loss_aux_str = self.auxiliary_structure_consistency_loss(
                rendered_aux_views,
                generated_aux_views
            )
            
            # 应用权重
            if aux_weights is not None:
                loss_aux_str = loss_aux_str * aux_weights.mean()
        
        # 总一致性损失
        total_loss = (
            self.lambda_str * loss_str +
            self.lambda_aux_str * loss_aux_str
        )
        
        return {
            'total': total_loss,
            'structure_consistency': loss_str,
            'auxiliary_structure_consistency': loss_aux_str
        }


class UnifiedLoss(nn.Module):
    """
    统一总损失函数 (公式28)
    L_total = L_2D-enhance + L_3D-recon + L_consistency
    """
    
    def __init__(
        self,
        enhancement_loss,
        reconstruction_loss,
        consistency_learning
    ):
        super(UnifiedLoss, self).__init__()
        
        self.enhancement_loss = enhancement_loss
        self.reconstruction_loss = reconstruction_loss
        self.consistency_learning = consistency_learning
    
    def forward(
        self,
        # 增强相关
        enhanced_images: torch.Tensor,
        original_images: torch.Tensor,
        vessel_gating: torch.Tensor,
        skeleton_original: torch.Tensor,
        skeleton_enhanced: torch.Tensor,
        
        # 重建相关
        rendered_images: torch.Tensor,
        target_images: torch.Tensor,
        confidence_weights: torch.Tensor,
        current_poses: torch.Tensor = None,
        initial_poses: torch.Tensor = None,
        
        # 一致性相关
        original_prob_maps: torch.Tensor = None,
        rendered_aux_views: torch.Tensor = None,
        generated_aux_views: torch.Tensor = None,
        aux_weights: torch.Tensor = None,
        
        # 其他
        diffusion_loss: torch.Tensor = None
    ) -> Dict[str, torch.Tensor]:
        """
        计算统一总损失
        
        Returns:
            loss_dict: 完整的损失字典
        """
        # L_2D-enhance (公式13)
        enhancement_losses = self.enhancement_loss(
            enhanced_images,
            original_images,
            vessel_gating,
            skeleton_original,
            skeleton_enhanced,
            diffusion_loss
        )
        
        # L_3D-recon (公式23)
        reconstruction_losses = self.reconstruction_loss(
            rendered_images,
            target_images,
            vessel_gating,
            confidence_weights,
            current_poses,
            initial_poses
        )
        
        # L_consistency (公式27)
        consistency_losses = self.consistency_learning(
            rendered_images,
            original_prob_maps if original_prob_maps is not None else enhanced_images,
            skeleton_original,
            rendered_aux_views,
            generated_aux_views,
            aux_weights
        )
        
        # L_total (公式28)
        total_loss = (
            enhancement_losses['total'] +
            reconstruction_losses['total'] +
            consistency_losses['total']
        )
        
        # 汇总所有损失
        all_losses = {
            'total': total_loss,
            
            # 2D增强
            'enhancement_total': enhancement_losses['total'],
            'diffusion': enhancement_losses.get('diffusion', 0.0),
            'topology': enhancement_losses['topology'],
            'background': enhancement_losses['background'],
            
            # 3D重建
            'reconstruction_total': reconstruction_losses['total'],
            'rendering': reconstruction_losses['rendering'],
            'pose_prior': reconstruction_losses['pose_prior'],
            
            # 一致性
            'consistency_total': consistency_losses['total'],
            'structure_consistency': consistency_losses['structure_consistency'],
            'auxiliary_structure_consistency': consistency_losses['auxiliary_structure_consistency']
        }
        
        return all_losses


if __name__ == "__main__":
    # 测试代码
    import yaml
    from models.structure_prior import AttentionUNet
    
    with open("/home/claude/nir_vein_project/config/model_config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # 创建分割网络
    seg_net = AttentionUNet(in_channels=1, out_channels=1, base_channels=64)
    
    # 创建一致性学习模块
    consistency = ConsistencyLearning(config['consistency'], seg_net)
    
    # 测试数据
    rendered = torch.rand(2, 1, 512, 512)
    prob_maps = torch.rand(2, 1, 512, 512)
    skeletons = (torch.rand(2, 512, 512) > 0.5).float()
    
    # 计算损失
    losses = consistency(rendered, prob_maps, skeletons)
    
    print(f"Consistency losses: {losses}")
