"""
ControlNet-Guided Diffusion Enhancement Module
实现公式(6-13): 结构保真扩散增强
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers import DDIMScheduler
from PIL import Image


class DiffusionEnhancer:
    """
    ControlNet引导的扩散增强器
    实现公式(6-13)
    """
    
    def __init__(self, config: dict, device='cuda'):
        self.config = config
        self.device = device
        self.kappa = config['gating']['kappa']
        
        # 损失权重 (公式13)
        self.lambda_diff = config['loss_weights']['lambda_diff']
        self.lambda_topo = config['loss_weights']['lambda_topo']
        self.lambda_bg = config['loss_weights']['lambda_bg']
        
        # 初始化ControlNet
        self.controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_seg",
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32
        )
        
        # 初始化Stable Diffusion pipeline
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            config['model_name'],
            controlnet=self.controlnet,
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
            safety_checker=None
        ).to(device)
        
        # DDIM调度器 (50步采样)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        
        self.num_inference_steps = config['num_inference_steps']
        self.guidance_scale = config['guidance_scale']
    
    def construct_condition(
        self, 
        prob_map: torch.Tensor, 
        skeleton: torch.Tensor, 
        roi_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        构造结构条件 (公式6)
        
        C_t = Concat(S_t, B_t, M_t)
        
        Args:
            prob_map: 血管概率图 [B, 1, H, W]
            skeleton: 骨架图 [B, H, W]
            roi_mask: ROI mask [B, H, W]
        
        Returns:
            condition: 多通道条件 [B, 3, H, W]
        """
        # 确保维度一致
        skeleton = skeleton.unsqueeze(1) if skeleton.dim() == 3 else skeleton
        roi_mask = roi_mask.unsqueeze(1) if roi_mask.dim() == 3 else roi_mask
        
        # Concat along channel dimension
        condition = torch.cat([prob_map, skeleton, roi_mask], dim=1)
        
        return condition
    
    def compute_vessel_gating(self, prob_map: torch.Tensor) -> torch.Tensor:
        """
        计算血管门控图 (公式9)
        
        G_t = σ(κ·S_t)
        
        Args:
            prob_map: 血管概率图 [B, 1, H, W]
        
        Returns:
            gating: 门控图 [B, 1, H, W]
        """
        gating = torch.sigmoid(self.kappa * prob_map)
        
        return gating
    
    def residual_enhancement(
        self, 
        original_image: torch.Tensor,
        enhanced_residual: torch.Tensor,
        gating: torch.Tensor
    ) -> torch.Tensor:
        """
        残差式增强 (公式8)
        
        Î_t = I_t + G_t ⊙ Δ_t
        
        Args:
            original_image: 原始图像 [B, 1, H, W]
            enhanced_residual: 增强残差 [B, 1, H, W]
            gating: 门控图 [B, 1, H, W]
        
        Returns:
            enhanced_image: 增强图像 [B, 1, H, W]
        """
        enhanced_image = original_image + gating * enhanced_residual
        
        # Clip到合理范围
        enhanced_image = torch.clamp(enhanced_image, 0.0, 1.0)
        
        return enhanced_image
    
    @torch.no_grad()
    def enhance_single_frame(
        self,
        image: torch.Tensor,
        condition: torch.Tensor,
        prompt: str = "enhance vein visibility, high contrast, clear vessels"
    ) -> torch.Tensor:
        """
        单帧增强 (使用预训练ControlNet)
        
        Args:
            image: 输入图像 [1, 1, H, W]
            condition: 结构条件 [1, 3, H, W]
            prompt: 文本提示
        
        Returns:
            enhanced: 增强图像 [1, 1, H, W]
        """
        # 转换为PIL格式 (ControlNet需要RGB)
        image_pil = self._tensor_to_pil(image)
        condition_pil = self._tensor_to_pil(condition)
        
        # 生成增强结果
        output = self.pipe(
            prompt=prompt,
            image=image_pil,
            controlnet_conditioning_image=condition_pil,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            height=image.shape[2],
            width=image.shape[3]
        )
        
        enhanced_pil = output.images[0]
        enhanced = self._pil_to_tensor(enhanced_pil)
        
        return enhanced
    
    def _tensor_to_pil(self, tensor: torch.Tensor) -> Image.Image:
        """将Tensor转换为PIL Image"""
        # [B, C, H, W] -> [H, W, C]
        if tensor.shape[1] == 1:
            # 单通道转RGB
            tensor = tensor.repeat(1, 3, 1, 1)
        
        image_np = tensor[0].permute(1, 2, 0).cpu().numpy()
        image_np = (image_np * 255).astype(np.uint8)
        
        return Image.fromarray(image_np)
    
    def _pil_to_tensor(self, pil_image: Image.Image) -> torch.Tensor:
        """将PIL Image转换为Tensor"""
        image_np = np.array(pil_image).astype(np.float32) / 255.0
        
        # RGB转灰度
        if len(image_np.shape) == 3:
            image_np = np.mean(image_np, axis=2)
        
        tensor = torch.from_numpy(image_np).unsqueeze(0).unsqueeze(0)
        
        return tensor.to(self.device)
    
    def compute_dice_loss(self, pred: torch.Tensor, target: torch.Tensor, smooth=1e-5) -> torch.Tensor:
        """
        计算Dice损失 (用于拓扑一致性)
        
        Args:
            pred: 预测 [B, H, W]
            target: 目标 [B, H, W]
        
        Returns:
            dice_loss: Dice损失
        """
        pred_flat = pred.view(pred.shape[0], -1)
        target_flat = target.view(target.shape[0], -1)
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice.mean()
        
        return dice_loss


class EnhancementLoss(nn.Module):
    """
    增强损失函数 (公式10, 12, 13)
    """
    
    def __init__(self, lambda_diff=1.0, lambda_topo=0.3, lambda_bg=0.2):
        super(EnhancementLoss, self).__init__()
        self.lambda_diff = lambda_diff
        self.lambda_topo = lambda_topo
        self.lambda_bg = lambda_bg
    
    def background_fidelity_loss(
        self, 
        enhanced: torch.Tensor, 
        original: torch.Tensor, 
        gating: torch.Tensor
    ) -> torch.Tensor:
        """
        背景保真损失 (公式10)
        
        L_bg = Σ ||(1 - G_t) ⊙ (Î_t - I_t)||_1
        
        Args:
            enhanced: 增强图像 [B, 1, H, W]
            original: 原始图像 [B, 1, H, W]
            gating: 门控图 [B, 1, H, W]
        
        Returns:
            loss_bg: 背景保真损失
        """
        background_mask = 1.0 - gating
        difference = enhanced - original
        
        loss_bg = torch.sum(torch.abs(background_mask * difference))
        
        return loss_bg
    
    def topology_consistency_loss(
        self, 
        skeleton_original: torch.Tensor, 
        skeleton_enhanced: torch.Tensor
    ) -> torch.Tensor:
        """
        拓扑一致性损失 (公式12)
        
        L_topo = Σ (1 - Dice(B_t, B̂_t))
        
        Args:
            skeleton_original: 原始骨架 [B, H, W]
            skeleton_enhanced: 增强后骨架 [B, H, W]
        
        Returns:
            loss_topo: 拓扑一致性损失
        """
        pred_flat = skeleton_enhanced.view(skeleton_enhanced.shape[0], -1)
        target_flat = skeleton_original.view(skeleton_original.shape[0], -1)
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2.0 * intersection + 1e-5) / (union + 1e-5)
        loss_topo = (1.0 - dice).mean()
        
        return loss_topo
    
    def forward(
        self, 
        enhanced: torch.Tensor,
        original: torch.Tensor,
        gating: torch.Tensor,
        skeleton_original: torch.Tensor,
        skeleton_enhanced: torch.Tensor,
        diffusion_loss: torch.Tensor = None
    ) -> dict:
        """
        总增强损失 (公式13)
        
        L_2D-enhance = λ_diff·L_diff + λ_topo·L_topo + λ_bg·L_bg
        
        Returns:
            loss_dict: 各项损失的字典
        """
        # 背景保真损失
        loss_bg = self.background_fidelity_loss(enhanced, original, gating)
        
        # 拓扑一致性损失
        loss_topo = self.topology_consistency_loss(skeleton_original, skeleton_enhanced)
        
        # 总损失
        total_loss = self.lambda_topo * loss_topo + self.lambda_bg * loss_bg
        
        if diffusion_loss is not None:
            total_loss += self.lambda_diff * diffusion_loss
        
        return {
            'total': total_loss,
            'diffusion': diffusion_loss if diffusion_loss is not None else 0.0,
            'topology': loss_topo,
            'background': loss_bg
        }


if __name__ == "__main__":
    # 测试代码
    import yaml
    
    with open("/home/claude/nir_vein_project/config/model_config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # 使用CPU测试
    enhancer = DiffusionEnhancer(config['diffusion'], device='cpu')
    
    # 测试条件构造
    prob_map = torch.rand(2, 1, 512, 512)
    skeleton = torch.rand(2, 512, 512) > 0.5
    roi_mask = torch.rand(2, 512, 512) > 0.3
    
    condition = enhancer.construct_condition(prob_map, skeleton.float(), roi_mask.float())
    print(f"Condition shape: {condition.shape}")
    
    # 测试门控
    gating = enhancer.compute_vessel_gating(prob_map)
    print(f"Gating shape: {gating.shape}")
    
    # 测试损失
    loss_fn = EnhancementLoss()
    enhanced = torch.rand(2, 1, 512, 512)
    original = torch.rand(2, 1, 512, 512)
    
    losses = loss_fn(
        enhanced, original, gating, 
        skeleton.float(), (torch.rand(2, 512, 512) > 0.5).float()
    )
    
    print(f"Losses: {losses}")
