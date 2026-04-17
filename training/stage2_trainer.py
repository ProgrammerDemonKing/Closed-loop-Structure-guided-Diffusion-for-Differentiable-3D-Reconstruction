"""
Stage 2: ControlNet Diffusion Enhancement - Complete Implementation
完整实现ControlNet扩散增强训练
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import os
from typing import Dict, Any


class DiffusionTrainer:
    """
    ControlNet扩散增强训练器
    实现公式6-13: 结构条件控制、血管门控、拓扑一致性
    """
    
    def __init__(
        self,
        diffusion_enhancer,
        structure_extractor,
        config: dict,
        device='cuda'
    ):
        self.diffusion_enhancer = diffusion_enhancer
        self.structure_extractor = structure_extractor
        self.config = config
        self.device = device
        
        # 混合精度训练
        self.scaler = GradScaler() if config.get('mixed_precision', True) else None
        
    def train_stage2(
        self,
        train_loader,
        val_loader=None
    ) -> Dict[str, Any]:
        """
        Stage 2完整训练流程
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            
        Returns:
            training_info: 训练信息
        """
        print("\n" + "="*50)
        print("Stage 2: ControlNet Diffusion Enhancement Training")
        print("="*50)
        
        stage_config = self.config['stage2']
        
        # 冻结Stable Diffusion主体，只训练ControlNet
        self._freeze_sd_weights()
        
        # 优化器
        optimizer = optim.AdamW(
            self.diffusion_enhancer.controlnet.parameters(),
            lr=stage_config['learning_rate'],
            weight_decay=0.01
        )
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=stage_config['iterations']
        )
        
        # 训练循环
        iteration = 0
        best_val_loss = float('inf')
        
        pbar = tqdm(total=stage_config['iterations'], desc="Stage 2 Training")
        
        while iteration < stage_config['iterations']:
            for batch in train_loader:
                if iteration >= stage_config['iterations']:
                    break
                
                # 数据准备
                images = batch['image'].to(self.device)  # [B, 1, H, W]
                masks = batch['mask'].to(self.device)
                
                # 1. 提取结构先验 (公式3-5)
                with torch.no_grad():
                    # StructurePriorExtractor内部有seg_net，需要先获取
                    if hasattr(self.structure_extractor, 'seg_net'):
                        structure_prior = self.structure_extractor.seg_net(images)
                    else:
                        # 如果structure_extractor本身就是seg_network
                        structure_prior = self.structure_extractor(images)
                    # structure_prior: 血管概率图 [B, 1, H, W]
                
                # 2. 准备ControlNet条件
                control_condition = self._prepare_control_condition(
                    images, 
                    structure_prior, 
                    masks
                )  # [B, 3, H, W]: S_t, B_t, M_t
                
                # 3. 训练ControlNet
                loss_dict = self._train_step(
                    images,
                    control_condition,
                    structure_prior,
                    optimizer
                )
                
                # 更新学习率
                scheduler.step()
                
                # 记录
                iteration += 1
                pbar.update(1)
                pbar.set_postfix({
                    'loss': f"{loss_dict['total_loss']:.4f}",
                    'lr': f"{scheduler.get_last_lr()[0]:.6f}"
                })
                
                # 验证
                if iteration % 500 == 0 and val_loader is not None:
                    val_loss = self._validate(val_loader)
                    print(f"\nIteration {iteration}: Val Loss = {val_loss:.4f}")
                    
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        self._save_checkpoint('stage2_best', iteration)
                
                # 定期保存
                if iteration % 1000 == 0:
                    self._save_checkpoint(f'stage2_iter_{iteration}', iteration)
        
        pbar.close()
        print(f"Stage 2 completed. Best val loss: {best_val_loss:.4f}")
        
        return {
            'best_val_loss': best_val_loss,
            'iterations': iteration
        }
    
    def _prepare_control_condition(
        self,
        images: torch.Tensor,
        structure_prior: torch.Tensor,
        masks: torch.Tensor
    ) -> torch.Tensor:
        """
        准备ControlNet的三通道条件输入 (公式6)
        
        Args:
            images: 原始图像 [B, 1, H, W]
            structure_prior: 结构先验 [B, 1, H, W]
            masks: 分割mask [B, 1, H, W]
            
        Returns:
            control: 控制条件 [B, 3, H, W]
        """
        # S_t: 结构先验（血管概率图）
        S_t = structure_prior
        
        # B_t: 背景区域 (1 - mask)
        B_t = 1.0 - masks
        
        # M_t: 血管mask
        M_t = masks
        
        # 组合为3通道
        control = torch.cat([S_t, B_t, M_t], dim=1)  # [B, 3, H, W]
        
        return control
    
    def _train_step(
        self,
        images: torch.Tensor,
        control_condition: torch.Tensor,
        structure_prior: torch.Tensor,
        optimizer: optim.Optimizer
    ) -> Dict[str, float]:
        """
        单步训练
        
        实现公式7-13的损失函数
        """
        optimizer.zero_grad()
        
        # 混合精度训练
        if self.scaler is not None:
            with autocast():
                loss_dict = self._compute_losses(
                    images,
                    control_condition,
                    structure_prior
                )
            
            self.scaler.scale(loss_dict['total_loss']).backward()
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            loss_dict = self._compute_losses(
                images,
                control_condition,
                structure_prior
            )
            loss_dict['total_loss'].backward()
            optimizer.step()
        
        return {k: v.item() if isinstance(v, torch.Tensor) else v 
                for k, v in loss_dict.items()}
    
    def _compute_losses(
        self,
        images: torch.Tensor,
        control_condition: torch.Tensor,
        structure_prior: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        计算扩散损失 (公式7-13)
        
        Returns:
            loss_dict: 包含各项损失
        """
        diffusion_config = self.config.get('diffusion', {})
        loss_weights = diffusion_config.get('loss_weights', {})
        
        # 1. 基础扩散损失 L_diff (公式7)
        # 使用ControlNet生成增强图像
        enhanced_list = []
        for i in range(images.shape[0]):
            single_img = images[i:i+1]
            single_ctrl = control_condition[i:i+1]
            
            # 调用enhance_single_frame（不需要num_inference_steps参数）
            enhanced_frame = self.diffusion_enhancer.enhance_single_frame(
                single_img,
                single_ctrl
            )
            enhanced_list.append(enhanced_frame)
        
        enhanced = torch.cat(enhanced_list, dim=0)
        
        # 重建损失
        l_diff = nn.MSELoss()(enhanced, images)
        
        # 2. 血管门控损失 L_vessel (公式9)
        # g(x) = 1 / (1 + exp(-κ(p(x) - 0.5)))
        kappa = diffusion_config.get('gating', {}).get('kappa', 5.0)
        vessel_gate = torch.sigmoid(kappa * (structure_prior - 0.5))
        
        # 加权MSE
        l_vessel = torch.mean(vessel_gate * (enhanced - images) ** 2)
        
        # 3. 背景保真损失 L_bg (公式10)
        background_mask = (structure_prior < 0.3).float()
        l_bg = torch.mean(background_mask * (enhanced - images) ** 2)
        
        # 4. 拓扑一致性损失 L_topo (公式12)
        # 使用骨架距离
        l_topo = self._topology_consistency_loss(
            enhanced,
            structure_prior
        )
        
        # 总损失 (公式13)
        lambda_diff = loss_weights.get('lambda_diff', 1.0)
        lambda_vessel = loss_weights.get('vessel_gate', 0.5)
        lambda_bg = loss_weights.get('background', 0.3)
        lambda_topo = loss_weights.get('topology', 0.2)
        
        total_loss = (
            lambda_diff * l_diff +
            lambda_vessel * l_vessel +
            lambda_bg * l_bg +
            lambda_topo * l_topo
        )
        
        return {
            'total_loss': total_loss,
            'l_diff': l_diff,
            'l_vessel': l_vessel,
            'l_bg': l_bg,
            'l_topo': l_topo
        }
    
    def _topology_consistency_loss(
        self,
        enhanced: torch.Tensor,
        structure_prior: torch.Tensor
    ) -> torch.Tensor:
        """
        拓扑一致性损失 (公式12)
        
        使用形态学操作提取骨架并计算一致性
        """
        # 简化实现：使用梯度作为拓扑特征
        grad_enhanced = self._compute_gradient(enhanced)
        grad_structure = self._compute_gradient(structure_prior)
        
        loss = nn.MSELoss()(grad_enhanced, grad_structure)
        
        return loss
    
    def _compute_gradient(self, x: torch.Tensor) -> torch.Tensor:
        """计算图像梯度"""
        # Sobel算子
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
        
        grad_x = nn.functional.conv2d(x, sobel_x, padding=1)
        grad_y = nn.functional.conv2d(x, sobel_y, padding=1)
        
        gradient = torch.sqrt(grad_x**2 + grad_y**2 + 1e-6)
        
        return gradient
    
    def _freeze_sd_weights(self):
        """冻结Stable Diffusion主体权重"""
        # 只训练ControlNet部分
        if hasattr(self.diffusion_enhancer, 'pipeline'):
            for param in self.diffusion_enhancer.pipeline.unet.parameters():
                param.requires_grad = False
            for param in self.diffusion_enhancer.pipeline.vae.parameters():
                param.requires_grad = False
            for param in self.diffusion_enhancer.pipeline.text_encoder.parameters():
                param.requires_grad = False
        
        print("✓ Frozen Stable Diffusion weights (only training ControlNet)")
    
    def _validate(self, val_loader) -> float:
        """验证"""
        self.diffusion_enhancer.eval()
        total_loss = 0.0
        count = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if count >= 10:  # 只验证10个batch
                    break
                
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # 修复：正确调用structure_extractor
                if hasattr(self.structure_extractor, 'seg_net'):
                    structure_prior = self.structure_extractor.seg_net(images)
                else:
                    structure_prior = self.structure_extractor(images)
                    
                control_condition = self._prepare_control_condition(
                    images, structure_prior, masks
                )
                
                loss_dict = self._compute_losses(
                    images, control_condition, structure_prior
                )
                
                total_loss += loss_dict['total_loss'].item()
                count += 1
        
        self.diffusion_enhancer.train()
        
        return total_loss / max(count, 1)
    
    def _save_checkpoint(self, name: str, iteration: int):
        """保存检查点"""
        save_dir = self.config.get('logging', {}).get('save_dir', './checkpoints')
        os.makedirs(save_dir, exist_ok=True)
        
        checkpoint = {
            'controlnet_state_dict': self.diffusion_enhancer.controlnet.state_dict(),
            'iteration': iteration
        }
        
        path = os.path.join(save_dir, f'{name}.pth')
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")
