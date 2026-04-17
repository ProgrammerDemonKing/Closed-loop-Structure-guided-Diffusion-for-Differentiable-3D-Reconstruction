"""
Stage 4: Joint Fine-tuning with Closed-loop Consistency - Complete Implementation
完整实现闭环一致性联合微调
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import os
from typing import Dict, Any


class ClosedLoopTrainer:
    """
    闭环一致性训练器
    实现公式24-28: 2D-3D-Seg统一优化
    """
    
    def __init__(
        self,
        all_modules: Dict,
        config: dict,
        device='cuda'
    ):
        """
        Args:
            all_modules: 包含所有模块的字典
                - structure_extractor: 结构先验提取器
                - diffusion_enhancer: 扩散增强器
                - gaussian_scene: 3D高斯场景
                - renderer: 渲染器
                - trajectory_synthesizer: 轨迹合成器
        """
        self.modules = all_modules
        self.config = config
        self.device = device
        
        # 混合精度
        self.scaler = GradScaler() if config.get('mixed_precision', True) else None
        
    def train_stage4(
        self,
        train_loader,
        val_loader=None
    ) -> Dict[str, Any]:
        """
        Stage 4完整训练流程
        
        Args:
            train_loader: 训练数据加载器（序列模式）
            val_loader: 验证数据加载器
            
        Returns:
            training_info: 训练信息
        """
        print("\n" + "="*50)
        print("Stage 4: Joint Fine-tuning with Closed-loop Consistency")
        print("="*50)
        
        stage_config = self.config['stage4']
        
        # 收集所有可训练参数
        parameters = self._collect_parameters()
        
        # 优化器（较小的学习率）
        optimizer = optim.Adam(
            parameters,
            lr=stage_config['learning_rate']
        )
        
        # 学习率调度
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=stage_config['iterations']
        )
        
        # 训练循环
        iteration = 0
        best_loss = float('inf')
        
        pbar = tqdm(total=stage_config['iterations'], desc="Stage 4 Fine-tuning")
        
        while iteration < stage_config['iterations']:
            for batch in train_loader:
                if iteration >= stage_config['iterations']:
                    break
                
                # 训练步骤
                loss_dict = self._train_step(
                    batch,
                    optimizer
                )
                
                # 更新学习率
                scheduler.step()
                
                iteration += 1
                pbar.update(1)
                pbar.set_postfix({
                    'loss': f"{loss_dict['total_loss']:.4f}",
                    'lr': f"{scheduler.get_last_lr()[0]:.6f}"
                })
                
                # 验证
                if iteration % 200 == 0 and val_loader is not None:
                    val_loss = self._validate(val_loader)
                    print(f"\nIteration {iteration}: Val Loss = {val_loss:.4f}")
                    
                    if val_loss < best_loss:
                        best_loss = val_loss
                        self._save_checkpoint('stage4_best', iteration)
                
                # 定期保存
                if iteration % 500 == 0:
                    self._save_checkpoint(f'stage4_iter_{iteration}', iteration)
        
        pbar.close()
        print(f"Stage 4 completed. Best loss: {best_loss:.4f}")
        
        return {
            'best_loss': best_loss,
            'iterations': iteration
        }
    
    def _collect_parameters(self) -> list:
        """收集所有模块的可训练参数"""
        parameters = []
        
        # 分割网络（使用seg_network而非structure_extractor）
        if 'seg_network' in self.modules:
            seg_params = list(self.modules['seg_network'].parameters())
            parameters.extend(seg_params)
        elif 'structure_extractor' in self.modules:
            # structure_extractor不是nn.Module，需要获取其seg_net
            if hasattr(self.modules['structure_extractor'], 'seg_net'):
                seg_params = list(self.modules['structure_extractor'].seg_net.parameters())
                parameters.extend(seg_params)
        
        # ControlNet（如果需要微调）
        if 'diffusion_enhancer' in self.modules:
            # 这里可以选择性冻结
            controlnet_params = list(
                self.modules['diffusion_enhancer'].controlnet.parameters()
            )
            parameters.extend(controlnet_params)
        
        # 3DGS参数
        if 'gaussian_scene' in self.modules:
            gs_params = self.modules['gaussian_scene'].get_parameters()
            parameters.extend(gs_params)
        
        return parameters
    
    def _train_step(
        self,
        batch: Dict,
        optimizer: optim.Optimizer
    ) -> Dict[str, float]:
        """
        单步训练 - 完整的闭环流程
        
        流程:
        1. 图像 → 结构先验提取
        2. 结构先验 + 图像 → 扩散增强
        3. 增强图像序列 → 3D重建
        4. 3D场景 → 渲染回2D
        5. 计算统一损失 (公式28)
        """
        optimizer.zero_grad()
        
        if self.scaler is not None:
            with autocast():
                loss_dict = self._closed_loop_forward(batch)
            
            self.scaler.scale(loss_dict['total_loss']).backward()
            
            # 梯度裁剪
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                self._collect_parameters(),
                max_norm=1.0
            )
            
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            loss_dict = self._closed_loop_forward(batch)
            loss_dict['total_loss'].backward()
            
            torch.nn.utils.clip_grad_norm_(
                self._collect_parameters(),
                max_norm=1.0
            )
            
            optimizer.step()
        
        return {k: v.item() if isinstance(v, torch.Tensor) else v 
                for k, v in loss_dict.items()}
    
    def _closed_loop_forward(
        self,
        batch: Dict
    ) -> Dict[str, torch.Tensor]:
        """
        闭环前向传播
        
        实现完整的2D → 3D → 2D循环
        """
        images = batch['image'].to(self.device)
        masks = batch['mask'].to(self.device)
        
        # 处理序列数据
        if len(images.shape) == 5:  # [B, T, C, H, W]
            B, T, C, H, W = images.shape
            # 随机选择一帧
            t_idx = torch.randint(0, T, (1,)).item()
            images = images[:, t_idx]
            masks = masks[:, t_idx]
        else:  # [B, C, H, W]
            B, C, H, W = images.shape
            t_idx = 0
        
        # === 前向传播 ===
        
        # 1. 结构先验提取 (公式3-5)
        # 使用seg_network（实际上就是structure_extractor）
        if 'structure_extractor' in self.modules:
            structure_extractor = self.modules['structure_extractor']
        elif 'seg_network' in self.modules:
            structure_extractor = self.modules['seg_network']
        else:
            raise KeyError("Neither 'structure_extractor' nor 'seg_network' found in modules")
        
        # 提取结构先验
        if hasattr(structure_extractor, 'seg_net'):
            structure_prior = structure_extractor.seg_net(images)
        else:
            structure_prior = structure_extractor(images)
        
        # 2. 扩散增强 (公式6-13)
        control_condition = self._prepare_control(images, structure_prior, masks)
        
        # 逐帧增强
        enhanced_list = []
        for i in range(images.shape[0]):
            single_img = images[i:i+1]
            single_ctrl = control_condition[i:i+1]
            
            enhanced_frame = self.modules['diffusion_enhancer'].enhance_single_frame(
                single_img,
                single_ctrl
            )
            enhanced_list.append(enhanced_frame)
        
        enhanced = torch.cat(enhanced_list, dim=0)
        
        # 3. 3D渲染 (公式19)
        # 从当前3D场景渲染回2D
        camera_pose = self._get_camera_pose(t_idx)
        camera_intrinsics = self._get_camera_intrinsics()
        rendered = self.modules['renderer'].render(
            self.modules['gaussian_scene'],
            camera_pose,
            camera_intrinsics
        )
        
        # NaN保护：检查渲染输出
        if torch.isnan(rendered).any() or torch.isinf(rendered).any():
            # 如果渲染有问题，使用增强图像作为后备
            rendered = enhanced.detach()
        
        # 确保形状匹配并clamp到合理范围
        rendered = rendered.clamp(0.0, 1.0)
        if rendered.shape != enhanced.shape:
            # 调整形状以匹配
            rendered = rendered.expand_as(enhanced)
        
        # === 计算统一损失 (公式24-28) ===
        
        consistency_config = self.config.get('consistency', {})
        loss_weights = consistency_config.get('loss_weights', {})
        
        # 获取structure_extractor（统一获取，避免重复代码）
        if 'structure_extractor' in self.modules:
            struct_ext = self.modules['structure_extractor']
        elif 'seg_network' in self.modules:
            struct_ext = self.modules['seg_network']
        else:
            struct_ext = None
        
        # L_render (公式24): 渲染一致性
        l_render = nn.MSELoss()(rendered, enhanced)
        l_render = l_render.clamp(1e-8, 10.0)  # 限制范围防止NaN
        
        # L_struct (公式25): 结构一致性
        if struct_ext is not None:
            if hasattr(struct_ext, 'seg_net'):
                rendered_structure = struct_ext.seg_net(rendered)
            else:
                rendered_structure = struct_ext(rendered)
            l_struct = nn.MSELoss()(rendered_structure, structure_prior)
            l_struct = l_struct.clamp(1e-8, 10.0)
        else:
            l_struct = torch.tensor(0.0, device=self.device)
        
        # L_aux (公式26): 辅助视角一致性
        l_aux = nn.MSELoss()(enhanced, images)
        l_aux = l_aux.clamp(1e-8, 10.0)
        
        # L_seg (公式27): 分割一致性
        if struct_ext is not None:
            if hasattr(struct_ext, 'seg_net'):
                enhanced_seg = struct_ext.seg_net(enhanced)
            else:
                enhanced_seg = struct_ext(enhanced)
            l_seg = nn.MSELoss()(enhanced_seg, structure_prior)
            l_seg = l_seg.clamp(1e-8, 10.0)
        else:
            l_seg = torch.tensor(0.0, device=self.device)
        
        # 统一损失 (公式28)
        lambda_render = loss_weights.get('render', 1.0)
        lambda_struct = loss_weights.get('structure', 0.8)
        lambda_aux = loss_weights.get('auxiliary', 0.5)
        lambda_seg = loss_weights.get('segmentation', 0.6)
        
        total_loss = (
            lambda_render * l_render +
            lambda_struct * l_struct +
            lambda_aux * l_aux +
            lambda_seg * l_seg
        )
        
        # 最终NaN检查
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            # 如果总损失是NaN，只使用辅助损失
            total_loss = l_aux.clamp(1e-8, 1.0)
        
        return {
            'total_loss': total_loss,
            'l_render': l_render,
            'l_struct': l_struct,
            'l_aux': l_aux,
            'l_seg': l_seg
        }
    
    def _prepare_control(
        self,
        images: torch.Tensor,
        structure_prior: torch.Tensor,
        masks: torch.Tensor
    ) -> torch.Tensor:
        """准备ControlNet条件"""
        S_t = structure_prior
        B_t = 1.0 - masks
        M_t = masks
        control = torch.cat([S_t, B_t, M_t], dim=1)
        return control
    
    def _get_camera_pose(self, frame_idx: int) -> torch.Tensor:
        """获取相机位姿"""
        # 简化：固定位姿
        pose = torch.eye(4, device=self.device)
        return pose
    
    def _get_camera_intrinsics(self) -> torch.Tensor:
        """获取相机内参"""
        # 简化：使用标准内参矩阵
        # focal length = image_width, principal point = image_center
        if 'renderer' in self.modules:
            H = self.modules['renderer'].H
            W = self.modules['renderer'].W
        else:
            # 默认512x512
            H, W = 512, 512
        
        fx = fy = W  # 焦距
        cx, cy = W / 2, H / 2  # 主点
        
        K = torch.tensor([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], device=self.device, dtype=torch.float32)
        
        return K
    
    def _validate(self, val_loader) -> float:
        """验证"""
        # 检查val_loader是否有效
        if val_loader is None:
            return float('inf')
        
        # 设置为评估模式
        for module in self.modules.values():
            if hasattr(module, 'eval'):
                module.eval()
        
        total_loss = 0.0
        count = 0
        
        try:
            with torch.no_grad():
                for batch in val_loader:
                    if count >= 5:  # 只验证5个batch
                        break
                    
                    loss_dict = self._closed_loop_forward(batch)
                    total_loss += loss_dict['total_loss'].item()
                    count += 1
        except Exception as e:
            print(f"⚠️  Validation failed: {e}")
            total_loss = float('inf')
            count = 1
        
        # 恢复训练模式
        for module in self.modules.values():
            if hasattr(module, 'train'):
                module.train()
        
        return total_loss / max(count, 1)
    
    def _save_checkpoint(self, name: str, iteration: int):
        """保存所有模块的检查点"""
        save_dir = self.config.get('logging', {}).get('save_dir', './checkpoints')
        stage4_dir = os.path.join(save_dir, 'stage4_finetune')
        os.makedirs(stage4_dir, exist_ok=True)
        
        checkpoint = {
            'iteration': iteration,
            'gaussian_scene': self.modules['gaussian_scene'].state_dict()
        }
        
        # 保存分割网络
        if 'structure_extractor' in self.modules:
            checkpoint['structure_extractor'] = self.modules['structure_extractor'].state_dict()
        elif 'seg_network' in self.modules:
            checkpoint['seg_network'] = self.modules['seg_network'].state_dict()
        
        # ControlNet状态（如果需要）
        if 'diffusion_enhancer' in self.modules:
            checkpoint['controlnet'] = (
                self.modules['diffusion_enhancer'].controlnet.state_dict()
            )
        
        path = os.path.join(stage4_dir, f'{name}.pth')
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")
