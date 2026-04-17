"""
3D Gaussian Splatting Reconstruction Module
实现公式(16-23): 显式三维重建
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple


class GaussianPrimitive:
    """
    单个高斯原语 (公式17)
    g_k = (μ_k, Σ_k, α_k, c_k)
    """
    
    def __init__(
        self,
        position: torch.Tensor,  # μ_k: [3]
        scale: torch.Tensor,     # S_k: [3]
        rotation: torch.Tensor,  # R_k: [4] (quaternion)
        opacity: torch.Tensor,   # α_k: [1]
        color: torch.Tensor      # c_k: [3] or SH coefficients
    ):
        self.position = position
        self.scale = scale
        self.rotation = rotation
        self.opacity = opacity
        self.color = color
    
    def compute_covariance(self) -> torch.Tensor:
        """
        计算协方差矩阵 (公式18)
        
        Σ_k = R_k S_k S_k^T R_k^T
        
        Returns:
            covariance: [3, 3]
        """
        # 四元数转旋转矩阵
        R = self._quaternion_to_rotation_matrix(self.rotation)
        
        # 缩放矩阵
        S = torch.diag(self.scale)
        
        # 协方差
        covariance = R @ S @ S.T @ R.T
        
        return covariance
    
    @staticmethod
    def _quaternion_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
        """四元数转旋转矩阵"""
        q = q / (torch.norm(q) + 1e-8)  # 归一化
        
        w, x, y, z = q[0], q[1], q[2], q[3]
        
        R = torch.zeros(3, 3, device=q.device, dtype=q.dtype)
        
        R[0, 0] = 1 - 2 * (y**2 + z**2)
        R[0, 1] = 2 * (x*y - w*z)
        R[0, 2] = 2 * (x*z + w*y)
        
        R[1, 0] = 2 * (x*y + w*z)
        R[1, 1] = 1 - 2 * (x**2 + z**2)
        R[1, 2] = 2 * (y*z - w*x)
        
        R[2, 0] = 2 * (x*z - w*y)
        R[2, 1] = 2 * (y*z + w*x)
        R[2, 2] = 1 - 2 * (x**2 + y**2)
        
        return R


class GaussianScene(nn.Module):
    """
    3D高斯场景表示 (公式16)
    G = {g_k}_{k=1}^N
    """
    
    def __init__(self, num_gaussians: int, device='cuda'):
        super().__init__()
        self.num_gaussians = num_gaussians
        self.device = device
        
        # 可学习参数
        self.positions = nn.Parameter(torch.zeros(num_gaussians, 3, device=device))
        self.scales = nn.Parameter(torch.ones(num_gaussians, 3, device=device))
        self.rotations = nn.Parameter(torch.zeros(num_gaussians, 4, device=device))
        self.opacities = nn.Parameter(torch.ones(num_gaussians, 1, device=device) * 0.5)
        self.colors = nn.Parameter(torch.rand(num_gaussians, 3, device=device))
        
        # 初始化旋转为单位四元数
        self.rotations.data[:, 0] = 1.0
    
    def initialize_from_point_cloud(
        self, 
        points: np.ndarray, 
        colors: np.ndarray = None
    ):
        """
        从点云初始化高斯场
        
        Args:
            points: 点云 [N, 3]
            colors: 颜色 [N, 3] (可选)
        """
        num_points = min(len(points), self.num_gaussians)
        
        # 随机采样点
        indices = np.random.choice(len(points), num_points, replace=False)
        sampled_points = points[indices]
        
        # 设置位置
        self.positions.data[:num_points] = torch.from_numpy(sampled_points).float().to(self.device)
        
        # 设置颜色
        if colors is not None:
            sampled_colors = colors[indices]
            self.colors.data[:num_points] = torch.from_numpy(sampled_colors).float().to(self.device)
        
        # 设置初始缩放 (基于局部密度)
        # 简化实现: 使用固定值
        self.scales.data[:num_points] = 0.01
        
        print(f"Initialized {num_points} Gaussians from point cloud")
    
    def get_parameters(self) -> List[nn.Parameter]:
        """获取所有可学习参数"""
        return [
            self.positions,
            self.scales,
            self.rotations,
            self.opacities,
            self.colors
        ]


class GaussianRenderer:
    """
    3DGS可微渲染器 (公式19)
    Î_t^3D = R(G, P_t, K)
    """
    
    def __init__(self, image_height: int, image_width: int):
        self.H = image_height
        self.W = image_width
    
    def render(
        self,
        gaussians: GaussianScene,
        camera_pose: torch.Tensor,  # [4, 4]
        camera_intrinsics: torch.Tensor  # [3, 3]
    ) -> torch.Tensor:
        """
        渲染高斯场景
        
        Args:
            gaussians: 高斯场景
            camera_pose: 相机位姿
            camera_intrinsics: 相机内参
        
        Returns:
            rendered_image: [1, 1, H, W]
        """
        # 简化的光栅化实现
        # 实际应使用diff-gaussian-rasterization库
        
        # 1. 将高斯投影到图像平面
        positions_3d = gaussians.positions  # [N, 3]
        
        # 应用位姿变换
        R = camera_pose[:3, :3]
        t = camera_pose[:3, 3]
        positions_cam = (R @ positions_3d.T).T + t
        
        # 投影到图像平面
        K = camera_intrinsics
        positions_2d_homo = (K @ positions_cam.T).T
        positions_2d = positions_2d_homo[:, :2] / (positions_2d_homo[:, 2:3] + 1e-8)
        
        # 2. 光栅化 (简化实现)
        image = self._simplified_rasterization(
            positions_2d,
            gaussians.colors,
            gaussians.opacities,
            gaussians.scales
        )
        
        return image.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    
    def _simplified_rasterization(
        self,
        positions_2d: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        scales: torch.Tensor
    ) -> torch.Tensor:
        """
        内存优化的可微分光栅化 - 确保梯度连接
        """
        device = positions_2d.device
        N = positions_2d.shape[0]
        
        # 优化1: 降低分辨率
        scale_factor = 4
        H_low = self.H // scale_factor
        W_low = self.W // scale_factor
        
        # 优化2: 限制高斯数量（但要保持可微分）
        max_gaussians = 2000
        
        # 筛选屏幕内的高斯
        valid_mask = (
            (positions_2d[:, 0] >= 0) & (positions_2d[:, 0] < self.W) &
            (positions_2d[:, 1] >= 0) & (positions_2d[:, 1] < self.H)
        )
        
        # 如果没有有效高斯，返回零（保持可微分）
        if valid_mask.sum() == 0:
            # 返回需要梯度的零张量
            zero_image = torch.zeros(self.H, self.W, device=device, dtype=torch.float32)
            # 为了保持与输入的连接，加一个非常小的项
            zero_image = zero_image + positions_2d.sum() * 0.0
            return zero_image
        
        # 使用索引选择（保持梯度）
        pos_valid = positions_2d[valid_mask]
        colors_valid = colors[valid_mask]
        opacities_valid = opacities[valid_mask]
        scales_valid = scales[valid_mask]
        
        N_valid = pos_valid.shape[0]
        
        # 如果太多，采样（注意：这里可能断开梯度）
        if N_valid > max_gaussians:
            # 使用 topk 代替 randperm，保持梯度
            # 基于不透明度选择最重要的高斯
            importance = opacities_valid.squeeze(-1)
            _, indices = torch.topk(importance, min(max_gaussians, N_valid))
            
            pos_valid = pos_valid[indices]
            colors_valid = colors_valid[indices]
            opacities_valid = opacities_valid[indices]
            scales_valid = scales_valid[indices]
            N_valid = pos_valid.shape[0]
        
        # 低分辨率像素网格
        y_coords = torch.arange(H_low, device=device, dtype=torch.float32) * scale_factor
        x_coords = torch.arange(W_low, device=device, dtype=torch.float32) * scale_factor
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixel_coords = torch.stack([grid_x, grid_y], dim=-1)
        
        # 扁平化
        pixel_coords_flat = pixel_coords.reshape(-1, 2)  # [H_low*W_low, 2]
        
        # 广播计算距离
        pos_valid_exp = pos_valid.unsqueeze(0)  # [1, N_valid, 2]
        pixel_coords_exp = pixel_coords_flat.unsqueeze(1)  # [H_low*W_low, 1, 2]
        
        distances = torch.norm(pixel_coords_exp - pos_valid_exp, dim=-1)  # [H_low*W_low, N_valid]
        
        # 高斯权重（完全可微分）
        sigma = scales_valid.mean(dim=1).clamp(min=1.0) * scale_factor
        weights = torch.exp(-0.5 * (distances / sigma.unsqueeze(0)) ** 2)
        
        # 应用不透明度
        alpha = opacities_valid.squeeze(-1)
        weights = weights * alpha.unsqueeze(0)
        
        # 归一化
        weights_sum = weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
        weights_normalized = weights / weights_sum
        
        # 颜色混合（矩阵乘法，可微分）
        colors_valid_t = colors_valid.t()  # [3, N_valid]
        image_flat = torch.mm(weights_normalized, colors_valid_t.t())  # [H_low*W_low, 3]
        
        # Reshape
        image_low = image_flat.reshape(H_low, W_low, 3).permute(2, 0, 1)  # [3, H_low, W_low]
        
        # 上采样（F.interpolate 是可微分的）
        image = F.interpolate(
            image_low.unsqueeze(0),
            size=(self.H, self.W),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)  # [3, H, W]
        
        # 转换为灰度
        gray_image = image.mean(dim=0)  # [H, W]
        
        return gray_image


class ReconstructionLoss(nn.Module):
    """
    3D重建损失函数 (公式20-23)
    """
    
    def __init__(
        self, 
        lambda_1=0.8, 
        lambda_2=0.2, 
        lambda_3=0.5, 
        lambda_pose=0.1
    ):
        super(ReconstructionLoss, self).__init__()
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.lambda_3 = lambda_3
        self.lambda_pose = lambda_pose
    
    def ssim_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """SSIM损失 (简化实现)"""
        # 使用MSE作为近似
        mse = F.mse_loss(pred, target)
        return 1.0 - torch.exp(-mse)
    
    def rendering_loss(
        self,
        rendered: torch.Tensor,
        target: torch.Tensor,
        vessel_gating: torch.Tensor,
        confidence_weight: float = 1.0
    ) -> torch.Tensor:
        """
        结构加权渲染损失 (公式21)
        
        L_rend = w_t [λ_1||Î_t^3D - Î_t||_1 + λ_2(1-SSIM) + λ_3||G_t⊙(Î_t^3D - Î_t)||_1]
        
        Args:
            rendered: 渲染图像 [B, 1, H, W]
            target: 目标图像 [B, 1, H, W]
            vessel_gating: 血管门控 [B, 1, H, W]
            confidence_weight: 置信度权重 w_t
        
        Returns:
            loss: 加权渲染损失
        """
        # L1损失
        l1_loss = torch.abs(rendered - target).mean()
        
        # SSIM损失
        ssim_loss = self.ssim_loss(rendered, target)
        
        # 血管区域加权L1损失
        vessel_weighted_loss = torch.abs(vessel_gating * (rendered - target)).mean()
        
        # 组合
        total_loss = (
            self.lambda_1 * l1_loss +
            self.lambda_2 * ssim_loss +
            self.lambda_3 * vessel_weighted_loss
        )
        
        # 应用置信度权重
        weighted_loss = confidence_weight * total_loss
        
        return weighted_loss
    
    def pose_prior_loss(
        self,
        current_poses: torch.Tensor,
        initial_poses: torch.Tensor
    ) -> torch.Tensor:
        """
        位姿先验约束 (公式20)
        
        L_pose-prior = Σ ||log(P_t P_{t,0}^{-1})||_2^2
        
        Args:
            current_poses: 当前位姿 [T, 4, 4]
            initial_poses: 初始位姿 [T, 4, 4]
        
        Returns:
            loss: 位姿偏差损失
        """
        # 简化实现: 直接计算矩阵差异
        pose_diff = current_poses - initial_poses
        loss = torch.sum(pose_diff ** 2)
        
        return loss
    
    def forward(
        self,
        rendered_images: torch.Tensor,
        target_images: torch.Tensor,
        vessel_gating: torch.Tensor,
        confidence_weights: torch.Tensor,
        current_poses: torch.Tensor = None,
        initial_poses: torch.Tensor = None
    ) -> dict:
        """
        总重建损失 (公式23)
        
        L_3D-recon = L_rend + L_aux-rend + λ_pose·L_pose-prior
        
        Returns:
            loss_dict: 各项损失的字典
        """
        # 渲染损失
        batch_size = rendered_images.shape[0]
        rendering_losses = []
        
        for i in range(batch_size):
            loss = self.rendering_loss(
                rendered_images[i:i+1],
                target_images[i:i+1],
                vessel_gating[i:i+1],
                confidence_weights[i].item()
            )
            rendering_losses.append(loss)
        
        loss_rend = torch.stack(rendering_losses).mean()
        
        # 位姿先验损失
        loss_pose = 0.0
        if current_poses is not None and initial_poses is not None:
            loss_pose = self.pose_prior_loss(current_poses, initial_poses)
        
        # 总损失
        total_loss = loss_rend + self.lambda_pose * loss_pose
        
        return {
            'total': total_loss,
            'rendering': loss_rend,
            'pose_prior': loss_pose
        }


if __name__ == "__main__":
    # 测试代码
    device = 'cpu'
    
    # 创建高斯场景
    scene = GaussianScene(num_gaussians=1000, device=device)
    
    # 从点云初始化
    test_points = np.random.randn(500, 3)
    scene.initialize_from_point_cloud(test_points)
    
    # 创建渲染器
    renderer = GaussianRenderer(image_height=512, image_width=512)
    
    # 渲染
    camera_pose = torch.eye(4, device=device)
    camera_intrinsics = torch.tensor([
        [500, 0, 256],
        [0, 500, 256],
        [0, 0, 1]
    ], dtype=torch.float32, device=device)
    
    rendered = renderer.render(scene, camera_pose, camera_intrinsics)
    print(f"Rendered image shape: {rendered.shape}")
    
    # 测试损失
    loss_fn = ReconstructionLoss()
    target = torch.rand(1, 1, 512, 512, device=device)
    gating = torch.rand(1, 1, 512, 512, device=device)
    confidence = torch.tensor([0.8], device=device)
    
    losses = loss_fn(rendered, target, gating, confidence)
    print(f"Losses: {losses}")
