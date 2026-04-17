"""
TrajectoryCrafter-Driven Auxiliary View Synthesis Module
实现公式(14-15): 轨迹控制辅助视角合成
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.spatial.transform import Rotation as R


class PoseSampler:
    """
    局部位姿采样器
    在真实位姿的球面邻域内采样辅助位姿
    """
    
    def __init__(self, num_aux_views=8, sampling_radius=15.0):
        """
        Args:
            num_aux_views: 辅助视角数量 (N_aux)
            sampling_radius: 采样半径 (度数, ±15°)
        """
        self.num_aux_views = num_aux_views
        self.sampling_radius = np.deg2rad(sampling_radius)
    
    def sample_auxiliary_poses(self, base_pose: np.ndarray) -> np.ndarray:
        """
        在基准位姿周围采样辅助位姿
        
        Args:
            base_pose: 基准位姿矩阵 [4, 4] (相机外参)
        
        Returns:
            aux_poses: 辅助位姿列表 [N_aux, 4, 4]
        """
        base_R = base_pose[:3, :3]
        base_t = base_pose[:3, 3]
        
        aux_poses = []
        
        for _ in range(self.num_aux_views):
            # 在球面上随机采样扰动角度
            theta = np.random.uniform(-self.sampling_radius, self.sampling_radius)
            phi = np.random.uniform(-self.sampling_radius, self.sampling_radius)
            psi = np.random.uniform(-self.sampling_radius, self.sampling_radius)
            
            # 构造旋转扰动
            delta_R = R.from_euler('xyz', [theta, phi, psi]).as_matrix()
            
            # 应用扰动
            new_R = base_R @ delta_R
            
            # 平移也加小扰动
            delta_t = np.random.uniform(-0.05, 0.05, 3)
            new_t = base_t + delta_t
            
            # 构造新位姿
            new_pose = np.eye(4)
            new_pose[:3, :3] = new_R
            new_pose[:3, 3] = new_t
            
            aux_poses.append(new_pose)
        
        return np.stack(aux_poses, axis=0)
    
    def compute_pose_distance(self, pose1: np.ndarray, pose2: np.ndarray) -> float:
        """
        计算位姿之间的测地距离 (公式15中的d(P_q, P_t))
        
        Args:
            pose1, pose2: 位姿矩阵 [4, 4]
        
        Returns:
            distance: 测地距离
        """
        # 旋转距离
        R1 = pose1[:3, :3]
        R2 = pose2[:3, :3]
        R_diff = R1.T @ R2
        
        # 旋转角度
        trace = np.trace(R_diff)
        angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
        
        # 平移距离
        t1 = pose1[:3, 3]
        t2 = pose2[:3, 3]
        t_distance = np.linalg.norm(t1 - t2)
        
        # 加权组合
        total_distance = angle + 0.5 * t_distance
        
        return total_distance


class AuxiliaryViewSynthesizer:
    """
    辅助视角合成器
    实现公式(14-15)
    """
    
    def __init__(self, config: dict, device='cuda'):
        self.config = config
        self.device = device
        self.num_aux_views = config['num_auxiliary_views']
        self.eta = config['eta']
        
        self.pose_sampler = PoseSampler(
            num_aux_views=self.num_aux_views,
            sampling_radius=config['pose_sampling_radius']
        )
    
    def generate_auxiliary_view(
        self,
        source_image: torch.Tensor,
        source_pose: np.ndarray,
        target_pose: np.ndarray,
        geo_condition: torch.Tensor = None
    ) -> torch.Tensor:
        """
        生成单个辅助视角 (公式14)
        
        Ĩ_q = f_traj(Î_t, P_t, P_q, R_q^geo)
        
        Args:
            source_image: 源增强图像 [1, 1, H, W]
            source_pose: 源位姿 [4, 4]
            target_pose: 目标位姿 [4, 4]
            geo_condition: 几何条件 (可选)
        
        Returns:
            aux_view: 辅助视角图像 [1, 1, H, W]
        
        Note: 这里使用简化实现,实际需要集成TrajectoryCrafter模型
        """
        # TODO: 集成实际的TrajectoryCrafter模型
        # 当前使用几何变换作为占位符
        
        # 计算相对位姿变换
        relative_pose = np.linalg.inv(source_pose) @ target_pose
        
        # 简化的视角变换 (实际应使用TrajectoryCrafter)
        aux_view = self._apply_geometric_transform(source_image, relative_pose)
        
        return aux_view
    
    def _apply_geometric_transform(
        self, 
        image: torch.Tensor, 
        transform: np.ndarray
    ) -> torch.Tensor:
        """
        应用几何变换 (简化实现,作为占位符)
        
        实际应替换为TrajectoryCrafter的生成过程
        """
        # 提取旋转矩阵
        R_mat = transform[:3, :3]
        
        # 转换为仿射矩阵 (2D近似)
        # 这里简化为旋转角度
        from scipy.spatial.transform import Rotation as Rot
        euler = Rot.from_matrix(R_mat).as_euler('xyz')
        angle = euler[2]  # 绕z轴旋转
        
        # 构造2D旋转矩阵
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        affine_matrix = torch.tensor([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0]
        ], dtype=torch.float32, device=image.device).unsqueeze(0)  # 添加 device=image.device
        
        # 应用仿射变换
        grid = F.affine_grid(affine_matrix, image.size(), align_corners=False)
        transformed = F.grid_sample(image, grid, align_corners=False)
        
        return transformed
    
    def compute_auxiliary_view_weight(
        self,
        target_pose: np.ndarray,
        source_pose: np.ndarray,
        confidence: float = 1.0
    ) -> float:
        """
        计算辅助视角权重 (公式15)
        
        λ_q = exp(-η·d(P_q, P_t)) · c_q
        
        Args:
            target_pose: 目标辅助位姿 [4, 4]
            source_pose: 源真实位姿 [4, 4]
            confidence: 置信度因子 c_q
        
        Returns:
            weight: 辅助视角权重
        """
        # 计算位姿距离
        distance = self.pose_sampler.compute_pose_distance(target_pose, source_pose)
        
        # 指数衰减权重
        weight = np.exp(-self.eta * distance) * confidence
        
        return weight
    
    def synthesize_auxiliary_views(
        self,
        source_image: torch.Tensor,
        source_pose: np.ndarray,
        structure_confidence: float = 1.0
    ) -> dict:
        """
        合成完整的辅助视角集
        
        Args:
            source_image: 源增强图像 [1, 1, H, W]
            source_pose: 源位姿 [4, 4]
            structure_confidence: 结构置信度
        
        Returns:
            aux_dict: {
                'images': 辅助图像列表 [N_aux, 1, H, W]
                'poses': 辅助位姿列表 [N_aux, 4, 4]
                'weights': 权重列表 [N_aux]
            }
        """
        # 采样辅助位姿
        aux_poses = self.pose_sampler.sample_auxiliary_poses(source_pose)
        
        aux_images = []
        aux_weights = []
        
        for aux_pose in aux_poses:
            # 生成辅助视角
            aux_image = self.generate_auxiliary_view(
                source_image, 
                source_pose, 
                aux_pose
            )
            
            # 计算权重
            weight = self.compute_auxiliary_view_weight(
                aux_pose, 
                source_pose, 
                structure_confidence
            )
            
            aux_images.append(aux_image)
            aux_weights.append(weight)
        
        aux_images = torch.cat(aux_images, dim=0)
        aux_weights = np.array(aux_weights)
        
        return {
            'images': aux_images,
            'poses': aux_poses,
            'weights': torch.from_numpy(aux_weights).float().to(self.device)
        }


class TrajectoryLoss(nn.Module):
    """
    辅助视角渲染损失 (公式22)
    """
    
    def __init__(self, lambda_ssim=0.2):
        super(TrajectoryLoss, self).__init__()
        self.lambda_ssim = lambda_ssim
    
    def ssim_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        SSIM损失 (简化实现)
        
        实际应使用完整的SSIM
        """
        # 简化为MSE的近似
        mse = F.mse_loss(pred, target)
        ssim = 1.0 - torch.exp(-mse)
        
        return ssim
    
    def forward(
        self,
        rendered_views: torch.Tensor,
        target_views: torch.Tensor,
        weights: torch.Tensor
    ) -> torch.Tensor:
        """
        辅助视角监督损失 (公式22)
        
        L_aux-rend = Σ λ_q [||R(G,P_q) - Ĩ_q||_1 + λ_ssim(1 - SSIM(...))]
        
        Args:
            rendered_views: 渲染的辅助视角 [N_aux, 1, H, W]
            target_views: 目标辅助视角 [N_aux, 1, H, W]
            weights: 权重 [N_aux]
        
        Returns:
            loss: 加权损失
        """
        # L1损失
        l1_loss = torch.abs(rendered_views - target_views).mean(dim=[1, 2, 3])
        
        # SSIM损失
        ssim_loss = torch.stack([
            self.ssim_loss(rendered_views[i:i+1], target_views[i:i+1])
            for i in range(rendered_views.shape[0])
        ])
        
        # 加权组合
        weighted_loss = weights * (l1_loss + self.lambda_ssim * ssim_loss)
        
        total_loss = weighted_loss.sum() / (weights.sum() + 1e-8)
        
        return total_loss


if __name__ == "__main__":
    # 测试代码
    import yaml
    
    with open("/home/claude/nir_vein_project/config/model_config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    synthesizer = AuxiliaryViewSynthesizer(config['trajectory'], device='cpu')
    
    # 测试数据
    source_image = torch.rand(1, 1, 512, 512)
    source_pose = np.eye(4)
    
    # 生成辅助视角
    aux_data = synthesizer.synthesize_auxiliary_views(
        source_image, 
        source_pose, 
        structure_confidence=0.8
    )
    
    print(f"Auxiliary images shape: {aux_data['images'].shape}")
    print(f"Auxiliary poses shape: {aux_data['poses'].shape}")
    print(f"Weights: {aux_data['weights']}")
    
    # 测试损失
    loss_fn = TrajectoryLoss()
    rendered = torch.rand(8, 1, 512, 512)
    target = torch.rand(8, 1, 512, 512)
    
    loss = loss_fn(rendered, target, aux_data['weights'])
    print(f"Trajectory loss: {loss.item()}")
