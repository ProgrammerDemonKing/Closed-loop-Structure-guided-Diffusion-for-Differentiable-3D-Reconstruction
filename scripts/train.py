"""
Main Training Script
端到端训练流程
"""

import torch
import yaml
import argparse
import sys
import os

# 添加项目路径
sys.path.append('/home/claude/nir_vein_project')

from data.preprocessing import NIRPreprocessor
from models.structure_prior import StructurePriorExtractor, AttentionUNet
from models.diffusion_enhancement import DiffusionEnhancer, EnhancementLoss
from models.trajectory_synthesis import AuxiliaryViewSynthesizer, TrajectoryLoss
from models.gaussian_reconstruction import GaussianScene, GaussianRenderer, ReconstructionLoss
from models.consistency_learning import ConsistencyLearning, UnifiedLoss
from training.training_scheduler import TrainingScheduler


class NIRVeinPipeline:
    """
    完整的NIR静脉增强与3D重建流程
    """
    
    def __init__(self, config_path: str, device='cuda'):
        # 加载配置
        with open(config_path, 'r',encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.device = device
        
        print("Initializing NIR Vein Enhancement and 3D Reconstruction Pipeline...")
        
        # 1. 预处理器
        self.preprocessor = NIRPreprocessor(self.config['preprocessing'])
        print("✓ Preprocessor initialized")
        
        # 2. 结构先验提取器
        self.seg_network = AttentionUNet(
            in_channels=self.config['structure_prior']['seg_network']['in_channels'],
            out_channels=self.config['structure_prior']['seg_network']['out_channels'],
            base_channels=self.config['structure_prior']['seg_network']['base_channels']
        ).to(device)
        
        self.structure_extractor = StructurePriorExtractor(
            self.config['structure_prior'],
            device=device
        )
        self.structure_extractor.seg_net = self.seg_network
        print("✓ Structure Prior Extractor initialized")
        
        # 3. 扩散增强器
        if device == 'cuda':
            self.diffusion_enhancer = DiffusionEnhancer(
                self.config['diffusion'],
                device=device
            )
            print("✓ Diffusion Enhancer initialized")
        else:
            print("⚠ Diffusion Enhancer skipped (requires CUDA)")
            self.diffusion_enhancer = None
        
        # 4. 辅助视角合成器
        self.trajectory_synthesizer = AuxiliaryViewSynthesizer(
            self.config['trajectory'],
            device=device
        )
        print("✓ Trajectory Synthesizer initialized")
        
        # 5. 3DGS重建器
        self.gaussian_scene = GaussianScene(
            num_gaussians=self.config['gaussian_splatting']['num_gaussians'],
            device=device
        )
        
        self.gaussian_renderer = GaussianRenderer(
            image_height=self.config['preprocessing']['image_size'][0],
            image_width=self.config['preprocessing']['image_size'][1]
        )
        print("✓ 3D Gaussian Splatting initialized")
        
        # 6. 损失函数
        self.enhancement_loss = EnhancementLoss(
            lambda_diff=self.config['diffusion']['loss_weights']['lambda_diff'],
            lambda_topo=self.config['diffusion']['loss_weights']['lambda_topo'],
            lambda_bg=self.config['diffusion']['loss_weights']['lambda_bg']
        )
        
        self.reconstruction_loss = ReconstructionLoss(
            lambda_1=self.config['gaussian_splatting']['loss_weights']['lambda_1'],
            lambda_2=self.config['gaussian_splatting']['loss_weights']['lambda_2'],
            lambda_3=self.config['gaussian_splatting']['loss_weights']['lambda_3'],
            lambda_pose=self.config['gaussian_splatting']['loss_weights']['lambda_pose']
        )
        
        self.trajectory_loss = TrajectoryLoss(
            lambda_ssim=self.config['gaussian_splatting']['loss_weights']['lambda_ssim']
        )
        
        self.consistency_learning = ConsistencyLearning(
            self.config['consistency'],
            self.seg_network
        ).to(device)
        
        self.unified_loss = UnifiedLoss(
            self.enhancement_loss,
            self.reconstruction_loss,
            self.consistency_learning
        )
        print("✓ Loss functions initialized")
        
        # 7. 训练调度器
        self.scheduler = TrainingScheduler(
            self.config['training'],
            device=device
        )
        print("✓ Training Scheduler initialized")
        
        print("\n" + "="*50)
        print("Pipeline initialization completed!")
        print("="*50 + "\n")
    
    def train(self, train_loader, val_loader=None):
        """
        完整训练流程
        """
        print("Starting training...")
        
       # Stage 1: 加载预训练模型
        print("\n### Stage 1: Loading Pretrained Model ###")
        import os
        checkpoint_path = './checkpoints/stage1_best.pth'
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.seg_network.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded Stage 1 checkpoint from: {checkpoint_path}")
            print(f"  Trained epochs: {checkpoint.get('epoch', 'unknown')}")
            stage1_info = {'loaded': True, 'epoch': checkpoint.get('epoch', 0)}
        else:
            print(f"⚠ No checkpoint found at {checkpoint_path}")
            print("  Training Stage 1 from scratch...")
            stage1_info = self.scheduler.train_stage1_segmentation(
                self.seg_network,
                train_loader,
                val_loader
    )
        
        # Stage 2: 扩散增强训练 (使用预训练模型)
        print("\n### Stage 2: Diffusion Enhancement ###")
        if self.diffusion_enhancer is not None:
            stage2_info = self.scheduler.train_stage2_diffusion_enhancement(
                self.diffusion_enhancer,
                self.structure_extractor,
                train_loader
            )
        else:
            print("Skipped (no CUDA available)")
        
        # Stage 3: 3DGS重建
        # Stage 3: 3DGS重建
        print("\n### Stage 3: 3D Gaussian Splatting ###")

        # 需要序列数据，重新创建data loader
        from data.nir_dataset import NIRVeinDataModule
        data_module_seq = NIRVeinDataModule(
            root_dir=self.config['dataset']['root_dir'],
            batch_size=self.config['dataset'].get('batch_size', 16),
            num_workers=self.config['dataset'].get('num_workers', 0),
            train_ratio=self.config['dataset']['train_ratio'],
            image_size=tuple(self.config['preprocessing']['image_size']),
            return_sequence=True  # Stage 3需要序列
    )
        train_loader_seq = data_module_seq.get_train_loader()

        stage3_info = self.scheduler.train_stage3_3dgs_reconstruction(
            self.gaussian_scene,
            self.gaussian_renderer,
            self.trajectory_synthesizer,  # 使用轨迹合成器
            train_loader_seq  # 传递DataLoader
    )
        
        # Stage 4: 闭环微调
        print("\n### Stage 4: Joint Fine-tuning ###")
        all_modules = {
            'seg_network': self.seg_network,
            'structure_extractor': self.structure_extractor,
            'diffusion_enhancer': self.diffusion_enhancer, 
            'gaussian_scene': self.gaussian_scene,
            'renderer': self.gaussian_renderer, 
            'consistency': self.consistency_learning
        }
        
        stage4_info = self.scheduler.train_stage4_joint_finetuning(
            all_modules,
            train_loader,
            self.unified_loss
        )
        
        print("\n" + "="*50)
        print("Training completed!")
        print("="*50)
        
        return {
            'stage1': stage1_info,
            'stage3': stage3_info,
            'stage4': stage4_info
        }
    
    def inference(self, video_path: str, output_dir: str):
        """
        推理流程
        
        Args:
            video_path: 输入视频路径
            output_dir: 输出目录
        """
        print(f"Running inference on {video_path}")
        
        # 1. 加载视频并预处理
        from data.preprocessing import load_nir_video
        frames = load_nir_video(video_path)
        
        keyframes, masks, indices, scores = self.preprocessor.select_keyframes(frames)
        print(f"Selected {len(keyframes)} keyframes")
        
        # 2. 结构先验提取
        print("Extracting structure priors...")
        # TODO: 实现批处理
        
        # 3. 扩散增强
        print("Enhancing images...")
        # TODO: 实现增强流程
        
        # 4. 3D重建
        print("Reconstructing 3D structure...")
        # TODO: 实现重建流程
        
        # 5. 保存结果
        os.makedirs(output_dir, exist_ok=True)
        print(f"Results saved to {output_dir}")
        
        return {
            'num_keyframes': len(keyframes),
            'output_dir': output_dir
        }


def main():
    parser = argparse.ArgumentParser(description='NIR Vein Enhancement and 3D Reconstruction')
    parser.add_argument('--config', type=str, 
                       default='/home/claude/nir_vein_project/config/model_config.yaml',
                       help='Path to config file')
    parser.add_argument('--mode', type=str, choices=['train', 'inference'], 
                       default='train',
                       help='Mode: train or inference')
    parser.add_argument('--video', type=str, help='Path to input video (for inference)')
    parser.add_argument('--output', type=str, default='./output', 
                       help='Output directory')
    parser.add_argument('--device', type=str, default='cuda', 
                       choices=['cuda', 'cpu'],
                       help='Device to use')
    
    args = parser.parse_args()
    
    # 检查CUDA可用性
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    # 初始化流程
    pipeline = NIRVeinPipeline(args.config, device=args.device)
    
    if args.mode == 'train':
        # 训练模式
        print("Creating data loaders...")
        from data.nir_dataset import NIRVeinDataModule

        # 创建数据模块
        data_module = NIRVeinDataModule(
            root_dir=pipeline.config['dataset']['root_dir'],
            batch_size=pipeline.config['dataset']['batch_size'],
            num_workers=pipeline.config['dataset'].get('num_workers', 0),
            train_ratio=pipeline.config['dataset']['train_ratio'],
            image_size=tuple(pipeline.config['preprocessing']['image_size']),
            return_sequence=False  # Stage 1用单帧
        )

        train_loader = data_module.get_train_loader()
        val_loader = data_module.get_test_loader()

        print(f"✓ Train loader: {len(train_loader.dataset)} samples")
        print(f"✓ Val loader: {len(val_loader.dataset)} samples")
        print("")

        # 开始训练
        pipeline.train(train_loader, val_loader)

    elif args.mode == 'inference':
        # 推理模式
        if args.video is None:
            print("Error: --video is required for inference mode")
            return

        pipeline.inference(args.video, args.output)


if __name__ == "__main__":
    main()