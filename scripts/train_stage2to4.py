"""
Training Script - Stage 2-4 Only
训练脚本 - 只训练Stage 2-4
跳过Stage 1，直接加载已训练的分割模型
"""

import sys
import os
import argparse
import yaml
import torch

# 添加项目路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.structure_prior import StructurePriorExtractor
from models.diffusion_enhancement import DiffusionEnhancer
from models.trajectory_synthesis import AuxiliaryViewSynthesizer
from models.gaussian_reconstruction import GaussianScene, GaussianRenderer
from data.nir_dataset import NIRVeinDataModule
from training.training_scheduler import TrainingScheduler


class Stage2to4Pipeline:
    """
    Stage 2-4训练流程
    加载预训练的Stage 1模型，只训练Stage 2-4
    """
    
    def __init__(self, config_path, device='cuda'):
        self.device = device
        
        # 加载配置
        print(f"Loading config from: {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        print("\nInitializing models...")
        
        # 1. 结构先验提取器（加载预训练模型）
        print("Loading pretrained segmentation model...")
        self.structure_extractor = StructurePriorExtractor(
            self.config['structure_prior'],
            device=device
        )
        
        # 加载Stage 1检查点
        stage1_checkpoint = self.config.get('logging', {}).get('save_dir', './checkpoints')
        stage1_path = os.path.join(stage1_checkpoint, 'stage1_best.pth')
        
        if os.path.exists(stage1_path):
            checkpoint = torch.load(stage1_path, map_location=device)
            self.structure_extractor.seg_net.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded Stage 1 checkpoint: {stage1_path}")
            print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
        else:
            print(f"⚠ Warning: Stage 1 checkpoint not found at {stage1_path}")
            print("  Will train from scratch if Stage 1 is needed")
        
        # 获取seg_network用于训练
        self.seg_network = self.structure_extractor.seg_net
        
        # 2. 扩散增强器
        print("Initializing Diffusion Enhancer...")
        if device == 'cuda':
            self.diffusion_enhancer = DiffusionEnhancer(
                self.config['diffusion'],
                device=device
            )
            print("✓ Diffusion Enhancer initialized")
        else:
            print("⚠ Diffusion Enhancer skipped (requires CUDA)")
            self.diffusion_enhancer = None
        
        # 3. 轨迹合成器
        print("Initializing Auxiliary View Synthesizer...")
        self.trajectory_synthesizer = AuxiliaryViewSynthesizer(
            self.config['trajectory'],
            device=device
        )
        print("✓ Auxiliary View Synthesizer initialized")
        
        # 4. 3D高斯场景
        print("Initializing 3D Gaussian Splatting...")
        num_gaussians = self.config['gaussian_splatting'].get('num_gaussians', 100000)
        self.gaussian_scene = GaussianScene(
            num_gaussians=num_gaussians,
            device=device
        )
        
        image_size = self.config['preprocessing']['image_size']
        self.gaussian_renderer = GaussianRenderer(
            image_height=image_size[0],
            image_width=image_size[1]
        )
        print("✓ 3D Gaussian Splatting initialized")
        
        # 5. 训练调度器
        self.scheduler = TrainingScheduler(
            self.config['training'],
            device=device
        )
        print("✓ Training Scheduler initialized")
        
        print("\n" + "="*50)
        print("Pipeline initialization completed!")
        print("="*50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='NIR Vein Training - Stage 2-4 Only'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/model_config.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to use'
    )
    
    args = parser.parse_args()
    
    print("="*50)
    print("NIR Vein Training - Stage 2-4 Only")
    print("="*50)
    print(f"Config: {args.config}")
    print(f"Device: {args.device}")
    print("="*50 + "\n")
    
    # 创建pipeline
    pipeline = Stage2to4Pipeline(args.config, device=args.device)
    
    # 创建数据加载器
    print("Creating data loaders...")
    data_module = NIRVeinDataModule(
        root_dir=pipeline.config['dataset']['root_dir'],
        batch_size=pipeline.config['dataset']['batch_size'],
        num_workers=pipeline.config['dataset'].get('num_workers', 0),
        train_ratio=pipeline.config['dataset']['train_ratio'],
        image_size=tuple(pipeline.config['preprocessing']['image_size']),
        return_sequence=False  # Stage 2用单帧
    )
    
    train_loader = data_module.get_train_loader()
    val_loader = data_module.get_test_loader()
    
    print(f"✓ Train loader: {len(train_loader.dataset)} samples")
    print(f"✓ Val loader: {len(val_loader.dataset)} samples")
    print("")
    
    # === 开始训练 Stage 2-4 ===
    
    print("="*50)
    print("Starting training (Stage 2-4 only)...")
    print("="*50 + "\n")
    
    # Stage 2: 扩散增强
    if pipeline.diffusion_enhancer is not None:
        print("\n### Stage 2: Diffusion Enhancement ###")
        stage2_info = pipeline.scheduler.train_stage2_diffusion_enhancement(
            pipeline.diffusion_enhancer,
            pipeline.seg_network,  # 使用已加载的模型
            train_loader
        )
        print(f"Stage 2 completed: {stage2_info}")
    else:
        print("\n### Stage 2: Skipped (no CUDA) ###")
    
    # Stage 3: 3DGS重建
    print("\n### Stage 3: 3D Gaussian Splatting ###")
    
    # 需要序列数据，重新创建data loader
    data_module_seq = NIRVeinDataModule(
        root_dir=pipeline.config['dataset']['root_dir'],
        batch_size=pipeline.config['dataset'].get('batch_size', 16),
        num_workers=pipeline.config['dataset'].get('num_workers', 0),
        train_ratio=pipeline.config['dataset']['train_ratio'],
        image_size=tuple(pipeline.config['preprocessing']['image_size']),
        return_sequence=True  # Stage 3需要序列
    )
    train_loader_seq = data_module_seq.get_train_loader()
    
    stage3_info = pipeline.scheduler.train_stage3_3dgs_reconstruction(
        pipeline.gaussian_scene,
        pipeline.gaussian_renderer,
        pipeline.trajectory_synthesizer,
        train_loader_seq
    )
    print(f"Stage 3 completed: {stage3_info}")
    
    # Stage 4: 联合微调
    print("\n### Stage 4: Joint Fine-tuning ###")
    
    all_modules = {
        'structure_extractor': pipeline.structure_extractor,  # 使用完整的extractor
        'diffusion_enhancer': pipeline.diffusion_enhancer,
        'gaussian_scene': pipeline.gaussian_scene,
        'renderer': pipeline.gaussian_renderer
    }
    
    stage4_info = pipeline.scheduler.train_stage4_joint_finetuning(
        all_modules,
        train_loader_seq,
        val_loader
    )
    print(f"Stage 4 completed: {stage4_info}")
    
    # 完成
    print("\n" + "="*50)
    print("Training completed! (Stage 2-4)")
    print("="*50)
    print("\nAll models saved to:", pipeline.config.get('logging', {}).get('save_dir', './checkpoints'))
    print("\nNext steps:")
    print("1. Check the trained models in the checkpoints directory")
    print("2. Run inference to test the results")
    print("3. Visualize the 3D reconstruction")


if __name__ == "__main__":
    main()
