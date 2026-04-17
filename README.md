# DiffVein3D: Closed-Loop Structure-Guided Diffusion Enhancement and Differentiable 3D Reconstruction for NIR Vein Imaging

[![arXiv](https://img.shields.io/badge/arXiv-2024.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Official PyTorch implementation** | A unified framework that jointly optimizes structure-guided diffusion enhancement and 3D Gaussian Splatting reconstruction for low-contrast NIR vein imaging through 2D-3D-Seg closed-loop consistency learning.

## 📋 Overview

Near-infrared (NIR) vein imaging is crucial for venipuncture navigation and vascular assessment, but faces challenges including low contrast, weak texture, strong scattering noise, and uneven illumination. Our DiffVein3D framework addresses these issues through:

- **🔄 Closed-Loop Optimization**: 2D-3D-Seg consistency learning ensures enhanced images are both visually clear and geometrically reconstructible
- **🎯 Structure-Guided Enhancement**: ControlNet injects vessel probability maps and skeleton priors into diffusion models for anatomy-preserving enhancement
- **📸 Auxiliary View Synthesis**: TrajectoryCrafter generates local pose-neighboring views to compensate for limited viewpoint variation
- **🎨 Explicit 3D Modeling**: 3D Gaussian Splatting with structure-weighted rendering focuses on vessel regions

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/ProgrammerDemonKing/Closed-loop-Structure-guided-Diffusion-for-Differentiable-3D-Reconstruction.git
cd Closed-loop-Structure-guided-Diffusion-for-Differentiable-3D-Reconstruction

# Create conda environment
conda create -n diffvein3d python=3.9
conda activate diffvein3d

# Install dependencies
pip install -r requirements.txt

# Install 3D Gaussian Splatting dependencies
pip install git+https://github.com/graphdeco-inria/diff-gaussian-rasterization
pip install git+https://github.com/graphdeco-inria/simple-knn
```

## 📦 Pre-trained Models

Due to GitHub's file size limitations, pre-trained model weights are not included in this repository.

### Download Checkpoints

**Baidu Netdisk** (百度网盘)
- [下载所有模型文件 (Download All Checkpoints)](https://pan.baidu.com/s/1Ci97nZs8xGMuu92aCtTJLw) 
- 提取码 (Extraction Code): `bufi`
- 文件大小 (File Size): ~1.2 GB

<!--
**Google Drive** (Coming soon)
- Link will be added soon

**Hugging Face** (Coming soon)
- Model Hub will be available soon
-->

### Model Files Structure

After downloading, place the checkpoints in the following structure:

```
checkpoints/
├── stage1_best.pth                    # Stage 1: Structure prior network (359.50 MB)
└── stage3_3dgs/
    ├── stage3_best.pth               # Best 3DGS model
    ├── stage3_iter_1000.pth          # Checkpoint at 1k iterations
    ├── stage3_iter_2000.pth          # Checkpoint at 2k iterations
    ├── stage3_iter_3000.pth          # Checkpoint at 3k iterations
    ├── stage3_iter_4000.pth          # Checkpoint at 4k iterations
    ├── stage3_iter_5000.pth          # Checkpoint at 5k iterations
    ├── stage3_iter_6000.pth          # Checkpoint at 6k iterations
    └── stage3_iter_7000.pth          # Checkpoint at 7k iterations
```

## 🎯 Quick Start

### Enhancement Only

```bash
python enhance.py --input data/nir_video.mp4 --output results/enhanced/
```

### Full Pipeline (Enhancement + 3D Reconstruction)

```bash
python run.py --input data/nir_video.mp4 --output results/ --mode full
```

### Training from Scratch

```bash
# Stage 1: Structure prior network
python scripts/train.py --stage 1 --config config/model_config.yaml

# Stage 2-4: Joint optimization
python scripts/train_stage2to4.py --config config/model_config.yaml
```

## 📊 Results

### Quantitative Results

| Method | PSNR↑ | SSIM↑ | Dice↑ | Skeleton Continuity↑ | 3D PSNR↑ | ATE↓ |
|--------|-------|-------|-------|---------------------|----------|------|
| CLAHE | XX.XX | 0.XXX | 0.XXX | 0.XXX | XX.XX | X.XXX |
| Retinex | XX.XX | 0.XXX | 0.XXX | 0.XXX | XX.XX | X.XXX |
| U-Net | XX.XX | 0.XXX | 0.XXX | 0.XXX | XX.XX | X.XXX |
| **Ours** | **XX.XX** | **0.XXX** | **0.XXX** | **0.XXX** | **XX.XX** | **X.XXX** |

### Qualitative Results

*Coming soon - visualization examples will be added here*

## 📖 Citation

If you find this work useful for your research, please cite:

```bibtex
@article{li2024diffvein3d,
  title={DiffVein3D: Closed-Loop Structure-Guided Diffusion Enhancement and Differentiable 3D Reconstruction for NIR Vein Imaging},
  author={Haitao Huang, Xiaojun Guo},
  journal={IEEE Transactions on Medical Imaging},
  year={2026}
}
```

## 📄 License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

## 🙏 Acknowledgements

This work builds upon:
- [Stable Diffusion](https://github.com/Stability-AI/stablediffusion)
- [ControlNet](https://github.com/lllyasviel/ControlNet)
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [TrajectoryCrafter](https://github.com/trajectory-crafter)

## 📧 Contact

- **Author**: Haitao Huang
- **Email**: 3081667968@qq.com
- **GitHub**: [@ProgrammerDemonKing](https://github.com/ProgrammerDemonKing)

---

⭐ If you find this project helpful, please consider giving it a star!
