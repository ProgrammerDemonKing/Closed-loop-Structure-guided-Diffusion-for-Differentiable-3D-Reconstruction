#!/bin/bash
# 环境安装脚本 - NIR Vein Enhancement Project
# 推荐: Python 3.10.x

echo "=================================="
echo "NIR Vein Project - 环境配置"
echo "=================================="

# 检查Python版本
echo ""
echo "1. 检查Python版本..."
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "当前Python版本: $python_version"

# 提取主版本号和次版本号
major_minor=$(echo $python_version | cut -d. -f1,2)

if [[ "$major_minor" == "3.10" ]]; then
    echo "✓ Python版本完美! (3.10.x)"
elif [[ "$major_minor" == "3.11" ]]; then
    echo "✓ Python版本可用 (3.11.x)"
    echo "  注意: 某些库可能需要更新版本"
elif [[ "$major_minor" == "3.9" ]]; then
    echo "✓ Python版本可用 (3.9.x)"
    echo "  建议: 升级到3.10以获得更好性能"
else
    echo "⚠ 警告: Python版本 $python_version"
    echo "  推荐使用Python 3.10.x"
    read -p "是否继续安装? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 创建虚拟环境
echo ""
echo "2. 创建虚拟环境..."
if [ -d "venv" ]; then
    echo "  虚拟环境已存在"
    read -p "  是否删除并重建? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf venv
        python -m venv venv
        echo "  ✓ 虚拟环境重建完成"
    fi
else
    python -m venv venv
    echo "  ✓ 虚拟环境创建完成"
fi

# 激活虚拟环境
echo ""
echo "3. 激活虚拟环境..."
source venv/bin/activate
echo "  ✓ 虚拟环境已激活"

# 升级pip
echo ""
echo "4. 升级pip..."
pip install --upgrade pip
echo "  ✓ pip已更新"

# 检查CUDA
echo ""
echo "5. 检查CUDA支持..."
if command -v nvidia-smi &> /dev/null; then
    cuda_version=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
    echo "  ✓ 检测到CUDA版本: $cuda_version"
    
    # 根据CUDA版本选择PyTorch
    if [[ "$cuda_version" == 11.8* ]]; then
        echo "  安装CUDA 11.8版本的PyTorch..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    elif [[ "$cuda_version" == 12.* ]]; then
        echo "  安装CUDA 12.1版本的PyTorch..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    else
        echo "  安装默认PyTorch版本..."
        pip install torch torchvision torchaudio
    fi
else
    echo "  ⚠ 未检测到CUDA，安装CPU版本PyTorch"
    pip install torch torchvision torchaudio
fi

# 安装其他依赖
echo ""
echo "6. 安装项目依赖..."
pip install diffusers transformers accelerate safetensors
pip install opencv-python Pillow scikit-image imageio
pip install numpy scipy pyyaml tqdm matplotlib tensorboard

echo ""
echo "7. 验证安装..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
if python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    python -c "import torch; print(f'CUDA版本: {torch.version.cuda}')"
    python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"
fi
python -c "import diffusers; print(f'Diffusers版本: {diffusers.__version__}')"

echo ""
echo "=================================="
echo "✓ 环境配置完成!"
echo "=================================="
echo ""
echo "使用方法:"
echo "1. 激活环境: source venv/bin/activate"
echo "2. 运行测试: python scripts/test_modules.py"
echo "3. 开始训练: python scripts/train.py --mode train"
echo ""
