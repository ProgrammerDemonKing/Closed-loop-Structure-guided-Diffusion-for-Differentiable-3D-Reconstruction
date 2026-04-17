@echo off
REM 环境安装脚本 - NIR Vein Enhancement Project (Windows)
REM 推荐: Python 3.10.x

echo ==================================
echo NIR Vein Project - 环境配置
echo ==================================
echo.

REM 检查Python版本
echo 1. 检查Python版本...
python --version
if errorlevel 1 (
    echo ✗ Python未安装或不在PATH中
    echo 请从 https://www.python.org/downloads/ 下载Python 3.10.x
    pause
    exit /b 1
)

echo ✓ Python已安装
echo.

REM 创建虚拟环境
echo 2. 创建虚拟环境...
if exist venv (
    echo   虚拟环境已存在
    set /p choice="  是否删除并重建? (y/n): "
    if /i "%choice%"=="y" (
        rmdir /s /q venv
        python -m venv venv
        echo   ✓ 虚拟环境重建完成
    )
) else (
    python -m venv venv
    echo   ✓ 虚拟环境创建完成
)
echo.

REM 激活虚拟环境
echo 3. 激活虚拟环境...
call venv\Scripts\activate.bat
echo   ✓ 虚拟环境已激活
echo.

REM 升级pip
echo 4. 升级pip...
python -m pip install --upgrade pip
echo   ✓ pip已更新
echo.

REM 检查CUDA
echo 5. 检查CUDA支持...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo   ⚠ 未检测到NVIDIA GPU，安装CPU版本PyTorch
    pip install torch torchvision torchaudio
) else (
    echo   ✓ 检测到NVIDIA GPU
    echo   请选择CUDA版本:
    echo   1. CUDA 11.8 (推荐)
    echo   2. CUDA 12.1
    echo   3. CPU版本
    set /p cuda_choice="  选择 (1/2/3): "
    
    if "%cuda_choice%"=="1" (
        echo   安装CUDA 11.8版本的PyTorch...
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    ) else if "%cuda_choice%"=="2" (
        echo   安装CUDA 12.1版本的PyTorch...
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    ) else (
        echo   安装CPU版本PyTorch...
        pip install torch torchvision torchaudio
    )
)
echo.

REM 安装其他依赖
echo 6. 安装项目依赖...
pip install diffusers transformers accelerate safetensors
pip install opencv-python Pillow scikit-image imageio
pip install numpy scipy pyyaml tqdm matplotlib tensorboard
echo.

REM 验证安装
echo 7. 验证安装...
python -c "import torch; print('PyTorch版本:', torch.__version__)"
python -c "import torch; print('CUDA可用:', torch.cuda.is_available())"
python -c "import torch; torch.cuda.is_available() and print('CUDA版本:', torch.version.cuda)" 2>nul
python -c "import torch; torch.cuda.is_available() and print('GPU数量:', torch.cuda.device_count())" 2>nul
python -c "import diffusers; print('Diffusers版本:', diffusers.__version__)"
echo.

echo ==================================
echo ✓ 环境配置完成!
echo ==================================
echo.
echo 使用方法:
echo 1. 激活环境: venv\Scripts\activate.bat
echo 2. 运行测试: python scripts\test_modules.py
echo 3. 开始训练: python scripts\train.py --mode train
echo.
pause
