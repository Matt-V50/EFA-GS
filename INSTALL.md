# ============================================
# EFA-GS 安装脚本 (CUDA 12.1 + Python 3.10)
# 项目: https://github.com/jcwang-gh/EFA-GS
# ============================================

# 克隆仓库
git clone https://github.com/jcwang-gh/EFA-GS.git --recursive
cd EFA-GS

# ============================================
# EFA-GS (3DGS版本)
# ============================================
cd 3DGS

conda create -y -n EFA-3DGS python=3.10
conda activate EFA-3DGS

# PyTorch + CUDA 12.1
conda install pytorch==2.4.1 torchvision torchaudio pytorch-cuda==12.1 -c pytorch -c nvidia --yes
conda install cuda-toolkit -c nvidia/label/cuda-12.1.0 --yes

# 解决 undefined symbol: iJIT_NotifyEvent
conda install mkl==2023.1.0 mkl-include -c conda-forge --yes

# 解决 cannot find -lcudart
conda install cuda-cudart==12.1.55 -c nvidia/label/cuda-12.1.0 --yes

# 安装依赖
pip install plyfile \
    tqdm \
    matplotlib \
    opencv-python \
    lpips \
    pillow \
    open3d==0.18.0

# 安装 submodules
CUDA_HOME=$CONDA_PREFIX pip install --no-build-isolation \
    3DGS/submodules/diff-gaussian-rasterization/ \
    3DGS/submodules/simple-knn/

cd ..

# ============================================
# EFA-GS (Mip-Splatting版本)
# ============================================
cd Mip-Splatting

conda create -y -n EFA-Mip python=3.10.12
conda activate EFA-Mip

# PyTorch + CUDA 12.1
conda install pytorch==2.4.1 torchvision torchaudio pytorch-cuda==12.1 -c pytorch -c nvidia --yes
conda install cuda-toolkit -c nvidia/label/cuda-12.1.0 --yes

# 解决 undefined symbol: iJIT_NotifyEvent
conda install mkl==2023.1.0 mkl-include -c conda-forge --yes

# 解决 cannot find -lcudart
conda install cuda-cudart==12.1.55 -c nvidia/label/cuda-12.1.0 --yes

# 安装依赖
pip install plyfile \
    tqdm \
    matplotlib \
    opencv-python \
    lpips \
    open3d==0.18.0 \
    pillow

# 安装 submodules
# --no-build-isolation for pip version >= 25.3/
# pip version 24.2 works fine without this flag.
CUDA_HOME=$CONDA_PREFIX pip install --no-build-isolation \
    Mip-Splatting/submodules/diff-gaussian-rasterization/ \
    Mip-Splatting/submodules/simple-knn/

cd ..

# ============================================
# 数据集符号链接
# ============================================
<!-- ln -s /absolute/path/to/data ./3DGS/data
ln -s /absolute/path/to/data ./Mip-Splatting/data -->

!image_root = f"/home/matt/civss/Matt/Dataset/Rogers/Tower_0529/"
!python train.py -s {image_root} --images images_8 --resolution 1