# Jetson AGX Orin 上 PyTorch CUDA 环境配置全记录

> 环境：NVIDIA Jetson AGX Orin | JetPack 6.2 (L4T r36.5) | CUDA 12.6 | Python 3.10

## 前言

在 Jetson 嵌入式设备上配置 PyTorch CUDA 环境，与在 x86 + 独显的 PC 上完全不同。Jetson 使用的是 `nvgpu` 驱动，CUDA 库通过 JetPack 安装在系统层，pip 安装的 NVIDIA 库很容易与系统库冲突。本文记录了从零开始配置的完整过程和踩坑经验。

---

## 1. 使用 uv 管理虚拟环境

[uv](https://github.com/astral-sh/uv) 是一个高性能的 Python 包管理器，比 pip 快 10-100 倍。

```bash
# 安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 创建虚拟环境
uv venv .venv --python 3.10

# 激活
source .venv/bin/activate
```

## 2. 安装 Jetson 专用 PyTorch

Jetson 是 aarch64 架构，PyPI 上的官方 PyTorch wheel 不适用。需要从 NVIDIA 的 Jetson AI Lab 安装预编译版本：

```bash
uv pip install torch @ https://pypi.jetson-ai-lab.io/jp6/cu126/+f/46b/b8b13f844b211/torch-2.11.0-cp310-cp310-linux_aarch64.whl#sha256=46bb8b13f844b2111f6f41abc703d01075a7185e0c587cb002e957ede2b8c8a3
```

安装完成后验证：

```python
import torch
print(torch.__version__)        # 2.11.0
print(torch.cuda.is_available()) # True
```

## 3. 踩坑：libcudss.so.0 缺失

安装后 `import torch` 报错：

```
ImportError: libcudss.so.0: cannot open shared object file: No such file or directory
```

**原因**：`libcudss`（CUDA Direct Sparse Solver）是独立的 CUDA 扩展库，JetPack 默认不安装。

**解决**：通过 pip 安装：

```bash
uv pip install nvidia-cudss-cu12
```

安装后库位于 `.venv/lib/python3.10/site-packages/nvidia/cu12/lib/libcudss.so.0`，需要让动态链接器能找到它。

## 4. 踩坑：pip NVIDIA 库与系统 CUDA 冲突

安装 `nvidia-cudss-cu12` 后，pip 会自动拉取一系列 NVIDIA 库（cublas、cufft、cusolver 等）。这些库是为标准 x86 + 独显环境编译的，与 Jetson 的 CUDA 运行时冲突，导致：

```
RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`
```

**诊断过程**：

```bash
# 检查 pip 安装的 NVIDIA 包
uv pip list | grep -E "^nvidia-|^cuda-"
```

发现存在 CUDA 12.x 和 13.x 的混合包，与系统 CUDA 12.6 冲突。

**解决**：卸载 pip 的 NVIDIA CUDA 包，只保留 `nvidia-cudss-cu12`，其余使用系统库：

```bash
uv pip uninstall nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 \
  nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12 \
  nvidia-nvjitlink-cu12 cuda-toolkit
```

然后在 `.venv/bin/activate` 中设置正确的 `LD_LIBRARY_PATH`：

```bash
LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cu12/lib:/usr/local/cuda-12.6/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

**核心原则**：Jetson 上，CUDA 库用系统自带的，只用 pip 安装系统缺失的库（如 `libcudss`）。

## 5. 踩坑：torchvision 版本不兼容

从 PyPI 安装的 `torchvision 0.26.0` 是给 torch 2.6.0 编译的，与 torch 2.11.0 不兼容：

```
RuntimeError: operator torchvision::nms does not exist
```

**解决**：从 Jetson AI Lab 安装对应版本（该版本是为 torch 2.11.0 编译的）：

```bash
uv pip install --force-reinstall --no-deps \
  torchvision @ https://pypi.jetson-ai-lab.io/jp6/cu126/+f/d11/6f08d3d62417d/torchvision-0.26.0-cp310-cp310-linux_aarch64.whl#sha256=d116f08d3d62417dc36cbf41923e491b8b49b77399575f0878ae391e6e77a159
```

**关键点**：Jetson 上同版本号的 torchvision，PyPI 和 Jetson AI Lab 的编译目标不同，必须从 Jetson AI Lab 安装。

## 6. CUDA 加速验证

配置完成后，实测 Orin 的加速效果：

| 测试项 | CPU | GPU | 加速比 |
|--------|-----|-----|--------|
| 1024×1024 矩阵乘法 | 0.085s | 0.029s | 2.9x |
| 2048×2048 矩阵乘法 | 0.479s | 0.137s | 3.5x |
| 4096×4096 矩阵乘法 | 3.682s | 0.873s | 4.2x |
| CNN (batch=32) | 16.490s | 2.009s | 8.2x |

小矩阵由于 CUDA 启动开销，GPU 反而更慢；矩阵越大、网络越复杂，GPU 加速越明显。

## 7. 设备检测代码

在应用代码中添加设备检测日志：

```python
import torch
from loguru import logger

device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info("Device: {}, CUDA available: {}", device, torch.cuda.is_available())
if device == "cuda":
    logger.info("GPU: {}", torch.cuda.get_device_name(0))
```

---

## 总结：Jetson 上的三条铁律

1. **CUDA 库用系统的**：不要通过 pip 安装 `nvidia-cublas`、`nvidia-cufft` 等，JetPack 已经装好了
2. **Jetson 专用 wheel**：torch、torchvision 必须从 Jetson AI Lab 安装，PyPI 的版本不兼容
3. **LD_LIBRARY_PATH**：只指向系统 CUDA 路径和 pip 安装的缺失库（如 `nvidia-cudss-cu12`）
