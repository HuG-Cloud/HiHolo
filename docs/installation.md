# 安装与构建

本文说明 HiHolo 的 C++/CUDA 命令行程序和 Python 扩展如何构建。项目仍在开发中，建议先阅读文末的“当前注意事项”。

## 环境要求

核心构建要求：

- Linux
- CMake 3.20 或更高版本
- 支持 C++17 的编译器
- NVIDIA CUDA Toolkit
- OpenCV（`core`、`imgproc`、`highgui`、`imgcodecs`）
- MPI
- HDF5
- GSL
- [p-ranav/argparse](https://github.com/p-ranav/argparse)（构建命令行程序时需要）

Python 扩展还需要：

- Python 3.6 或更高版本
- Python 开发头文件
- pybind11
- NumPy

辅助脚本通常还会使用 `h5py`、`matplotlib`、`Pillow`；图像配准需要 `SimpleITK`，MAT 文件转换需要 `scipy`。

## Ubuntu/Debian

下面的命令安装可由系统包管理器提供的依赖。CUDA 请根据 NVIDIA 驱动和 GPU 型号单独安装。

```bash
sudo apt update
sudo apt install \
  build-essential cmake \
  libopencv-dev libhdf5-dev libgsl-dev \
  libopenmpi-dev openmpi-bin \
  python3-dev python3-pip

python3 -m pip install pybind11 numpy h5py matplotlib Pillow
```

需要辅助功能时再安装：

```bash
python3 -m pip install SimpleITK scipy
```

命令行程序使用头文件版 `argparse`。克隆后将其根目录传给 CMake：

```bash
git clone https://github.com/p-ranav/argparse.git /path/to/argparse
```

## 构建命令行程序

在项目根目录执行：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DARGPARSE_DIR=/path/to/argparse
cmake --build build -j"$(nproc)"
```

配置完成后，目标程序位于 `build/`：

- `holo_recons_interval`
- `holo_recons_ctf`
- `holo_recons_ctf_angles`
- `holo_recons_ite_angles`
- `holo_recons_pirp`

`Makefile` 含有本地绝对路径和旧文件名，仅保留作历史参考；新环境应使用 CMake。

## 构建 Python 扩展

推荐使用项目脚本：

```bash
python3 -m pip install pybind11 numpy
chmod +x python/build.sh
./python/build.sh
```

脚本会在 `python/build/` 中编译，并把生成的 `hiholo*.so` 复制到 `python/`。验证时需让 Python 能找到该目录：

```bash
PYTHONPATH="$PWD/python" python3 -c "import hiholo; print(hiholo.__doc__)"
```

清理 Python 构建产物：

```bash
./python/build.sh clean
```

## 无 CUDA 的演示

`python/examples/holo_demo.py` 是独立的 NumPy AP 重建示例，不依赖 `hiholo` 扩展或 CUDA。修改脚本顶部的数据路径和参数后运行：

```bash
python3 -m pip install numpy h5py matplotlib
python3 python/examples/holo_demo.py
```

输入 HDF5 默认使用 `data/holo` 和 `data/FN`，输出仅包含 `phasedata` 与 `amplitude`。

## 当前注意事项

- 根 CMake 使用 CMake 的旧式 `FindCUDA` 接口，实际可用的 CUDA/CMake 组合可能比声明的最低版本更窄。
- `python/CMakeLists.txt` 固定了 CUDA 架构 `70;75;80;86`；其他 GPU 可能需要调整 `CUDA_ARCHITECTURES`。
- `holo_recons_interval` 当前调用 `reconstruct_iter` 时与头文件签名不一致，完整构建可能在该目标处失败。
- `holo_recons_pirp` 的示例数据路径写死在源码中，运行前必须修改 `examples/recons_pirp.cpp`。
- 多角度工具依赖并行 HDF5 语义；发行版提供的串行 HDF5 可能无法满足运行需求。

遇到配置问题时，先记录 `cmake --version`、`nvcc --version`、GPU 型号及 CMake 的完整错误信息。
