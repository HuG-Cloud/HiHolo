# HiHolo

HiHolo 是面向 X 射线传播相位衬度成像（PBI）全息区域的高性能重建框架。项目使用 C++17、CUDA 和 MPI，提供 CTF、AP、RAAR、HIO、DRAP、APWP、EPI 及并行 IRP 等算法，并通过命令行和 Python 接口处理单角度或多角度 HDF5 数据。

> 项目首次构建前请先查看[安装说明中的当前注意事项](docs/installation.md#当前注意事项)。

## 功能

- CUDA 加速的 Fresnel 传播与相位恢复
- CTF 解析重建及多种迭代投影算法
- APWP 物体/探针联合恢复与 EPI 视场外推
- MPI 多 GPU、多角度批处理
- HDF5 分块读写和 Python/NumPy 绑定
- 异常值、条纹、PSD 与距离标定辅助工具

## 快速开始

### 构建

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DARGPARSE_DIR=/path/to/argparse
cmake --build build -j"$(nproc)"
```

构建 Python 扩展：

```bash
python3 -m pip install pybind11 numpy
./python/build.sh
```

依赖安装和已知构建限制见[安装与构建](docs/installation.md)。

### 命令行示例

```bash
./build/holo_recons_ctf \
  --input_files input.h5 data/holo \
  --output_files output.h5 phasedata \
  --fresnel_numbers 1e-4 2e-4 3e-4
```

完整的单角度、多角度和迭代参数见[命令行使用](docs/cli.md)。

### Python 示例

```python
import hiholo
import numpy as np

holograms = np.asarray(holograms, dtype=np.float32)
phase = hiholo.reconstruct_ctf(
    holograms,
    [[1e-4], [2e-4], [3e-4]],
)
```

接口、返回值和批处理示例见[Python API 与示例](docs/python-api.md)。

无 CUDA 环境可运行独立 NumPy AP 演示：

```bash
python3 python/examples/holo_demo.py
```

## 数据约定

- 单角度输入：`(distance, row, column)`
- 多角度输入：`(angle, distance, row, column)`
- Python 批处理：`(batch, distance, row, column)`
- 每个传播距离对应一个 Fresnel number

详细格式、处理流程和模块说明见[数据格式与项目结构](docs/data-and-architecture.md)。

## 项目结构

```text
include/          C++/CUDA 头文件
src/              核心计算与 I/O
examples/         命令行入口
python/bindings/  Python 绑定
python/examples/  独立演示
python/tools/     数据处理工具
tests/            C++ 实验与测试
docs/             用户文档
```

## 文档

- [安装与构建](docs/installation.md)
- [命令行使用](docs/cli.md)
- [Python API 与示例](docs/python-api.md)
- [数据格式与项目结构](docs/data-and-architecture.md)

## 项目地址

- 主页：https://github.com/HuG-Cloud/HiHolo
- 技术联系：jrhu@ihep.ac.cn

仓库当前未包含许可证文件；使用或分发前请先确认授权条款。
