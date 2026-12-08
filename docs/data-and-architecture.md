# 数据格式与项目结构

## 处理流程

HiHolo 面向传播相位衬度成像的全息区域，主要流程为：

```text
原始探测器数据
  -> 异常值/条纹处理
  -> 暗场与平场校正
  -> 多距离图像配准
  -> CTF 或迭代相位恢复
  -> 多角度相位结果
  -> CT / PIRP 三维重建
```

核心计算由 C++17 和 CUDA 实现，MPI 用于多角度任务分发与并行 HDF5 I/O，Python 通过 pybind11 调用相同的重建核心。

## 目录

| 路径 | 内容 |
| --- | --- |
| `include/` | C++/CUDA 公共声明 |
| `src/` | 传播、约束、求解器、I/O 与图像处理实现 |
| `examples/` | 命令行程序入口和 PIRP 开发示例 |
| `python/bindings/` | pybind11 绑定 |
| `python/examples/` | 可独立运行的演示 |
| `python/tools/` | 数据转换和频率处理工具 |
| `python/tests/` | 研究数据驱动的实验脚本 |
| `tests/` | C++ 数值与预处理实验 |
| `docs/` | 用户文档 |

## 核心模块

- `WaveField`：GPU 上的复波场、相位和振幅表示。
- `Propagator`：Fourier、Chirp 和 ChirpLimited Fresnel 传播核。
- `Projector`：相位、振幅、支撑和测量模约束。
- `ProjectionSolver`：AP、RAAR、HIO、DRAP 和 APWP 迭代。
- `PhaseRetrieval`：CTF、一般迭代、EPI 和批处理接口。
- `IRPSolver`：MPI/CUDA 并行迭代重投影。
- `IOUtils`：HDF5 数据读取、分块写入和 MPI I/O。
- `ImageUtils`：异常值、条纹、PSD、距离标定和图像输出。

## HDF5 数据布局

不同入口使用不同维度约定：

| 场景 | 输入形状 | 输出形状 |
| --- | --- | --- |
| 单角度、多距离 | `(distance, row, col)` | `(row, col)` |
| 单张图像 Python 调用 | `(row, col)` | `(row, col)` |
| 多角度、多距离 | `(angle, distance, row, col)` | `(angle, row, col)` |
| Python 批处理 | `(batch, distance, row, col)` | `(batch, row, col)` |

数据集名称不固定，由命令行参数或 Python/HDF5 调用者指定。仓库中的独立演示默认使用：

```text
data/holo   全息图强度，(distance, row, col)
data/FN     Fresnel number，包含 distance 个值
```

全息图表示强度，重建内部会使用其平方根作为测量振幅。输入值应为有限且非负的浮点数。

多角度程序按第一维切分角度。当前实现要求角度能被 MPI 进程数均分，并要求每个进程的角度数能被批大小整除。

## Fresnel Number

每个测量距离对应一个 Fresnel number。命令行写成一维参数列表：

```text
--fresnel_numbers 1e-4 2e-4 3e-4
```

Python 绑定接收二维列表：

```python
fresnel_numbers = [[1e-4], [2e-4], [3e-4]]
```

列表长度应与 `distance` 维一致。

## 输出

命令行 CTF 和迭代程序将相位写入用户指定的 HDF5 数据集。单角度迭代程序还会在当前目录写出 `phase.png` 和 `amplitude.png`。

Python API 直接返回 NumPy 数组，由调用者决定保存方式。独立 NumPy 演示 `python/examples/holo_demo.py` 输出：

```text
phasedata   float32，相位
amplitude   float32，振幅
```

该演示在读取输入后会先旋转 180 度，再做左右翻转；这是演示数据的既定预处理约定，并非底层 `hiholo` API 自动执行的步骤。

## 算法选择

| 类型 | 算法 | 适用说明 |
| --- | --- | --- |
| 解析 | CTF | 快速频域反演，适合相应近似成立的样品 |
| 迭代 | AP | 基础交替投影 |
| 迭代 | RAAR、HIO、DRAP | 带松弛或反射策略的迭代方法 |
| 联合恢复 | APWP | 同时优化物体与探针，需要探针全息图 |
| 外推 | EPI | 扩展计算视场，需要 padding 与合适支撑 |
| 三维 | PIRP | MPI/CUDA 并行迭代重投影 |

算法参数、约束和 padding 会显著影响显存占用与重建质量。建议先用小图和少量迭代验证数据方向、Fresnel number 顺序及输出符号，再扩大数据规模。

## 当前工程边界

- 默认 CMake 只构建重建程序；距离标定和预处理命令行入口尚未启用。
- `python/tests/` 和多数根级 `python/test_*.py` 更接近研究脚本，不是可移植的自动化测试，部分路径需要人工修改。
- PIRP 示例固定了尺寸、角度数和本地原始数据路径，尚不是通用 CLI。
- 仓库没有正式许可证文件，因此使用与再分发条款尚未明确。
- 构建系统和部分入口仍有已知一致性问题，见[安装说明](installation.md#当前注意事项)。
