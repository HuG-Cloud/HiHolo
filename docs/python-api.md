# Python API 与示例

Python 扩展模块名为 `hiholo`。构建方式见[安装说明](installation.md#构建-python-扩展)。

```python
import hiholo
import numpy as np
```

## 枚举

```python
hiholo.Algorithm.AP
hiholo.Algorithm.RAAR
hiholo.Algorithm.HIO
hiholo.Algorithm.DRAP
hiholo.Algorithm.APWP
hiholo.Algorithm.EPI
hiholo.Algorithm.CTF  # 便于上层代码选择，值为 100

hiholo.PaddingType.Constant
hiholo.PaddingType.Replicate
hiholo.PaddingType.Fadeout

hiholo.ProjectionType.Averaged
hiholo.ProjectionType.Sequential
hiholo.ProjectionType.Cyclic

hiholo.PropKernelType.Fourier
hiholo.PropKernelType.Chirp
hiholo.PropKernelType.ChirpLimited
```

重建输入使用连续的 `float32` NumPy 数组。单组全息图形状为 `(row, col)` 或 `(distance, row, col)`；批处理形状为 `(batch, distance, row, col)`。`fresnelNumbers` 使用 `[[f1], [f2], ...]`。

## CTF 重建

```python
holograms = np.asarray(holograms, dtype=np.float32)
fresnel_numbers = [[1.0e-4], [2.0e-4], [3.0e-4]]

phase = hiholo.reconstruct_ctf(
    holograms=holograms,
    fresnelNumbers=fresnel_numbers,
    lowFreqLim=1.0e-3,
    highFreqLim=1.0e-1,
    betaDeltaRatio=0.1,
    padSize=[50, 50],
    padType=hiholo.PaddingType.Replicate,
    padValue=0.0,
)
```

返回值是形状为 `(row, col)` 的 `float32` 相位数组。

## 迭代重建

```python
result = hiholo.reconstruct_iter(
    holograms=holograms,
    fresnelNumbers=fresnel_numbers,
    iterations=200,
    initialPhase=np.array([], dtype=np.float32),
    initialAmplitude=np.array([], dtype=np.float32),
    algorithm=hiholo.Algorithm.AP,
    algoParameters=[],
    minPhase=-1.0e10,
    maxPhase=1.0e10,
    minAmplitude=0.0,
    maxAmplitude=1.0e10,
    support=[],
    outsideValue=0.0,
    padSize=[50, 50],
    padType=hiholo.PaddingType.Replicate,
    padValue=0.0,
    projectionType=hiholo.ProjectionType.Averaged,
    kernelType=hiholo.PropKernelType.Fourier,
    holoProbes=np.array([], dtype=np.float32),
    initProbePhase=np.array([], dtype=np.float32),
    calcError=False,
)

phase = result[0]
amplitude = result[1]
```

当前实现始终返回至少三个二维数组：

```text
[phase, amplitude, probe_phase_slot]
```

第三项仅在 APWP 中是有效的探针相位，其他算法不应使用该占位数组。`calcError=True` 时，再追加 step error 和 magnitude-projection error，即误差位于 `result[3]` 和 `result[4]`。

RAAR 常用 `algoParameters=[0.75, 0.99, 20]`，HIO/DRAP 常用 `[0.7]`。APWP 需要在 `holoProbes` 中提供探针全息图。

## EPI 重建

EPI 使用单独接口，并强制要求非空 `padSize` 和 `support`。返回相位和振幅的尺寸为：

```text
(row + 2 * pad_row, col + 2 * pad_col)
```

```python
result = hiholo.reconstruct_epi(
    holograms=holograms,
    fresnelNumbers=fresnel_numbers,
    iterations=200,
    initialPhase=np.array([], dtype=np.float32),
    initialAmplitude=np.array([], dtype=np.float32),
    minPhase=-1.0e10,
    maxPhase=1.0e10,
    minAmplitude=0.0,
    maxAmplitude=1.0e10,
    support=[600, 600],
    outsideValue=1.0,
    padSize=[100, 100],
    projectionType=hiholo.ProjectionType.Averaged,
    kernelType=hiholo.PropKernelType.Fourier,
    calcError=False,
)
```

## 批处理

CTF 批处理：

```python
reconstructor = hiholo.CTFReconstructor(
    batchSize=8,
    images=3,
    imSize=[2048, 2048],
    fresnelNumbers=fresnel_numbers,
    lowFreqLim=1.0e-3,
    highFreqLim=1.0e-1,
    ratio=0.1,
    padSize=[50, 50],
)

phase_batch = reconstructor.reconsBatch(hologram_batch)
```

迭代批处理：

```python
reconstructor = hiholo.Reconstructor(
    batchSize=8,
    images=3,
    imSize=[2048, 2048],
    fresnelNumbers=fresnel_numbers,
    iter=200,
    algo=hiholo.Algorithm.RAAR,
    algoParams=[0.75, 0.99, 20],
    minPhase=-3.14,
    maxPhase=3.14,
    minAmplitude=0.0,
    maxAmplitude=2.0,
    support=[],
    outsideValue=0.0,
    padSize=[50, 50],
)

phase_batch = reconstructor.reconsBatch(hologram_batch)
```

构造器的 `batchSize`、`images` 和 `imSize` 必须与传入的四维数组一致。

## 图像工具

```python
clean = hiholo.removeOutliers(image, kernelSize=5, threshold=2.0)
clean = hiholo.removeStripes(
    image,
    rangeRows=0,
    rangeCols=0,
    windowSize=5,
    method="mul",
)
```

这两个接口只接受二维 `float32` 数组。`python/mytools.py` 提供了 HDF5、TIFF、暗平场校正和可选 SimpleITK 配准等较高层辅助函数。

距离标定分两步：

```python
max_frequencies, frequencies, profiles = hiholo.computePSDs(images, direction=0)
nz, magnitudes, fitted, parameters = hiholo.calibrateDistance(
    max_frequencies,
    nz=[20, 10, 40, 60],
    length=1200,
    pixelSize=15,
    stepSize=0.001098038,
)
```

`computePSDs` 需要形状为 `(image, row, col)` 的 `float64` 数组。

## 仓库内示例

- `python/examples/holo_demo.py`：不依赖扩展的 NumPy AP 演示
- `python/test_prepro_ctf.py`：预处理与 CTF 流程
- `python/test_prepro_iter.py`：预处理与迭代重建流程
- `python/test_multi_process.py`：CTF 批处理
- `python/test_multi_recon.py`：迭代批处理
- `python/test_calibr.py`：距离标定

除 `holo_demo.py` 外，多数脚本包含开发者本机数据路径，运行前需改成自己的文件和数据集。
