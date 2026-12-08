# 命令行使用

HiHolo 的命令行程序读取 HDF5 数据。以下命令假设已在项目根目录完成 CMake 构建。

完整参数以程序的 `--help` 为准：

```bash
./build/holo_recons_ctf --help
```

## 数据约定

单角度程序输入三维数据：

```text
(distance, row, column)
```

多角度程序输入四维数据：

```text
(angle, distance, row, column)
```

每个传播距离应提供一个 Fresnel number，顺序必须与输入的 `distance` 维一致。输入文件与输出文件不能相同。

## 单角度 CTF

```bash
./build/holo_recons_ctf \
  --input_files input.h5 data/holo \
  --output_files ctf.h5 phasedata \
  --fresnel_numbers 1.0e-4 2.0e-4 3.0e-4 \
  --ratio 0.1 \
  --low_freq_lim 1.0e-3 \
  --high_freq_lim 1.0e-1 \
  --padding_size 50 50
```

常用参数：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `-I, --input_files FILE DATASET` | 输入文件及数据集 | 必填 |
| `-O, --output_files FILE DATASET` | 输出文件及数据集 | 必填 |
| `-f, --fresnel_numbers ...` | 各距离的 Fresnel number | 必填 |
| `-r, --ratio` | 吸收与相位偏移的固定比值 | `0.0` |
| `-L, --low_freq_lim` | 低频正则化参数 | `1e-3` |
| `-H, --high_freq_lim` | 高频正则化参数 | `1e-1` |
| `-S, --padding_size ROW COL` | 上下、左右填充尺寸 | 不填充 |
| `-p, --padding_type` | `0` constant、`1` replicate、`2` fadeout | `1` |
| `-V, --padding_value` | constant 填充值 | `0.0` |

## 单角度迭代重建

```bash
./build/holo_recons_interval \
  --input_file input.h5 data/holo \
  --output_file ap.h5 phasedata \
  --fresnel_numbers 1.0e-4 2.0e-4 3.0e-4 \
  --iterations 200 \
  --plot_interval 50 \
  --algorithm 0 \
  --amplitude_limits 0.0 1.0 \
  --padding_size 50 50
```

算法编号：

| 编号 | 算法 | 额外要求 |
| --- | --- | --- |
| `0` | AP | 无 |
| `1` | RAAR | 默认参数 `0.75 0.99 20` |
| `2` | HIO | 默认参数 `0.7` |
| `3` | DRAP | 默认参数 `0.7` |
| `4` | APWP | 必须提供 `--input_probe_file FILE DATASET` |
| `5` | EPI | 必须提供 `--padding_size ROW COL` 和 `--support_size ROW COL` |

其他常用参数：

| 参数 | 含义 |
| --- | --- |
| `-G, --guess_phase_file FILE DATASET` | 初始相位 |
| `-P, --algorithm_parameters ...` | 算法参数，接收 1 到 3 个值 |
| `-al, --amplitude_limits MIN MAX` | 振幅约束 |
| `-pl, --phase_limits MIN MAX` | 相位约束 |
| `-s, --support_size ROW COL` | 支撑区域 |
| `-sv, --support_outside_value VALUE` | 支撑区域外的值 |
| `-ip, --input_probe_file FILE DATASET` | APWP 探针全息图 |
| `-g, --guess_probe_phase FILE DATASET` | APWP 初始探针相位 |
| `-t, --projection_type` | `0` averaged、`1` sequential、`2` cyclic |
| `-m, --kernel_method` | `0` Fourier、`1` Chirp、`2` ChirpLimited |
| `-e, --error_calculation` | 计算迭代误差 |

注意：当前源码中该目标存在接口签名不一致，详见[安装说明](installation.md#当前注意事项)。

## 多角度 CTF

```bash
mpirun -n 4 ./build/holo_recons_ctf_angles \
  --input_files input.h5 data/holo \
  --output_files ctf_angles.h5 phasedata \
  --batch_size 10 \
  --fresnel_numbers 1.0e-4 2.0e-4 3.0e-4 \
  --device_numbers 4
```

## 多角度迭代重建

```bash
mpirun -n 4 ./build/holo_recons_ite_angles \
  --input_files input.h5 data/holo \
  --output_files ap_angles.h5 phasedata \
  --batch_size 10 \
  --fresnel_numbers 1.0e-4 2.0e-4 3.0e-4 \
  --device_numbers 4 \
  --iterations 200 \
  --algorithm 0
```

多角度程序还有以下约束：

- MPI 进程数不应超过可调度资源。
- 每个进程通过 `rank % device_numbers` 选择 GPU。
- 总角度数应能被 MPI 进程数整除。
- 每个进程分到的角度数应能被 `batch_size` 整除。
- 多角度迭代程序仅公开 AP、RAAR、HIO 和 DRAP。

## PIRP

`holo_recons_pirp` 目前是固定参数的开发示例，不提供命令行参数，并依赖源码中的绝对数据路径。使用前需修改 `examples/recons_pirp.cpp` 中的数据尺寸、角度数和输入路径，再重新构建。

## 尚未加入构建的工具

以下源码存在于 `examples/`，但根 `CMakeLists.txt` 中对应目标目前被注释：

- 距离标定：`arg_distance_calibr.cpp`
- 单角度预处理：`arg_data_prepro.cpp`
- 多角度预处理：`arg_prepro_angles.cpp`

它们不能按默认构建结果直接调用。
