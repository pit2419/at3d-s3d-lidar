# AT3D 原型：自适应三维区块无损压缩

这是根据《新方案.docx》《三维压缩.docx》《新建议.docx》做的可运行原型。它不再使用原来的三个投影矩阵求和，而是：

- 分块：每个区块有独立的 `NX × NY × NZ` 形状；
- 候选变换：`NONE_FILTER`（不做三维预处理）、`XOR_X/Y/Z/XY/XZ/YZ/XYZ`、`DICT_3D`；
- 候选后端：`STORE`、`zlib`、`lzma`、`lzma_x86`、`bz2`、`zstd`；
- 每块默认采用两阶段选择：`--selection fast` 用 zlib level 1 估算并保留前 1 个非基线变换，再完整试算；`--selection full` 会完整试算所有候选；默认要求变换至少比直接压缩基线好 2%（`--min-gain-pct`，可调）；
- 多线程区块编码：`--jobs N`，默认 `0` 表示自动最多 4 线程；
- 编码器按档位筛选：`--profile fast|balanced|archive`，默认 `archive` 保持全部编码器；
- 每个区块保留 `NONE_FILTER + STORE` 的直接保存兜底；
- 整文件基线：对不超过阈值的文件，再试一次整文件压缩，若比所有区块方案小就改用整文件容器；
- PE 文件（`MZ` 开头）的整文件基线会额外尝试 `lzma_x86`（Python LZMA 的 x86 BCJ 过滤链）；
- 每个区块/整文件带 CRC32，解压后校验；
- V2 容器记录 shape、unit、cube_size、原始长度、区块数、容器模式、每块 mode/codec/raw_len/payload_len/crc。

## S3D 1.0 工程化进展

- 正式格式规范：[S3D_FORMAT_V1.md](S3D_FORMAT_V1.md)，包括 40 字节头、dtype/transform/codec ID、Lorenzo 残差顺序、稀疏 varint 格式、CRC 覆盖范围和版本兼容规则。
- 公共 API：[s3d.py](s3d.py)，提供 `s3d.compress(data, dtype, shape, mode=...)` / `s3d.decompress(blob)`。
- 独立解码器：[s3d_independent.py](s3d_independent.py)，不导入 `structured_engine`/`at3d`，已验证所有变换和编码器族，也支持 `S3S1` 分块流式容器解码。
- 原生 HDF5 过滤器：[hdf5_s3d_filter.c](hdf5_s3d_filter.c) 和 `tools/hdf5_plugin/s3d_hdf5_filter.dll`，filter ID `32001`，支持 fast/balanced 原生 Blosc2 路径；应用层 HDF5/Zarr 封装仍保留。
- 跨平台检查：[platform_check.py](platform_check.py)，CI 模板：`.github/workflows/s3d-ci.yml`；当前本机 Windows x86-64 已通过，Linux/macOS 需 CI 实际运行。
- 未见数据与消融：[s3d_validation.py](s3d_validation.py)，结果在 `s3d_validation_report.json`。
- LiDAR 专业对照摘要：[LIDAR_COMPARISON.md](LIDAR_COMPARISON.md)。

## 环境

需要 Python 3.10+ 和 NumPy。`zstandard` 是可选的；装了就自动加入候选，否则仍可用 zlib/lzma/bz2。

当前机器已测试：

```text
python --version
# Python 3.12.x
python -c "import numpy, zstandard; print(numpy.__version__, zstandard.__version__)"
```

## 快速使用

压缩：

```text
python at3d.py compress input.bin output.at3d
```

解压：

```text
python at3d.py decompress output.at3d restored.bin
```

查看信息：

```text
python at3d.py info output.at3d --json
```

### 默认参数

- `--unit byte`：默认，形状 `64 × 64 × 64` 字节，一个区块 256 KiB。
- `--unit bit`：形状 `128 × 128 × 128` 位，一个区块同样是 256 KiB。
- 默认 `--modes NONE_FILTER,XOR_X,XOR_Y,XOR_Z,XOR_XYZ,DICT_3D`
- 默认 `--codecs auto`：`STORE,zlib,lzma,bz2`，检测到 `zstandard` 时再加 `zstd`
- 默认尝试整文件基线；可用 `--no-whole-file` 关闭，`--whole-max-mb` 控制上限（默认 512 MiB）
- 默认 `--selection fast --fast-candidates 1 --min-gain-pct 2.0 --jobs 0`
- 默认 `--profile archive`（全部编码器）；快速档用 `--profile fast`

自定义示例：

```text
python at3d.py compress input.bin output.at3d ^
  --unit bit --shape 128,128,128 ^
  --modes NONE_FILTER,XOR_X,XOR_Y,XOR_Z,XOR_XYZ,DICT_3D ^
  --codecs zlib,lzma,zstd
```

Linux/macOS 下把 `^` 换成续行符即可。

## 模式与编码器

| 模式 | 含义 |
|---|---|
| `NONE_FILTER` | 不做三维预处理；后面仍可走任意 codec |
| `XOR_X` | 沿 X 方向异或差分 |
| `XOR_Y` | 沿 Y 方向异或差分 |
| `XOR_Z` | 沿 Z 方向异或差分 |
| `XOR_XY`/`XOR_XZ`/`XOR_YZ`/`XOR_XYZ` | 依次做多个方向的可逆差分 |
| `DICT_3D` | 把三维空间切成 `cube_size³` 小立方体，重复块用编号表示 |

`DICT_3D` 只有三个维度都能被 `cube_size` 整除时才尝试。默认 `cube_size=8`。

| codec | 说明 |
|---|---|
| `STORE` | 真正不压缩，直接保存 |
| `zlib` | zlib level 6 |
| `lzma` | XZ/LZMA2 preset 6 |
| `lzma_x86` | LZMA2 前加 x86 BCJ 过滤链（Python `FILTER_X86`，不是 BCJ2） |
| `bz2` | bzip2 level 9 |
| `zstd` | Zstandard level 3；整文件基线会额外试 level 19（大文件只试 level 3） |

旧名字 `raw`、`x`、`y`、`z`、`dict` 和 codec `none` 仍作为别名兼容。

## 测试

```text
python test_at3d.py
python test_structured.py
python test_dedup.py
python test_lidar_engine.py
python test_reliability.py
python test_integration.py
python test_fuzz.py
python test_endianness.py
python test_public_api.py
python test_hdf5_filter.py
python benchmark.py
python structured_benchmark.py
python dedup_benchmark.py --report folder_sample_report_v2.json
python lidar_ablation.py
python lidar_profiles_benchmark.py
python laszip_benchmark.py
python blosc2_benchmark.py
python gpcc_benchmark.py --frames 1
python file_benchmark.py path/to/file ...
python folder_benchmark.py path/to/folder --budget-mb 24 --max-file-mb 6
```

目前 10 个测试脚本共 44 项测试，全部通过；其中 `test_integration.py`
覆盖 HDF5 边缘块和 Zarr/OME-Zarr 风格数组。

测试覆盖：

- 空文件、单个字节、临界长度、跨区块长度；
- byte/bit 两种 unit；
- 所有 XOR 方向组合；
- 所有 codec；
- 每种变换的独立逆向解码；
- 整文件基线选择；
- 人工构造的“4096 个 8×8×8 位立方体只有 8 种”数据；
- 逐字节一致性与 CRC 校验。

当前 `benchmark.py` 的合成结果（供参考）：

```text
random bytes           raw=  262144  plain=  262144  at3d=  262193  container=whole  STORE
repeated 3d cubes      raw=  262144  plain=  126800  at3d=    2130  container=blocks DICT_3D + zstd
layer similar bits     raw=  262144  plain=   40036  at3d=   36491  container=blocks XOR_Z + lzma
```

结论和之前一致：对随机数据不赚；对三维重复结构和层间相关数据有收益；真实文件是否受益继续看下面。

## V2 文件格式

全局头（49 字节，小端）：

```text
magic             4 bytes   "AT3D"
version           1 byte    2
container_mode    1 byte    0=区块, 1=整文件
unit              1 byte    0=byte, 1=bit
nx, ny, nz        3 x u32   形状（单位由 unit 决定）
cube_size         1 byte    字典立方体边长
block_bytes       4 bytes   每块未压缩字节数
original_size     8 bytes   原文件字节数
block_count       4 bytes   区块数
whole_codec       1 byte    整文件容器的 codec
whole_crc         4 bytes   整文件 CRC32
whole_payload_len 8 bytes   整文件负载长度
```

- `container_mode=0`：后面是 `block_count` 个区块记录：

```text
mode          1 byte    0=NONE_FILTER, 1..7=XOR 方向位掩码, 8=DICT_3D
codec         1 byte    0=STORE, 1=zlib, 2=lzma, 3=bz2, 4=lzma_x86, 5=zstd
raw_len       4 bytes   本区块原始字节数
payload_len   4 bytes   本区块负载字节数
crc32         4 bytes   原始区块 CRC32
payload       payload_len bytes
```

- `container_mode=1`：`block_count=0`，后面直接是 `whole_payload_len` 字节的整文件负载。

V1 旧文件仍可读取。最后一个不完整区块补零到完整形状，解压后按 `raw_len` 截断。

## 真实文件试跑

默认 byte 模式、64×64×64 字节块；`plain` 是整文件直接使用 `STORE/zlib/lzma/bz2/zstd(level3,19)` 中最小者，不含 7-Zip：

| 文件 | 原始 | plain | AT3D | 实际选择 |
|---|---:|---:|---:|---|
| 新方案.docx | 24,451 | 21,583 | 21,632 | whole + zstd |
| 研究方向汇报.pptx | 92,334 | 72,339 | 72,388 | whole + zstd |
| _360_sheet.jpg | 78,976 | 76,615 | 76,664 | whole + zstd |
| workprint.mp4 | 767,821 | 760,286 | 760,335 | whole + zstd |
| dsh-ops-worker.exe | 4,136,448 | 1,109,268 | 1,034,865 | whole + lzma_x86 |
| 05_电商自动化精选包.zip | 2,392,685 | 2,263,622 | 2,263,671 | whole + zstd |

现在普通文件基本都是整文件基线胜出，AT3D 只比 plain 多 49 字节 V2 头；EXE 因为 x86 BCJ 过滤链反而比 plain 小约 6.7%。三维区块模式仍然保留，给特殊数据使用。

## 文件夹抽样

第一次抽样把大量几十字节的 `.done` 小文件算进来，平均只有 18.5 KB，不代表 34 GB 的目录结构。修正后的 `folder_benchmark.py` 会：

- 每种扩展名先取若干最大的文件；
- 再从不同大小桶中取样；
- 避免被 `<noext>` 小文件填满；
- 预算按字节控制。

对 `H:\实验室\线路解析\小袁最终版` 的只读抽样（24 MiB 预算、单文件上限 6 MiB，62 个文件，共 25,163,944 字节）：

```text
raw    = 25,163,944
plain  = 17,038,892
at3d   = 16,967,478
```

所有抽样文件都选择了 `WHOLE` 容器，没有触发三维差分/字典。AT3D 比 plain 小约 71,414 字节（约 0.42%），主要来自对 PE/DLL 的 `lzma_x86`；其余文件基本是 plain + 49 字节头。原文件夹全程只读，测试产物都在临时目录。

注意：目录里有很多 PNG/JPG、DOCX/PPTX/XLSX/ZIP，这些本来就是压缩格式；`folder_benchmark.py` 的抽样报告在 `folder_sample_report_v2.json`。

## 结构化三维引擎 S3D

`structured_engine.py` 是面向真实三维数值数据的独立原型，支持：

- `BYTE_SHUFFLE`：按元素内字节位置重排；
- `BITSHUFFLE`：按位平面重排；
- `LORENZO_3D`：因果三维 Lorenzo 预测残差（整数类型，1/2/4 字节）；
- `SPARSE`：稀疏坐标列表（bool 体素或非零数值）；
- 自动选择变换与 zlib/LZMA/Zstandard/bzip2 后端。

合成基准结果：

```text
smooth int16 64^3   raw=524288 plain=152396 s3d=142080 LORENZO_3D + lzma
smooth int32 48^3   raw=442368 plain=151656 s3d=119732 BYTE_SHUFFLE + lzma
sparse bool 64^3    raw=262144 plain=2263   s3d=1268   SPARSE + lzma
```

### 真实三维数据测试

通过 `skimage.data` 下载了三组公开的真实三维数据（保存为 `real_3d_data/*.npy`）：

- `brain`：UNC Volume Rendering Test Data Set 的 10 层 256×256 uint16 子集；
- `cells3d`：Allen Institute for Cell Science 的 60 层双通道荧光显微数据；
- `kidney`：小鼠肾脏 16 层 512×512 三通道共聚焦荧光数据。

测试结果（`real_3d_benchmark.py`，plain 为同组 codec 直接压缩）：

```text
brain          raw=1,310,720  plain=255,060   s3d=255,100   NONE + lzma
cells3d_ch0    raw=7,864,320  plain=5,334,524 s3d=5,201,212 BYTE_SHUFFLE + lzma  (-2.50%)
cells3d_ch1    raw=7,864,320  plain=3,883,268 s3d=3,883,308 NONE + lzma
kidney_ch0     raw=8,388,608  plain=5,127,180 s3d=4,860,628 BYTE_SHUFFLE + lzma  (-5.20%)
kidney_ch1     raw=8,388,608  plain=4,872,816 s3d=4,602,156 BYTE_SHUFFLE + lzma  (-5.55%)
kidney_ch2     raw=8,388,608  plain=5,174,112 s3d=4,890,664 BYTE_SHUFFLE + lzma  (-5.48%)
```

所有样本逐字节还原成功。真实数据上获胜的是简单的 Byte Shuffle；Lorenzo、Bitshuffle
和稀疏编码在本轮这批数据上没有胜出。Brain 这种层数很少的体数据没有收益。

### 更多真实样本：Byte Shuffle 是否稳定

补充下载并测试了：

- OpenMind MRI（HuggingFace）3 个体数据：`sub-04_inplaneT2`、`sub-04_T1w`、
  `sub-control17_T1w`；
- ModelNet32 test 集随机 128 个真实三维扫描物体的 32³ 体素网格。

`real_3d_stability.py` 的汇总：

- 医学 4 个体数据中，只有 `sub-04_inplaneT2` 的 Byte Shuffle 稳定获益
  （-10.27%）；brain 和两个 T1w 反而分别变差 29.68%、5.20%、3.37%；
- 显微镜 5 个体数据中，肾脏 3 个通道稳定获益 5.20%～5.55%，cells3d 通道 0
  获益 2.50%，通道 1 变差 38.40%；
- ModelNet32 的 128 个 1 字节体素网格中，Byte Shuffle 对 0 个样本有收益
  （1 字节元素洗牌等于不变）；S3D 整体有 124/128 个样本变小，主要靠 SPARSE
  和 BITSHUFFLE，但这批小体积对象上 Zstandard 19 和 7-Zip Solid 更小。

结论：**Byte Shuffle 不是通用稳定收益**，它在部分 16 位显微数据上稳定，
在 MRI 和 cells 某些通道上会变差，因此必须保留自适应选择，不能默认强制。

### 与 7-Zip / Zstandard 的正式对比

使用官方 7-Zip 独立版 `7zr.exe`（`-mx=9`）和 `zstandard` 19 级，在 9 个较大
真实体数据（原始总计 113,016,832 字节）上对比：

```text
方法                 总输出字节
S3D 自适应            36,431,932
7-Zip (7zr -mx=9)     37,417,535
Zstandard 19          41,602,265
Zstandard 3           49,081,656
```

S3D 总体比 7-Zip 小约 2.63%，比 Zstandard 19 小约 12.4%。但收益不稳定：
inplaneT2、cells3d_ch0、kidney 三个通道 S3D 更好；两个大 T1w 和 cells3d_ch1
几乎与 7-Zip 持平或略差；brain 也略差。医学类合计上 S3D 与 7-Zip 基本打平
（差约 2 KB），显微镜类合计 S3D 小约 4.03%。ModelNet32 扫描样本上，S3D
32,833 字节，而 Zstandard19 27,581 字节、7-Zip Solid 26,074 字节，S3D 更差。

### 速度初版

`structured_engine` 增加了 `--selection fast --fast-candidates 2`：
8 MB 左右的显微体数据编码从约 25 秒降到约 11 秒，输出字节数与 full 完全一致；
128 个 ModelNet 小样本总编码从约 3 秒降到 2.2 秒。但 23/46 MB 的 MRI 仍要
32/72 秒，瓶颈是基线和候选的 LZMA 压缩本身。生产级速度还需要把计算搬到
C/C++/Rust 或改用更快的 codec。

## 真实激光雷达点云测试

从公开 KITTI odometry 数据（HuggingFace 镜像
`sangramrout/velodyne` 的 `data_odometry_velodyne.zip`）远程抽取了
17 帧 Velodyne 扫描，覆盖 sequence 00/02/05/08；每帧为 float32 的
`(N, 4)` 数组，字段是 `(x, y, z, intensity)`，合计 33,886,544 字节。
脚本为 `lidar_benchmark.py`，报告为 `lidar_report.json`。

测试了两种无损表示：

1. 保持原始点顺序和交错的 x/y/z/intensity 布局，直接用 S3D；
2. 可逆字段拆分：把所有 x、所有 y、所有 z、所有 intensity 分别连续存放，
   再用 S3D（还原时反向转置）。

17 帧合计结果：

```text
原始数据                         33,886,544
plain 最佳（zlib/lzma/zstd3）     20,628,784
7-Zip 官方 -mx=9                 20,673,668
Zstandard 19                     24,388,293
S3D（原始交错布局）               20,629,464
S3D（字段拆分）                   18,888,776
```

原始交错布局下 S3D 的变换全部选 `NONE`，没有收益；字段拆分后比普通最佳
小约 8.43%，比 7-Zip 小约 8.63%，比 Zstandard 19 小约 22.5%，所有帧逐字节
还原成功。Byte Shuffle/Bitshuffle 在这批 float32 点云上都没有被选中；目前
真正的收益来自把 LiDAR 字段分开存放，而不是三维网格变换。

### 52 帧 LiDAR 消融实验

后来又补到 52 帧（覆盖全部 11 个 odometry sequence，原始合计
102,250,400 字节），`lidar_ablation.py` 做了更细的消融：

```text
方法                              总负载字节
AoS 原始布局逐帧最佳               62,356,782
SoA 字段拆分逐帧最佳               57,045,044
SoA + 可逆 float32 位模式 XOR 差分  56,860,324
每字段独立选择变换/编码器           55,017,320
```

每字段自适应这一项比 AoS 原始布局小约 11.77%，比单纯 SoA 小约 3.55%，
比 SoA+XOR 小约 3.24%。每个字段单独选择“直接压缩”或“float32 位模式 XOR
差分”，再选择 zstd3/zstd19/lz4/lzma；其中强度字段通常会选择直接压缩，
坐标字段多数选择 XOR 差分。对特殊浮点值（NaN、Inf、-0）也做了逐位验证。
`lidar_engine.py` 已实现对应的可逆容器，52 帧总计 55,018,828 字节，
全部逐字节还原成功。

### 与 Blosc2 的对比

在 9 个较大真实体数据上，用 Blosc2 的 NOFILTER/SHUFFLE/BITSHUFFLE ×
ZSTD/LZ4/LZ4HC × clevel 3/9 取最佳，S3D 结果比 Blosc2 最佳结果小约
1.24%～11.31%。但要注意：S3D 这里主要使用 LZMA，Blosc2 使用的是
Zstd/LZ4，压缩率对比不包含速度代价；Blosc2 作为原生科学数组库在速度
上有明显优势，后续必须同时报告压缩率和速度。

速度对比（9 个体数据，113,016,832 字节）：

```text
方法                       输出字节     编码耗时   解码耗时   编码速度   解码速度
S3D fast selection         36,431,932  164.0 s    1.91 s    0.66 MB/s  56.7 MB/s
Blosc2 SHUFFLE/ZSTD/3      42,222,813    0.86 s   0.16 s   125 MB/s   681 MB/s
Blosc2 SHUFFLE/ZSTD/9      40,111,019   23.08 s   0.12 s     4.7 MB/s 878 MB/s
Blosc2 BITSHUFFLE/ZSTD/9   41,647,228   12.52 s   0.11 s     8.6 MB/s 1002 MB/s
```

S3D 比 Blosc2 的 Zstd3 小约 13.7%，但编码慢约 190 倍；比 Zstd9 小约 9.2%，
编码慢约 7 倍。Blosc2 是原生库，S3D 仍是 Python + 多候选选择；这是当前
最现实的工程差距。

### LiDAR 专用容器档位

`lidar_engine.py` 增加了快/均衡/归档三档，52 帧的实测结果：

```text
档位       编码总时间  解码总时间  总输出字节   编码速度   解码速度
fast(LZ4)   0.73 s     0.40 s    86,191,883   133.6 MB/s 246.2 MB/s
balanced    1.45 s     0.55 s    62,867,182    67.3 MB/s 176.9 MB/s
archive     50.27 s    3.93 s    55,018,828     1.94 MB/s 24.8 MB/s
```

所有档位都逐字节还原成功。`balanced` 使用 Zstd 3，比归档档快约 35 倍，
输出大 14.3%；`fast` 使用 LZ4，速度最快，但压缩率明显低。归档档已经不再
穷举所有 codec，只对每个字段测试两种可逆变换后使用 LZMA。
`lidar_engine.py compress` 默认使用 `balanced`，需要最小体积时传
`--profile archive`，需要最低延迟时传 `--profile fast`。

### 第二种传感器：Ouster OS2

下载了 Ouster OS2-32 的公开 63 MB pcap 样本（147 帧；CC BY 4.0，Zenodo
17775238），用 Ouster SDK 抽取 147 帧 organized 32×1024 range/reflectivity
数组和 14 个点云文件。点云文件格式仍是 float32 `(x,y,z,reflectivity)`。

14 个 Ouster 点云的字段编码结果：

```text
原始                        6,817,824
AoS 逐帧最佳                 4,129,932
SoA 字段拆分                 3,815,536
SoA + XOR                    3,820,048
每字段独立选择                3,704,644
```

每字段独立选择比 AoS 最佳小约 10.3%，比单纯 SoA 小约 2.9%。Ouster 的反射率
字段和坐标字段同样适合分开处理；这证明字段拆分/逐字段编码不是 KITTI
Velodyne 64 线特有的现象。

### Ouster 连续帧时间预测

对 147 个相邻 organized 帧做 range/reflectivity 的 XOR 帧间预测，和逐帧
独立压缩比较：

```text
全部147帧:
  zstd3   12,342,314 -> 9,878,407   省 19.96%
  lz4     18,467,021 -> 14,627,718  省 20.79%
  lzma     7,957,668 -> 7,817,488   省 1.76%
  zstd19   9,133,864 -> 9,371,719   变差 2.60%

后47帧运动段:
  zstd3   3,889,194 -> 3,282,824   省 15.59%
  lz4     5,818,750 -> 4,815,555   省 17.24%
  lzma     2,512,008 -> 2,572,364  变差 2.40%
  zstd19   2,884,905 -> 3,132,508  变差 8.58%
```

时间预测对快速/弱熵编码器有帮助，对 LZMA/Zstd19 这类强编码器反而可能变差。
这也是“逐帧自适应选择”重要性的又一证据；不能默认给所有帧都做帧间 XOR。

### 第三种传感器：nuScenes LIDAR_TOP

从 nuScenes-QA-mini 的 Arrow 分片中取了 10 帧 `LIDAR_TOP`（5 通道 ×
32 × 2048 的 float32 数据）。10 帧合计：

```text
原始 AoS 交错布局                13,107,200
AoS 逐帧最佳压缩                 3,723,252
SoA 字段拆分                     3,636,604
每字段独立选择                   3,652,516
```

字段拆分比 AoS 最佳小约 1.9%，但每字段独立选择比单纯 SoA 大 0.44%
（这组数据里有部分字段拆开独立编码反而略差）。结论仍然是：字段拆分方向
在第三种传感器上成立，但不同字段的最优策略需要自适应，不能一概而论。

### KITTI 连续帧预测

在 sequence 00 的 6 个连续帧上测试了最近邻时间预测：当前帧每个点用上一帧
XYZ 最近邻预测，存储最近邻索引 + float32 位模式 XOR 残差。

```text
6 帧独立逐字段编码                  6,249,256
最近邻时间预测（全部字段）           7,003,140（+12.06%）
最近邻时间预测（几何）+ 强度独立      6,688,956（+7.04%）
```

KITTI 点云是无组织的，帧间点数变化且没有固定像素对应；最近邻索引本身的
开销加上强度残差，使朴素时间预测反而变大。KITTI 连续帧要获得时间收益，
需要先做组织化/配准；Ouster 的 organized 数据才适合直接帧间 XOR。

### LASzip 对照

`laszip_benchmark.py` 使用 laspy + lazrs 对 52 帧做对照。KITTI 是 float32，
标准 LAS 的整数缩放坐标无法逐位保留原浮点值；因此做了两组：

```text
LASzip 逐位精确模式（float32 放在 LAS extra dimensions）  60,071,157 字节
LASzip 标准量化模式（1e-4 m 坐标 + uint16 强度）          27,162,308 字节（有损）
我们的 lidar_engine archive                              55,018,828 字节（逐位无损）
```

逐位精确模式下，我们的容器比 LASzip 小约 8.4%；标准 LAS 模式虽然更小，
但坐标和强度都被量化了，不能作为无损对比。LASzip 的完整报告在
`laszip_report.json`。

### G-PCC 对照

本地已用 w64devkit 编译 MPEG TMC13 `tmc3.exe`。`gpcc_benchmark.py` 将
KITTI 转为带 `reflectance` 属性的 PLY 并运行 TMC13。标准 G-PCC 不能逐位
保留任意 float32 坐标，所以这里只能做一个**明确标注的有损参考配置**：
`inputScale=1000`（1 mm 几何网格）、`uint16 reflectance`、`qp=0`。

52 帧结果：

```text
原始数据                      102,250,400 字节
G-PCC TMC13（上述有损配置）     29,833,268 字节（3.43×）
```

TMC13 编码约 23.9 秒，`gpcc_report.json` 保存逐帧结果。这个结果比我们的
无损 55,018,828 字节小很多，但坐标精度和强度都发生了变化，不能当作无损
对比；它说明 G-PCC 在量化/有损点云压缩上确实很强。要和无损 S3D 公平对比，
必须另行定义“同一量化网格上的无损”或使用额外属性保存原始浮点位模式，
不能把默认 G-PCC 输出直接和逐位无损结果混在一起。

同一量化表示下的公平对比也做了：统一量化成 `round(x*1000)` 的 int32 三维
坐标和 `round(intensity*65535)` 的 uint16 reflectance，G-PCC 使用
`inputScale=1`、`bitdepth=16`、`qp=0`，我们的方法对四个字段做直接/XOR
差分 + LZMA。52 帧结果：

```text
我们的量化无损容器      23,801,664 字节
G-PCC TMC13（同量化）    29,824,548 字节
```

在同样的 1 mm/16位量化表示上，我们的字段编码结果小约 20.2%。G-PCC 可能
重排点序，而我们的结果保留原始点序；这个比较仍只针对这一个 TMC13 配置，
不能外推到所有 G-PCC 模式。

## S3D 与 HDF5 / OME-Zarr 集成

- `s3d_zarr_codec.py` 实现了 numcodecs/Zarr v2 自定义 codec，可以把 S3D
  压缩器直接挂到 Zarr chunk 上；同时提供一个带 `multiscales` 元数据的
  OME-Zarr 风格 group 测试。
- `hdf5_s3d.py` 实现了应用层 HDF5 后端：按 3-D chunk 调用 S3D，压缩结果存入
  HDF5 的 vlen uint8 数据集，并保存 shape/dtype/chunk/变换参数元数据。
  支持最后不足一个 chunk 的边缘块。
- 这些不是标准 HDF5 原生 filter 插件；Zarr 自定义 codec 也需要读取端先注册
  `S3DCodec`。但已经验证了 chunk 级读写、元数据、OME-Zarr 风格组结构的
  往返一致性（`test_integration.py` 3 项测试通过）。

## 原生加速

`structured_engine.lorenzo3d_inverse` 增加了 Numba JIT 版本，没有 Numba 时
自动退回纯 Python 路径。64³ int32 体积的 Lorenzo 逆变换从约 0.537 秒降到
热启动后的约 0.0016 秒（约 337 倍），首次调用有约 1.35 秒 JIT 编译开销。
此外，S3D 增加了三个档位，`fast` 和 `balanced` 直接走 Blosc2 的 C 原生
shuffle/Zstd 后端，容器仍是 S3D（`codec=blosc2`）：

```text
profile    输出字节     编码时间   解码时间   编码速度    解码速度
fast       42,223,173    0.881 s   0.234 s   122.3 MB/s  460.7 MB/s
balanced   42,160,403    1.299 s   0.213 s    83.0 MB/s  505.4 MB/s
archive    37,180,580   25.430 s   2.198 s     4.24 MB/s  49.0 MB/s
archive_max 36,941,159  41.770 s   2.147 s     2.58 MB/s  50.2 MB/s
```

`fast` 已经和 Blosc2 自身的 Zstd3+shuffle 速度/体积基本一致；`archive` 仍保留
LZMA2 小体积优势，但默认 `archive_preset=5` 的多线程 7-Zip LZMA2 路线已把
9 个体数据的编码时间从 164 秒降到约 25 秒，体积只增加约 0.65%。
`archive_max` 现在也对抽样排序后的两个候选使用 7-Zip 多线程 LZMA2
preset 9，约 42 秒；旧 Python LZMA Top-K 路径保留为 `archive_max_legacy`。
`structured_engine.py` 命令行默认使用 `fast`，
需要归档时传 `--profile archive --archive-preset 5`；报告在
`s3d_profiles_report.json`。

归档档速度/体积可调：

```text
archive-preset   输出字节     编码时间
1                39,707,396    7.2 s
3                39,360,929   16.2 s
5                37,180,580   30.3 s
9                36,941,159   35.4 s
```

## 断点续压、大文件流式、模糊测试、字节序与归档校验

- `at3d.py compress ... --resume` 使用 `output.part` 作为检查点：启动时扫描
  已完整写入的块，截掉损坏/不完整的尾部，然后从下一个块继续；全部完成后
  再原子替换为正式输出。`test_reliability.py` 模拟了“写完几块后尾部撕裂”
  的中断场景。
- 640 MiB 大文件测试（超过默认 512 MiB whole-file 阈值，使用
  `NONE_FILTER + zstd` 的块流式路径）：压缩约 1.29 秒、解压约 1.00 秒，
  峰值 RSS 约 31.3 MB / 29.4 MB，解压结果 SHA-256 与原文件一致。
  报告：`stream_report.json`。
- `structured_stream.py` 增加了 S3D 的按 z 分块流式容器（`S3S1`），
  支持 `.part` 断点续压；小体积测试已模拟尾部撕裂并恢复。23.6 MB 的
  T1w 真实体数据用 `fast` 档流式压缩/解压约 0.18 / 0.05 秒。
- `test_fuzz.py` 对 AT3D、S3D、LiDAR 容器各做 100 次随机位翻转/字节替换/
  截断；没有崩溃，损坏输入要么被拒绝，要么完整还原原数据。
- 字节序：AT3D 头、S3D 头、LiDAR 头均为显式小端 `<` struct；S3D 的核心
  数值 dtype 和 LiDAR 的 float/XOR 路径改为显式 little-endian。
  `test_endianness.py` 固定这些契约；当前机器不是大端主机，真实大端
  交叉运行仍需在对应平台补测。
- `archive_checksum.py` 提供 `create` / `verify`，支持 `--alg sha256`、
  `--alg blake3` 或 `--alg both`，生成 `.sha256` / `.blake3` sidecar。

## 文件夹去重、CDC、共享字典与 7-Zip Solid 对照

`dedup_benchmark.py` 对同一批 62 个抽样文件（24 MiB）做了只读测试：

```text
原始                         25,163,944 字节
完整文件 SHA-256 去重后      21,360,492 字节（1 个完全重复文件，省 3,803,452）
CDC 去重后                   20,919,175 字节（2,128 块→1,685 唯一块，省 4,244,769）
重建校验                     hash_mismatch=0, reconstruction_ok=true
Zstandard 共享字典           普通 14,432,447 → 字典 14,414,129（含 64 KiB 字典）
7-Zip Solid（py7zr）         12,092,641 字节
```

7-Zip Solid 明显小于当前 AT3D 的逐文件结果 16,967,478 字节，说明文件夹层面
还有跨文件参数共享和归档级压缩的差距；共享字典在这个已压缩图片占主导的样本上
只改善约 0.13%。

## 当前原型的限制

- 默认只有整文件基线单线程；区块级压缩可用 `--jobs`，但受 Python GIL 和内存带宽影响；
- `fast` 选择用 zlib level 1 的整块估算，可能漏掉实际更优的变换；`full` 可以对照；
- Byte Shuffle、Bitshuffle、Lorenzo、稀疏编码在独立的 `structured_engine.py` 里，尚未合并进主 AT3D V2 容器；
- 去重/CDC/共享字典目前是基准与可逆验证工具，还没有做成完整的单文件归档格式；
- 文件夹去重对照用 `py7zr`，真实体数据对照用官方 `7zr.exe`；没有 BCJ2 或 C/C++/Rust 加速；
- LASzip 精确对照已完成；G-PCC TMC13 已编译并运行，但标准 G-PCC 只能做有损量化参考（1 mm + uint16 reflectance），没有与原始 float32 逐位无损的可比结果；
- Blosc2 对比已完成压缩率测试，但还没有把 S3D 集成到 HDF5/OME-Zarr；
- 整文件基线在 512 MiB 以上会跳过，超大单个文件仍然只走区块模式；
- 字典只支持轴对齐、固定边长的小立方体，不支持相似块残差；
- 这是研究原型，不要拿它直接替代 7-Zip/Zstandard。
