# AnvilTrace

[![持续集成](https://github.com/EeeEricxiao/anviltrace/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/EeeEricxiao/anviltrace/actions/workflows/verify.yml) · [English](README.md) · [模型说明](docs/model.md) · [完整结果](docs/results.md) · [复现指南](study/README.md)

**未来一小时内，雷达回波至少有一次达到阈值的概率是多少？** AnvilTrace 从 13 帧历史扫描出发，预测接下来 12 帧中首次越线的时间、越线总次数，以及连续多帧越线的概率。相邻两帧间隔 5 分钟。

**[打开中文演示](https://EeeEricxiao.github.io/anviltrace/?lang=zh#lab)** · [下载单文件离线版](https://github.com/EeeEricxiao/anviltrace/releases/download/v0.2.0/AnvilTrace.html) · [交互查看实测结果](https://EeeEricxiao.github.io/anviltrace/?lang=zh#study) · [Python 包与权重](https://github.com/EeeEricxiao/anviltrace/releases/tag/v0.2.0) · [校验下载文件](docs/release.md)

[![历史雷达图、未来一小时累计越线概率图与单格点曲线。选中位置在第 60 分钟越线的概率为 29.0%，60 分钟内至少越线一次的概率为 44.2%。](docs/figures/lab-zh.png)](https://EeeEricxiao.github.io/anviltrace/?lang=zh#lab)

## 从一个格点看懂时间相关性

[打开样例 S770190](https://EeeEricxiao.github.io/anviltrace/?lang=zh&event=S770190&origin=12&level=133&x=48&y=48#lab)，选中格点 (48, 48)，VIL 编码阈值设为 133。模型给出的两个概率分别是 **29.01%** 和 **44.21%**。前者只看第 60 分钟，后者还包括中途越线、到第 60 分钟又回落的情形。

实测中，这个格点在第 10 分钟首次越线，一小时内共有 4 帧越线，最长连续 2 帧。预测时模型只能看到起报时刻及之前的扫描。

如果保持 12 个时刻各自的越线概率不变，只调整相邻时刻共用同一个随机分位的概率，会发生什么？

| 时间关系 | 一小时内至少一次 | 至少连续三帧 | 预计越线帧数 |
| --- | ---: | ---: | ---: |
| 各时刻独立 | 74.91% | 1.84% | 1.258 |
| 模型学习 | **44.21%** | **17.84%** | 1.258 |
| 固定保留率 68% | 48.29% | 17.23% | 1.258 |
| 全程共用同一分位 | 29.01% | 16.99% | 1.258 |

预计越线帧数等于逐帧概率之和，所以四行相同。越线会集中在连续几帧，还是分散在不同时间，决定了另外两列的结果。可以在地图下方切换这四种设定，或运行[对应脚本](examples/rank_policies.py)。

## 两组历史数据上的结果

主比较使用预先指定的单次训练结果。对照方法先用光流搬移雷达回波，再根据训练集的历史频率校准概率。每次预报覆盖 9,216 个格点、6 个阈值和 12 个时效。先对每场事件的 3 次预报取平均，再对事件取平均。Brier 分数越低越好。

| 2019 年样本 | 事件数 | 主模型 | 校准平流 | 相对误差降幅及 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| [风暴测试集](study/records/test) | 1,050 | 0.025487 | 0.030626 | **16.78%**（16.47% 至 17.07%） |
| [后续迁移集](study/records/transfer) | 1,466 | 0.015466 | 0.018673 | **17.18%**（16.62% 至 17.76%） |

区间在模型固定的条件下，按相互关联的时间段进行 9,999 次配对重采样。风暴测试集上的主比较是预先确定的。迁移集、消融和补充指标用于探索模型表现。

* **时间相关性有效。** 风暴测试中，相比各时刻独立，学习保留率让累计越线误差下降 12.19%。相比验证集选出的固定保留率，误差下降 1.02%。
* **输运模块的收益有限。** 风暴测试中，相比移除输运的同种子模型，主模型误差只下降 0.006%，区间跨过零。可以[查看退步最大的一场](https://EeeEricxiao.github.io/anviltrace/?lang=zh&panel=test&reference=direct-4357&rank=low&focus=casebook#study)。将三次训练得到的完整预测分布取平均，在两组数据上都优于单模型。
* **高阈值存在明显偏差。** 迁移集上，VIL ≥ 219 的一小时累计越线概率平均为 0.238%，实测频率为 0.111%。打开[校准图](https://EeeEricxiao.github.io/anviltrace/?lang=zh&panel=transfer&level=219&lead=60&expand=1&focus=calibration#study)可逐档查看观测次数与预测概率。

[结果分析](docs/results.md) · [自动生成的数值附录](docs/tables.md) · [训练和实验冻结顺序](study/README.md#timing-of-design-choices)

## 修正峰值后，换个时段还有效吗？

在[峰值实验](https://EeeEricxiao.github.io/anviltrace/?lang=zh#peak)中，可以调整高峰值出现的可能性，观察**整整 12 帧**的概率如何变化。算法按未来一小时的最高等级给每条可能的轨迹赋权，再用同一个修正分布计算首次越线、越线次数和连续越线的概率。还可以抽取单个格点的完整轨迹，直观看到几条不同的未来。

两种修正都在 2018 年的 1,259 个片段上拟合，另用 1,834 个片段评测。以六个阈值的一小时累计越线 Brier 分数取平均，历史状态修正在 2019 年 1 至 4 月让误差**降低 0.586%**，到了 5 至 8 月却让误差**增加 0.214%**。前期收益主要来自最低两个阈值。两种修正都需要手动开启。

[![三个时段的误差相对降幅、配对区间与六个阈值的贡献](docs/figures/peak-shift.zh-CN.svg)](https://EeeEricxiao.github.io/anviltrace/?lang=zh#peak-study)

[研究解读](docs/peak-results.zh-CN.md) · [逐时段对比](https://EeeEricxiao.github.io/anviltrace/?lang=zh#peak-study) · [算法推导与 CUDA 实现](docs/peak.md) · [完整复现步骤](study/peak/README.md)

## 本地运行

浏览器版在本地 WebAssembly 工作线程中运行模型。单文件版内置权重、10 条历史记录和评估表，下载后可断网使用。导入自己的历史帧时，内容保留在本机。详见[输入格式与导出方式](lab/README.md)。

使用 Python 3.11 或更高版本，在仓库根目录的新环境里执行

```sh
python -m pip install .
anviltrace --cell 48 48 --level 133 --length 3
python examples/one_cell.py
anviltrace --peak-fit context --cell 48 48 --level 133 --length 3 --json
```

也可以直接下载 [wheel](https://github.com/EeeEricxiao/anviltrace/releases/download/v0.2.0/anviltrace-0.2.0-py3-none-any.whl)，其中已包含主模型和一段历史输入。CPU 即可运行。

```python
from anviltrace.predict import Predictor, example

forecast = Predictor()(example())
cell = forecast.cell(48, 48, level=133, length=3)
print(cell["point"][-1], cell["by"][-1], cell["run_by"][-1])
```

[Python 接口与模型组合](docs/api.md) · [九组研究权重](https://github.com/EeeEricxiao/anviltrace/releases/download/v0.2.0/anviltrace-0.2.0-models.zip)

## 技术实现与复核

[编码器与解码器](src/anviltrace/model.py)共有 712,787 个参数，预测回溯采样轨迹，把最近一帧三个尺度的类别直方图与局部分布混合。[时间模型](docs/rank.md)在保持逐帧概率和阈值顺序的同时，通过递推直接计算首次越线分布，无需模拟大量随机轨迹。[CUDA 算子](src/anviltrace/rank.cu)支持反向传播，[浏览器引擎](lab/engine.c)用 C 和 SIMD128 实现整套推理。

只安装 NumPy 就能检查已有研究记录，并重新生成图表进行比对。

```sh
python -m pip install numpy==2.4.6
python -m study.audit
python -m study.readout
python -m study.peak.audit
python -m study.peak.readout
python -m study.peak.web
python -m study.peak.crosscheck
```

上述命令检查数据一致性。重新训练、从原始数据重算原研究的 9,453 次预报与[后续研究的 5,502 次预报](docs/performance.md#replaying-the-three-periods-on-cpu)，以及跨平台核对的步骤见[复现指南](study/README.md)与[性能记录](docs/performance.md)。

## 使用范围与许可

项目仅用于历史研究，不提供实时天气预报或预警。阈值表示雷达垂直积分液态水含量（VIL）的编码值。每个格点取原始 4 × 4 像素内的最大值，无法直接换算成地面降雨量或危险程度。模型只给出单个格点的时间分布，不能直接计算整片区域至少一处越线的概率。两组数据均经过事件筛选，不能代表任意地点的日常天气。

代码与自行训练的权重采用 [MIT 许可证](LICENSE)。历史观测来自 Veillette、Samsi 和 Mattioli（2020）发布的 [SEVIR 数据集](DATA.md)。
