# tailor

**把分发来的机器人数据集精炼为可直接训练的数据。**

[![CI](https://github.com/XBR-1111/tailor/actions/workflows/ci.yml/badge.svg)](https://github.com/XBR-1111/tailor/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/mypy-checked-blue)](https://mypy-lang.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

[English](README.md) | 简体中文

tailor 是面向机器人学习数据集（LeRobot **v2.0 / v2.1 / v3.0**）的数据精炼流水线：

- **Accept（验收）**——对分发来的数据集做入库检验：格式版本合规、元数据与数据一致（"货对不对板"）、传输完整性、维度与统计快照对齐训练配置
- **Cut（裁剪）**——episode 级过滤（帧级问题升级为整条剔除，保住 action chunk 的连续性）
- **Sew（缝制）**——只做确定性清洗：时戳重建、统计重算。配方还可选择将视频重编码为 H.264
- **Re-check（复检）**——清洗产物必须重新通过整套验收才算出厂
- **Register（登记）**——血缘台账：源版本、剔除了哪些 episode 及原因、配方 hash

配方用声明式 YAML 存进 git；每个数据集可复现、可审计。

*tailor-made datasets for your training.*（为你的训练量身裁衣）

## 采集现场复核

当前开发分支提供 17 个命令和 26 项验收检查。在本分支执行 `uv sync --locked` 后，用 `uv run tailor` 运行下方示例。参见[本机性能实测](docs/performance.md)。

先查看整批任务覆盖和长时间静止片段，再打开单条轨迹，联动查看多路视频、状态和动作。标记保留、待复核或建议重采，导出 JSON 后可和验收结果一起生成 Excel 清单。

```bash
tailor coverage ./source --labels examples/labels.csv --quotas examples/quotas.json
tailor idle ./source --json > idle.json
tailor view ./source --episode 0 --html player.html --report idle.json
tailor rework ./source --marks review-0.json --output review.xlsx
```

对齐检测用 `tailor alignment`。请按实测的传感器通道、LED 位置和事件时间窗调整配置。静止不等于无效，工具不会自动裁剪或重采。[配置与使用说明](docs/cli.md#field-workflows)

## 在当前源码分支试用新功能

```bash
uv run tailor batch ./day1 ./day2 --jobs 2 --io-timeout 120 --json
uv run tailor check ./source -p examples/video-review.yaml --html review.html
uv run tailor sync examples/events.csv --reference ego --tolerance-ms 20
```

批量检查会保留每份数据的结果。复核页面可按相机、轨迹和异常类型搜索，并跳到本机视频的对应时间。
频闪检测只筛查整帧周期性亮度波动。同步示例使用合成事件，20 毫秒仅供演示。
将 [配方示例](examples/prepare.yaml) 复制到数据目录旁，修改输入输出路径后运行
`uv run tailor run prepare.yaml` 预览。加 `--apply` 才会向新目录写入清洗和重编码结果。
重建时间戳会丢失原始采样间隔，重编码也可能降低画质。请按需删除相应配置。
详见 [命令说明](docs/cli.md)。

### 视频越界时先检查是否有未引用的文件

如果最后一条轨迹指向视频结尾之外，先用 `uv run tailor relink ./source` 验证候选文件。
再用 `uv run tailor inspect ./source --episode 37 --candidate --html proposed.html`
对照各路相机画面和动作记录。将 37 换成实际轨迹编号。确认内容后，
`uv run tailor relink ./source --apply -o ./recovered` 会在新副本中修正引用并复检。
原始视频保持不变。详情见 [适用条件与复现示例](docs/cli.md#relink)。

## 快速上手

```bash
pip install lerobot-tailor
# 或跟踪 main 分支：pip install git+https://github.com/XBR-1111/tailor

tailor check /path/to/lerobot/dataset
tailor check dataset.zip                # zip 归档（自动剥掉包裹层目录）
tailor check lerobot/unitreeh1_fold_clothes   # HF repo id：meta 预检，不下载全量
tailor check lerobot/... --full               # 下载全部数据，运行已启用的检查
```

**在当前源码分支预检大目录**，运行 `uv run tailor check /path/to/dataset --metadata-only --json`。
预检只看元数据。要检查帧和视频，去掉 `--metadata-only`。在慢速共享盘上可加
`--io-timeout 120`，超时退出码为 124。JSON 的 `scope` 字段记录检查范围和加载的轨迹数。

```
┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━┓
┃ check             ┃ status ┃ detail       ┃
┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━┩
│ info_json         │  PASS  │              │
│ codebase_version  │  PASS  │ v3.0         │
│ fps               │  PASS  │ 50           │
│ episodes_metadata │  PASS  │ 38 episodes  │
│ episode_files     │  PASS  │              │
│ total_frames      │  PASS  │ 19000        │
│ episode_lengths   │  PASS  │              │
│ task_indices      │  PASS  │ 1 task       │
│ state_action_dims │  PASS  │              │
│ nan_inf           │  PASS  │              │
│ timestamps        │  PASS  │              │
└───────────────────┴────────┴──────────────┘
ACCEPTED  ·  11 passed, 0 warn, 0 failed  ·  11 skipped (meta-only run)
```

远程模式默认只下载 `meta/*`（几 MB），跳过依赖数据和视频文件的检查。检查本地数据集
或用 `--full` 检查远程数据集时，必需文件缺失、抽查到的 Parquet 无法读取都会导致拒收。
下载缓存在 `~/.cache/tailor-hf/`。

退出码让它可以直接当 CI 门禁用：**0** 收货 · **1** 拒收 · **2** 不可读（`--fail-on-warn`
让 WARN 也以 1 退出）。`--json` 输出机器可读结果；`--markdown report.md` 写出可贴
PR / dataset card 的报告。检查进度写到 stderr。`--max-episodes N` 最多加载 N 个
episode 的 Parquet 帧数据，默认从尾部取样（`--sample last`）。全量元数据和视频检查仍会运行。
使用 `--fail-on-skip` 时，有跳过的检查会以 3 退出。
`--io-timeout SECONDS` 设置整次检查的时限，包含输入加载，超时以 124 退出。

复查指定轨迹时，可以直接列出编号。下面的命令只对第 0、17、37 条轨迹做深度视频检查，
仍会检查全局元数据、视频文件和视频流。把缓存放在数据集外，再次运行时可以复用视频测量值。
修改判定阈值后，Tailor 会用新阈值重新判断。详见 [命令说明](docs/cli.md#check)。

```bash
tailor check ./dataset --episodes 0,17,37 -p examples/video-review.yaml --cache-dir ./review-cache
```

## Filter——Cut（裁剪）工序

`tailor filter` 用 lerobot 官方 `delete_episodes` 引擎重写数据集、剔除不要的
episode（产物天然保持格式兼容——parquet、视频、stats 一致性重建）。产物
**自动重新验收**，verdict 直接打印。

```bash
# 显式剔除（比如报告里点名的坏 episode）
tailor filter /data/ds --drop-episodes 5,17,23 -o /data/ds_clean

# 由验收驱动：剔除 FAIL 级检查能定位到的 episode（--drop-warn 连 WARN 一起）
tailor filter /data/ds --from-check --dry-run --json
tailor filter /data/ds --from-check --drop-warn

# 规则式
tailor filter /data/ds --min-length 100        # 短于你的 policy 窗口
tailor filter /data/ds --dedupe                # 逐字节相同的轨迹，保留第一个
```

需要 `pip install 'lerobot-tailor[lerobot]'`（验收本体保持零重依赖）。当前支持 v3.0。
每次剔除都打印原因——不做静默删除。

用 `--dry-run` 预览完整筛选计划，加 `--json` 可保存结果或交给 CI 读取。
只预览时，安装基础包即可。

`--from-check` 使用检查项定位到的完整 episode 名单，报告只展示部分示例。共享视频
分片内，超出文件时长的区间可以定位到具体 episode。如果规则选中了全部 episode，
命令会在写出结果前报错退出。

## 用 YAML 复跑验收和筛选

[Unitree 配方](examples/unitree.yaml)固定了公开数据集版本，验收和复验用同一套规则。
首次运行会下载完整数据集。选择写盘前，可以先看每段的保留或剔除计划。

```bash
tailor run examples/unitree.yaml --json
tailor run examples/unitree.yaml --apply --json
```

执行会剔除片段的配方时，安装 `lerobot-tailor[lerobot]`。参数与输出见[命令文档](docs/cli.md#run)。

## Clean——确定性修复

`tailor clean` 按 `frame_index / fps` 修复时间戳，再用修复后的 Parquet 值重算
`meta/stats.json`，并保留视频等未处理特征的统计。已有的数值分位数会精确重算，
多分片数据会占用临时磁盘空间。默认预览修复。`--apply` 会先把被
替换的文件备份到数据集外的 `<dataset>_pre_clean/`，修复后自动复检。拒收时退出码为 `1`。

```bash
tailor clean /data/ds            # dry-run：只报告会改什么，不写盘
tailor clean /data/ds --apply    # 修复 + 备份 + 自动 re-check
```

## Register——血缘台账

每次 `filter` 和 `clean --apply` 都会向数据集内的 `meta/tailor_ledger.jsonl`
追加一条事件，**加工履历跟着数据走**：filter 在产物里写下出身记录（来源指纹、
剔除了哪些 episode 及原因），clean 追加它重写了什么。

```bash
tailor provenance /data/ds_filtered
# 2026-10-31T02:37:45+00:00  filter  from raw (b6b8be2337b9aae4, 38 eps) -> dropped 1: ep37 (explicit --drop-episodes)
# 2026-10-31T02:37:47+00:00  clean   rewrote ['meta/stats.json']
```

`check` 永不写盘——验收是只读操作。指纹是结构级的（episode 元数据 + 数据文件
大小），用于识别身份，不是密码学证明。

## 当 CI 门禁用

`tailor check` 的设计位置就是别人的 CI：退出码是契约（**0** 收货 / **1** 拒收 /
**2** 不可读），`--json` 给机器、`--markdown` 给人看。仓库自带一个可复用
workflow，你的流水线一行就能对数据集设门禁：

```yaml
# your-repo/.github/workflows/dataset-quality.yml
jobs:
  check-dataset:
    uses: XBR-1111/tailor/.github/workflows/tailor-check.yml@v0.14.1
    with:
      dataset: lerobot/unitreeh1_fold_clothes   # HF repo id、本地路径或 .zip
      fail-on-warn: false
```

数据集被拒则 job 变红；markdown 报告进 run 的 artifacts。引用请 pin 到
tag；`check` 是只读操作，不会写数据集。

## 可配置的验收 profile

什么算合格，每个机器人、每个任务、每种训练配置都不一样。profile（YAML
存进 git——就是你的数据 SLA，有版本历史、可审计）按检查项覆盖阈值与
severity；tailor 是执行它的引擎：

```yaml
# my_requirements.yaml
checks:
  codebase_version:
    allowed: [v2.1]     # 本组只收 v2.1
  fps:
    allowed: [30, 50]   # 硬件实际帧率
  episode_lengths:
    min: 100            # policy window 需要余量
    severity: fail      # 短 episode 在这里是硬拒收
  timestamps:
    spacing_tolerance: 0.2
```

```bash
tailor check /data/dataset --profile my_requirements.yaml
```

任意检查项的 WARN/FAIL 可以互相重映射；任意检查项也可以用
`enabled: false` 整体关掉（显示为 SKIP 并注明来自 profile——不执行，
也不会给 `--from-check` 贡献任何 episode）。profile 里出现未知的检查名或
配置键会立刻报错——需求文件里的 typo 不能静默地保留一个你想改掉的默认值。

完整参考：[每个可调参数与默认值](docs/configuration.md)
· [每条检查的判定逻辑与坏数据复现](docs/checks.md)
· [全部命令与参数](docs/cli.md)。

## 26 条验收检查

| 检查项 | 抓什么问题 |
| --- | --- |
| info_json | meta/info.json 缺失或不是合法 JSON |
| codebase_version | 格式版本不在 v2.0/v2.1/v3.0 支持范围内 |
| fps | fps 非正数或异常偏小 |
| episodes_metadata | episode 元数据缺失或不可解析 |
| episode_files | Parquet 缺失或无法读取、v3 分片归属和轨迹顺序 |
| total_frames | 声明的总帧数 ≠ 各 episode 长度之和 |
| episode_lengths | 长度为零/负数；过短的 episode（会破坏 chunk 采样） |
| task_indices | task 引用越界；声明的任务数与实际不符 |
| state_action_dims | 已声明的 state 或 action 缺列，或维度与声明不符 |
| nan_inf | 数值特征列出现 NaN 或无穷大（配套 `<列>_mask` 标明这些帧无效时降为 WARN） |
| timestamps | 时戳非单调；帧间隔偏离 1/fps 超过 10% |
| stats_recompute | 声明的 stats.json mean/std 与重算值漂移超标 |
| action_quality | frozen（连续相同 action）；某一 action 维持续钉在声明范围边界；超过 k·σ 的突变跳变 |
| video_files | 声明的视频流在磁盘上缺失（v2 按每集文件、v3 按分片指针查）；v3 孤儿分片 FAIL，被引用分片的转码备份（`file-000.pts_orig.mp4`）只 WARN |
| video_streams | 视频不可解码；帧数与 episode 长度不符；分辨率与声明 shape 不符；容器 fps 与声明 fps 不符；头声明时长与可解码内容不符（录制中断）；首帧晚于 episode 声明起点（mp4 edit list 偏移）；旋转元数据；隔行扫描流 |
| video_black | 开头/结尾黑屏——镜头盖没摘、相机没启动（每个文件只解码首尾少量帧；`tail_frames: 0` 跳过慢速的尾帧 seek） |
| video_content | **深度扫描，默认关闭**：全解码每个视频，抓冻结帧（双门限：近似重复段 + ≥25% 位级相同）、中段黑屏、镜头遮挡、过曝、持续模糊（相对数据集 baseline 的 Laplacian，排除运动帧）。profile 里写 `video_content: {enabled: true}` 开启。加上 `flicker_enabled: true`，检查整帧周期性明暗变化 |
| video_sync | 比较 v3 各相机同一条轨迹的片段时长，允许各分片有不同的时间原点 |
| zero_variance | 永不变化的维度（std < eps）：归一化会除零 |
| schema_consistency | 跨 episode 的列集/dtype 漂移 |
| index_column | 核对全局帧编号及 v3 每条轨迹的起止行号 |
| frame_continuity | 丢帧（行数 vs 声明长度、frame_index 有洞） |
| training_readiness | 配置后，帧数小于或等于 `chunk_size` 的 episode 验收失败 |
| portability | symlink（传输即断）、data/ 里的杂散文件、意外的顶层条目（`allowed_extra` 可放行 `layout.yaml` 这类派生文件） |
| duplicate_episodes | 转为 float64 后跨 episode 完全相同的 state/action 轨迹 |
| splits | 声明的各 split episode 区间重叠（train/eval 泄漏） |

已在真实分发数据集上跨全部三种受支持格式验证——v3.0（921 MB 的
`lerobot/unitreeh1_fold_clothes`）与 v2.1、v2.0 双版本的 pusht（206 集）、
xarm_lift_medium_image（800 集）、utaustin_mutex（1500 集 / 36.2 万帧 / 1.4 GB，
整轮检查约 3 秒），全部经 `@ref` 语法检查（main 永远指向最新格式）。过程中
抓到真问题：utaustin 6 个 episode 的 frozen action（最重：ep180 连续 12 帧相同
动作）、pusht v2.0 的 3 个 episode 动作贴边界。v2 轮还揪出并修复了一个布局
bug——所有 v2.x 数据集的视频文件被误报缺失（合成 fixture 带着同样的错误布局，
真实数据抓住了 fixture 抓不住的东西）。

另在一个真实的 921 MB 分发数据集（`lerobot/unitreeh1_fold_clothes`，38 episodes / 1.9 万帧 / 双目相机）上验证，配合注入坏数据的确定性合成 fixture——每种坏数据都被至少一条测试抓住，两种格式版本各验一遍。这个真实数据集自身带着两个被 tailor 首跑就抓到的问题：一个 action 维贴边界 29 帧（gripper 夹住叠好的衣服，WARN 级）；以及一处真实的元数据缺陷——`cam_left` 的 episode 分片指针全部指向 `file-000.mp4`，但它的 500 帧实际躺在无人引用的 `file-001.mp4` 里。已用官方读取器验证：`LeRobotDataset` 加载正常，但 episode 37 的所有帧都抛 `IndexError`（视频索引封顶 18500）——训练只要采到最后一个 episode 就崩。

## 性能

在仓库根目录运行 `uv run python scripts/bench.py --dataset /path/to/dataset --repeat 5`。
脚本只读本地数据，预热一次后报告 5 次耗时的中位数。可分别看加载、验收、两者合计、
同一目录自比较和血缘查询。计时不含 Python 启动。比较两个版本时，请核对加载的帧数和检查结果。

## 状态

26 条验收检查（含视频纵深）、`filter` / `clean` / 血缘台账、
`diff` 与 `datasheet`、`docs/` 下的完整参考文档。路线图按优先级排列：

**验收纵深**——已完成到视频内容扫描（可选的全解码：冻结帧、镜头遮挡、模糊、中段黑屏）。

**流水线闭环——Cut/Sew/Re-check/Register：**

- ~~`filter`~~ 已交付（见上）：显式 / 规则式 / 验收驱动剔除、去重，构建于官方 `delete_episodes`，自动 re-check
- ~~`clean`~~ 已交付（见上）：stats 重算 + 时戳重建，先 dry-run
- ~~血缘台账~~ 已交付（见上）：append-only，随数据集走
- ~~`diff` / `datasheet`~~ 已交付（v0.10.0）：版本对比与交付单
- ~~YAML 配方~~ 已交付（v0.14.0）：固定输入版本、预览筛选计划、复验后写出

生态参照：lerobot-doctor（诊断，已进官方 dataset visualizer）、Calibra（episode 处置建议）。tailor 的定位是**验收门禁 + 可执行的流水线**——verdict + 退出码当 CI 门，然后是带血缘的确定性精炼，不做又一份报告。
