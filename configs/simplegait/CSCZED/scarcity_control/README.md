# CSCZED 方案 B ｜ DeepGaitV2 单通道 GPS

本目录可放到 OpenGait 的 configs/simplegait/CSCZED/ 下。使用专用入口 run_control.py，原版 main.py 只按身份划分，无法应用这里的逐序列配对清单。无需覆盖 OpenGait 源文件。

## 在当前电脑运行

在 PowerShell 进入本目录。以下命令依次检查数据、验证一批数据、分别训练两组。audit 会列出缺失路径，训练与测试分开执行。

```powershell
Set-Location './configs/simplegait/CSCZED/scarcity_control'
.\local.cmd audit
.\local.cmd smoke 100 --batch 4 4
.\local.cmd smoke 50 --batch 4 4
.\local.cmd train 100 --batch 4 4
.\local.cmd train 50 --batch 4 4
```

local.cmd 使用已激活环境中的 Python。请通过 --root 指定实际数据根目录。

两份 YAML 继承已有 DeepGaitV2-GPS 的 8×8×30、44,000 步、20k/30k/40k 衰减、250 输出、P3D [1,1,1,1]。本机 8 GB 显卡仅验证过 4×4×30 的单步训练。--batch 4 4 改变每批身份数及每个身份的序列数，两个实验必须同时使用相同设置，报告按实际配置填写。移除 --batch 即按 YAML 执行，未验证 8×8 的显存需求。smoke 不保存正式权重，省略 --batch 时使用 2×2×8。两次训练从头开始，单卡种子为 0。默认只保存最终 44,000 步，已存在最终权重时拒绝覆盖。新实验可用相同的 --output-root 为两组另设输出根目录。

## 数据与通道

默认路径是 ./data/CSCZED/gps_pars_merged。结构为 人员ID/条件-traj_编号_1/视角/一个.pkl。合并输入按 [T,2,64,64] 读取，使用从 0 开始编号的第 0 通道。此配置假定通道 0 为 GPS，通道 1 为解析标签。SimpleGait 默认采用相反顺序，复用其合并输入时需要 --gps-channel 1。也支持 [T,H,W]、[T,1,H,W] 和通道在末尾的数组。单通道输入默认即 GPS。若另一个合并数据源顺序相反，加 --gps-channel 1。三个阶段使用相同模态定义。

单通道目录同构时，只需在上述命令后加 --root 指向对应根目录，例如下方路径仅作示例。只读清单中的序列，不复制 PKL。若单通道源的序列范围更广，默认仍按已冻结的匹配样本取数。

```powershell
.\local.cmd smoke 100 --batch 4 4 --root '../../../../data/CSCZED/gps_pars_merged'
```

## 真实配对统计

仅按身份、轨迹和视角配对，不使用识别分数。季节范围根据本项目编号和官方划分推定，训练取 191–218 与 TRAIN_SET 的交集，测试取 160–190 与 TEST_SET 的交集。使用不同采集版本时应核对季节编号范围。DE 是代码中 DK 的名称。

| 清单 | BP | MCL | HCL | 其他序列 | 合计 | 三方配对身份 |
|---|---:|---:|---:|---:|---:|---:|
| train_matched_100 | 547 | 547 | 547 | 11,763 | 13,404 | 23 |
| train_matched_50 | 274 | 274 | 274 | 11,763 | 12,585 | 23 |
| test_matched 目标 | 690 | 690 | 690 | 186 条图库 | 2,256 | 30 |

- 训练对照仅包含完整 BP、MCL、HCL 三元组。其他条件 NM、DE、TP、TBP、LCL 在两组完全相同。27 名候选中 198、202、203、217 无完整三元组，保留其他条件。008 仅有 BP，应用配对条件后没有训练序列，两组均实际训练 104 个身份。
- 50% 组从每个身份内抽取完整三元组。以 20261231 为种子，通过 SHA-256 排序稳定选取，对奇数余量按身份分摊，合计取上整 274/547，约 50.09%。身份集合不变。实验控制可用的独立序列数量，同时改变了目标条件在常规 TripletSampler 下的出现机会。结果不能单独证明身份数量或遮挡是唯一原因。
- reference_test.json 的 BP、MCL、HCL 路径来自 12 月 15 日保留的评测前期逐序列索引，仅使用身份、条件及视角字段。图库来自当前完整的 31×6 个 NM-traj_2_1 路径。168 只有图库，没有配对 probe。所有图库视角均保留 31 个身份。没有按预测结果筛选路径。
- 对每个条件分别计算 6×5 个有序跨视角对的 Rank-1，再对 30 个准确率等权平均。距离为各部件欧氏距离的均值，浮点数用 FP32，完全同距时按排序后的身份顺序取首个。这个秋冬配对子集的结果应独立列示，不能混入原 109 身份主表。

## 测试与结果

生成时还缺 141 个必需的测试文件，包括 MCL 56 条、HCL 85 条。请用 audit 核对当前数据并列出缺失路径。恢复真实原文件到原目录后执行下列命令。如果恢复文件单独存放，在 audit 和两条 test 命令后加 --supplement '实际恢复目录'。恢复目录同样从人员 ID 起组织，仅补缺，不替换已存在的文件。不要用其他帧或其他身份填补。缺失时会中止正式评测，不会缩减分母。训练不依赖这些测试文件。

```powershell
.\local.cmd audit
.\local.cmd test 100
.\local.cmd test 50
.\local.cmd compare
```

输出位于工程的 output/CSCZED/DeepGaitV2/DeepGaitV2_GPS_matched_100 和对应的 50 目录。train_run.json、test_run.json 记录合并配置、模型和清单摘要。matched_results.json 记录三项 Rank-1 和权重摘要，view_pairs.csv 记录每个视角对的正确数与分母。compare 检查两组配置并写出 paired_comparison.csv，差值按 100% 减 50% 计算，单位为百分点。

## 复核和重新生成

在含 NumPy 的环境执行 python verify.py，可验证嵌套关系、配对、身份、单通道及合并通道读取和合成评测。python protocol.py --root '数据根目录' --out '新的空目录' 可重新生成一份清单，与 splits/ 内的文件交叉核验。主程序使用已冻结的 splits/，不会随当前目录缺失情况重选测试集。生成时的统计保存在 splits/summary.json，实时状态以 audit 为准。
