# 面向大语言模型预训练的 AdamW 优化算法仿真实验代码

本仓库提供课程论文《面向大语言模型预训练的 AdamW 优化算法：解耦机制、非凸收敛性分析与 Mini-Llama 仿真验证》的配套仿真代码与原始实验日志。全部语言模型实验在单卡 **NVIDIA GeForce RTX 3060 Laptop GPU（6 GB 专用显存）** 上采用 BF16 混合精度与 FP32 主权重/优化器状态完成。

## 目录结构

```text
llama3-adamw-study/
|-- src/
|   |-- synthetic_exp.py     # 实验 1：1A l1 收敛率、1B 盒式约束与 KKT 残差、1C SwiGLU 7x7 解耦网格
|   |-- data_utils.py        # WikiText-2 自动下载预处理与独立 8,192 词表 BPE 分词器
|   |-- model_mini_llama.py  # 15.73M 参数 Mini-Llama 3（Pre-RMSNorm / RoPE / GQA / SwiGLU）
|   |-- optimizers.py        # AdamW / Adam-L2 / SGD+Momentum / Muon+AdamW 优化器实现
|   |-- train_mini_llama.py  # 实验 2、实验 3 训练与诊断主脚本（默认跳过已完成的训练）
|   \-- plot_figures.py      # 读取 results/*.csv，在本地生成插图
|-- results/                 # 全部正式实验 CSV 日志、model_spec.json 与定量汇总 JSON
|-- requirements.txt         # Python 依赖列表
\-- .gitignore
```

## 实验 2 核心结果速览（Mini-Llama 3，15.73M，WikiText-2，3 种子均值 ± 标准差）

| 优化器配置 | 最佳 Val PPL | 平均达优步数 | 末步训练损失 | 达 PPL <= 100 步数 | 峰值显存 |
| --- | :---: | :---: | :---: | :---: | :---: |
| AdamW（Llama 3 配置，$\lambda=0.1$） | `85.48 ± 0.40` | `983.3` | `2.6221 ± 0.0368` | `516.7` | `1.22 GB` |
| Adam-$L_2$（直接迁移 $\lambda=0.1$） | `592.42 ± 0.11` | `2000.0` | `6.3708 ± 0.0170` | 未达到 | `1.22 GB` |
| Adam-$L_2$（调优 $\lambda^*=10^{-4}$） | `82.25 ± 0.54` | `1150.0` | `2.7693 ± 0.0243` | `550.0` | `1.22 GB` |
| SGD+Momentum（$\eta=0.1$） | `98.17 ± 0.80` | `1983.3` | `3.7775 ± 0.0282` | `1616.7` | `1.16 GB` |
| Muon+AdamW（混合对照） | `81.43 ± 0.60` | `866.7` | `2.1575 ± 0.0573` | `450.0` | `1.18 GB` |

## 快速复现

实验 2、3 默认启用 `--resume`。主 CSV 的末步达到目标步数时跳过该次训练，未完成的训练从头开始。仓库已附完整日志，如需重新训练，请先备份 `results/`，再为对应训练命令追加 `--no-resume`，同名日志会被覆盖。

```bash
pip install -r requirements.txt

# 1. 实验 1：合成非凸数值验证与 SwiGLU 7x7 解耦网格（约 1 分钟）
python src/synthetic_exp.py

# 2. 实验 2 与实验 3：Mini-Llama 3 缩微预训练对比与消融（缺失 data/ 时自动下载 WikiText-2）
python src/train_mini_llama.py --mode exp2_main --sgdm-lr 0.1 --muon-lr 0.01 --cooldown 15
python src/train_mini_llama.py --mode exp2_adaml2_tuned --cooldown 10
python src/train_mini_llama.py --mode exp3_wd --cooldown 15
python src/train_mini_llama.py --mode exp3_spike --cooldown 15
python src/train_mini_llama.py --mode exp3_ablation --cooldown 15

# 3. 汇总全部定量指标并导出 6 组矢量 PDF 插图（< 10 秒）
python src/plot_figures.py
```
