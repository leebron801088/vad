# Task for Codex

你现在是一个资深机器学习工程师和研究代码作者。请从零开始，为我完整实现一个“仅使用 ShanghaiTech 正常视频训练”的视频异常检测项目。要求代码可直接运行、结构清晰、训练与测试闭环完整、带配置文件、日志、测试脚本和文档。

---

## 1. 任务目标

实现一个 **normal-only / one-class / semi-supervised** 的视频异常检测系统，训练阶段严格只使用 **ShanghaiTech 数据集中的正常视频**。模型在训练阶段对于异常视频是未知的，不能使用任何异常视频、异常标签、伪异常视频、弱监督异常标签，也不能使用骨架特征、姿态估计特征或任何基于 skeleton 的分支。

测试阶段在 ShanghaiTech 测试集上进行异常检测评估，输出 **frame-level AUC**。

---

## 2. 方法设定（必须严格遵守）

请严格围绕以下理论构想实现，不要改成别的范式：

### 2.1 基础框架
- 使用 CLIP 视觉编码器提取视频帧特征
- 使用 CLIP 文本编码器提取文本特征
- 使用时序 Transformer 对视频帧特征进行建模，得到视频片段级表示
- 使用正常文本描述构建正常语义空间

### 2.2 训练约束
- 训练数据只有正常视频
- 视频与文本之间没有显式配对关系
- 设计 Top-K / Soft Top-K 伪正样本语义分配
- 训练目标是让正常视频靠近正常语义空间
- 可加入“异常文本描述”作为负语义约束，但必须明确：
  - 训练时不使用异常视频
  - 只允许使用文本级异常语义先验
- 推理时采用联合异常评分：

```python
anomaly_score = alpha * (1 - normality_score) + beta * abnormal_similarity_score
```

### 2.3 未来扩展方向（本次代码必须预留接口并给出初版实现）
- 语义流形约束：将离散正常文本锚点升级为连续正常语义流形，增强边界异常识别
- 时序事件演化网络：将时序模块从帧级聚合升级为事件演化建模，增强动态异常判别

---

## 3. 重要限制

### 3.1 必须禁止的内容
请不要使用以下任何内容：
- 异常视频训练
- 异常视频标签
- 弱监督异常标签
- 伪异常视频生成
- 合成异常视频
- skeleton / pose / human keypoints 特征
- 任何需要异常样本参与训练的视频监督信号

### 3.2 可允许的内容
- 仅使用正常视频训练
- 使用正常文本 prompt
- 使用异常文本 prompt 作为语义负约束，但不能引入异常视频监督

---

## 4. 交付目标

请完整生成一个可以直接运行的 Python 项目，包含：

- 数据集读取
- 文本 prompt 管理
- 模型定义
- 训练脚本
- 测试脚本
- 推理脚本
- AUC 评估
- 配置文件
- 日志与 checkpoint
- 单元测试或最小可运行 smoke test
- README
- requirements.txt

默认技术栈：
- Python 3.10+
- PyTorch
- torchvision
- open_clip_torch
- numpy
- scikit-learn
- pyyaml
- tqdm
- tensorboard
- einops

---

## 5. 数据设定

请假设 ShanghaiTech 数据集目录结构可配置，不要把路径写死。

项目必须支持：
- 从视频帧目录读取数据
- 或从预提取特征读取数据
- 训练集仅 normal-only 切片
- 测试集整段视频及逐帧标签评估
- 可配置 clip_len、stride、num_frames、sampling_rate 等参数

---

## 6. 需要实现的核心模块

### A. 数据模块
请实现：
- `ShanghaiTechDataset`
- 训练集 normal-only 切片
- 测试集视频片段滑窗读取
- 文本 prompt 加载器
- 支持 `normal_prompts.txt` 与 `abnormal_prompts.txt`

### B. 模型模块
请实现：
- CLIP visual encoder wrapper
- CLIP text encoder wrapper
- Temporal Transformer encoder
- Event evolution temporal encoder（初版，可用双分支设计：语义状态分支 + 动态差分分支）
- Video anomaly model 主模型

### C. 语义匹配模块
请实现：
- 相似度计算
- Top-K assignment
- Soft Top-K assignment
- normality score
- abnormal similarity score
- 语义流形约束模块（初版实现，可先用邻域保持 + 流形投影残差近似）
- 统一评分接口

### D. 损失函数
请实现：
- InfoNCE / 多正样本对比损失
- Soft Top-K 分布感知损失
- abnormal text repulsion loss
- manifold regularization loss
- temporal consistency / event evolution loss
- loss registry，便于配置开关

### E. 训练与评估
请实现：
- `train.py`
- `evaluate.py`
- `infer.py`
- 支持 tensorboard
- 自动保存 best checkpoint
- 输出 frame-level AUC
- 输出主要 ablation 指标

---

## 7. 工程要求

1. 项目必须可运行，不能只是伪代码
2. 每个模块都写清晰注释和 docstring
3. 每个关键函数加类型注解
4. 尽量避免把所有逻辑堆在一个文件
5. 给出至少一套默认配置，能够在小规模样本上跑通
6. 给出 mock test 或 smoke test，确保 import、forward、loss、train step、eval step 可执行
7. 优先保证工程完整性和可复现性，而不是追求极致性能
8. 训练阶段必须严格遵守：只使用正常视频
9. 如果某个理论设计缺少明确数学定义，请你做“工程上合理且可解释”的实现，并在 README 里明确说明
10. 不允许使用骨架特征、人体姿态、外部异常视频监督或伪异常视频生成

---

## 8. 语义流形约束的初版实现要求

请将“语义流形约束”实现为一个工程上合理的初版，包括：

1. 对正常文本特征构建 kNN 图
2. 对视频特征在正常文本空间中做局部重构或邻域保持
3. 定义 `manifold_residual = distance(video_embedding, manifold_projection(video_embedding))`
4. 将该 residual 作为正则项，同时在推理时纳入 anomaly score
5. 提供可替换实现：
   - knn manifold projection
   - weighted anchor reconstruction
   - Laplacian regularization

默认使用最简单、最稳定的一种实现。

---

## 9. 时序事件演化网络的初版实现要求

请将“时序事件演化网络”实现为一个可训练的双分支模块：

1. 语义状态分支：标准 temporal transformer，建模静态语义状态
2. 动态变化分支：基于相邻帧差分或 temporal delta token，建模变化趋势
3. 使用门控融合或 attention fusion 得到最终视频表示
4. 增加 temporal consistency / evolution loss
5. 保证该模块可以替换原始 temporal transformer

---

## 10. Prompt 文件要求

请创建并支持以下文件：
- `data/prompts/normal_prompts.txt`
- `data/prompts/abnormal_prompts.txt`

要求：
1. 使用英文 prompt，便于直接接入 CLIP / open_clip
2. 支持普通逐行读取
3. 支持按类别分组，允许使用以 `#` 开头的类别标题
4. prompt loader 需要忽略空行和注释行
5. 正常 prompt 只描述正常监控场景中的行人行为
6. 异常 prompt 只作为文本级异常语义先验，不能暗示异常视频训练

---

## 11. 目录与输出方式

请按以下顺序执行，不要跳步：

1. 先输出完整项目目录树
2. 再逐文件生成代码
3. 再补充 `requirements.txt`、`README.md`、`AGENTS.md`
4. 再补充 prompts 文件
5. 再补充一个最小可运行配置
6. 再补充 smoke test
7. 最后给出本地运行命令：
   - 安装依赖
   - 训练
   - 测试
   - 推理

---

## 12. 默认实现建议

- CLIP backbone 默认 `ViT-B/32` 或兼容小模型
- visual encoder 初始可冻结，时序模块可训练
- 文本特征可缓存
- 训练默认 clip-level sampling
- 测试时将片段分数聚合到逐帧分数
- frame-level AUC 使用 `sklearn.metrics.roc_auc_score`

---

## 13. README 必须包含

README 必须包含以下章节：
- 项目简介
- 方法概述
- 目录结构
- 环境安装
- 数据准备（ShanghaiTech）
- prompts 文件说明
- 训练命令
- 测试命令
- 推理命令
- 配置说明
- 当前实现与理论构想的对应关系
- 已知限制
- 后续改进方向

---

## 14. 最终必须交付

- 完整代码
- 目录结构
- 配置文件
- prompts 示例文件
- 运行说明
- 最小测试
- 后续扩展建议

---

## 15. 开发策略要求

请优先保证“工程闭环 + 可运行 + 可测试”。

如果某个模块的研究定义尚不完全明确：
- 不要跳过实现
- 不要只写伪代码
- 请做一个合理、可解释、可插拔的初版实现
- 并在 README 中说明哪些是“论文级理论构想”，哪些是“当前工程版近似实现”

---

## 16. 输出风格要求

请使用以下输出流程：

### 第一步
输出完整项目目录树 + 每个文件的职责说明

### 第二步
逐文件生成代码，优先顺序：
1. datasets
2. models
3. losses
4. engine
5. pipelines

### 第三步
补充：
- requirements.txt
- README.md
- AGENTS.md
- configs/*.yaml
- data/prompts/*.txt
- scripts/*.sh

### 第四步
补充 tests/ 下的 smoke tests，并检查：
- 所有 import 是否成立
- 模型 forward 是否可运行
- loss 是否返回标量
- train step / eval step 是否可 dry-run

### 第五步
给出一套最小可运行命令

---

## 17. 特别强调

训练阶段必须严格满足：
- 只使用 ShanghaiTech 正常视频
- 模型在训练阶段对异常视频未知
- 不允许任何异常视频参与训练
- 异常文本只作为文本先验
- 不涉及骨架

请按上述要求完整执行。
