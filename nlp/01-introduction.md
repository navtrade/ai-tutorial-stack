# NLP 导论与环境准备

> 本文对应大模型技术课程 NLP 部分的前两章：**NLP 导论**、**环境准备**。作为整个 NLP 教程的起点，先建立任务全景，再把后续实验要用的环境一次性装好。

## 一、NLP 导论

### 1. 什么是 NLP

自然语言处理（Natural Language Processing，NLP）是人工智能领域的一个重要分支。自然语言指人类日常使用的语言（如中文、英文），NLP 的目标是让计算机“理解”或“使用”这些语言。

### 2. 常见任务

自然语言处理包含多个典型任务，主要可分为以下几类。

#### 文本分类

对整段文本进行判断或归类。

常见应用：情感分析（判断评价是正面还是负面）、垃圾邮件识别、新闻主题分类等。

![文本分类任务示意](../public/images/nlp/chapter-01/nlp-01.png)

#### 序列标注

对一段文本中的每个词或字打上标签。

常见应用：命名实体识别，找出人名、地名、手机号码等。

![序列标注任务示意](../public/images/nlp/chapter-01/nlp-02.png)

#### 文本生成

根据已有内容生成新的自然语言文本。

常见应用：自动写作、摘要生成、智能回复、对话系统等。

![文本生成任务示意](../public/images/nlp/chapter-01/nlp-03.png)

#### 信息抽取

从文本中提取出结构化的信息。

常见应用：给出一段文本和一个问题，从中抽取答案。

![信息抽取任务示意](../public/images/nlp/chapter-01/nlp-04.png)

#### 文本转换

将一种文本转换为另一种形式。

常见应用：机器翻译、摘要生成等。

![文本转换任务示意](../public/images/nlp/chapter-01/nlp-05.png)

### 3. 技术演进历史

#### 规则系统阶段

20 世纪 50 年代至 80 年代初，自然语言处理主要依赖人工编写的语言规则，这些规则由语言学家和程序员手动制定。这一阶段的代表系统有早期的机器翻译系统（如 Georgetown-IBM 实验）和 ELIZA 聊天机器人。这类系统在特定领域表现良好，但缺乏通用性，扩展性差，对语言的复杂性处理有限。

- **Georgetown-IBM 实验**：1954 年进行，由乔治城大学和 IBM 联合开发，实验演示了将 60 多个俄语句子完全自动翻译成英语。

  ![Georgetown-IBM 实验](../public/images/nlp/chapter-01/nlp-06.png)

- **ELIZA 聊天机器人**：1966 年由约瑟夫·魏岑鲍姆（Joseph Weizenbaum）开发，目标是模拟一位心理医生，模仿“倾听式对话”，是世界上最早的聊天机器人。

  ![ELIZA 聊天机器人](../public/images/nlp/chapter-01/nlp-07.png)

#### 统计方法阶段

90 年代，随着计算能力的提升和语料资源的积累，统计方法逐渐成为主流。通过对大量文本数据进行概率建模，系统能够“学习”语言中的模式和规律。典型方法包括 n-gram 模型、隐马尔可夫模型（HMM）和最大熵模型。这一阶段标志着从“专家经验”向“数据驱动”方法的转变。

- **N-gram 模型**：一种基于统计的方法，用于预测一个词在给定前几个词之后出现的可能性，是自然语言处理中最早出现的语言建模方法之一。

  核心思想是一个词出现的概率只取决于它前面 N-1 个词。例如 Bigram（2-gram）模型假设每个词只与它前面的一个词有关；Trigram（3-gram）模型则考虑前两个词。

  ![N-gram 模型](../public/images/nlp/chapter-01/nlp-08.png)

#### 机器学习阶段

进入 21 世纪，NLP 技术逐步引入传统机器学习方法，如逻辑回归、支持向量机（SVM）、决策树、条件随机场（CRF）等。这些方法在命名实体识别、文本分类等任务上表现出色。在此阶段，特征工程成为关键环节，研究者需要设计大量手工特征来提升模型性能。该阶段的特点是学习算法更为复杂，模型泛化能力增强。

- **基于词袋模型与逻辑回归的文本分类示例**

  ![词袋模型与逻辑回归](../public/images/nlp/chapter-01/nlp-09.png)

词袋模型通过统计词频来表示文本，虽直接且简单，但它有一个明显的局限——完全忽略了词语的顺序。

例如，如下两条完全相反的评论：

- 评论 A：“服务很好但味道差劲”
- 评论 B：“味道很好但服务差劲”

分词后结果分别是：

```text
评论A：["服务", "很", "好", "但", "味道", "差劲"]
评论B：["味道", "很", "好", "但", "服务", "差劲"]
```

很明显，这两条评论在词袋模型中的特征向量是完全相同的。

为了解决这个问题，引入了 n-gram。n-gram 将相邻的 n 个词作为一个整体来建模，这样就能保留一部分词序信息。比如使用 trigram（3-gram），上述两条评论就会变为：

```text
评论A：["服务很好", "很好但", "好但味道", "但味道差劲"]
评论B：["味道很好", "很好但", "好但服务", "但服务差劲"]
```

其在词袋模型中的特征向量也就能够区分开了。

#### 深度学习阶段

自 2010 年代中期开始，深度学习在 NLP 中迅速崛起。基于神经网络的模型 RNN、LSTM、GRU 等，取代了传统手工特征工程，能够从海量数据中自动提取语义表示。随后 Transformer 架构的提出极大提升了语言理解与生成的能力，深度学习不仅在精度上实现突破，也推动了预训练语言模型（如 GPT、BERT 等）和迁移学习的发展，使 NLP 技术更通用、更强大。

- **RNN（Recurrent Neural Network）**

  ![RNN](../public/images/nlp/chapter-01/nlp-10.png)

- **LSTM（Long Short-Term Memory）**

  ![LSTM](../public/images/nlp/chapter-01/nlp-11.png)

- **GRU（Gated Recurrent Unit）**

  ![GRU](../public/images/nlp/chapter-01/nlp-12.png)

- **Transformer**

  ![Transformer](../public/images/nlp/chapter-01/nlp-13.png)

## 二、环境准备

### 1. 创建 conda 环境

终端输入如下命令，创建项目的虚拟环境，并指定 Python 版本：

```bash
conda create -n nlp python=3.12
```

激活该虚拟环境：

```bash
conda activate nlp
```

### 2. 安装所需依赖

本课程依赖以下软件和库：

- **pytorch**：深度学习框架，主要用于模型的构建、训练与推理。
- **jieba**：高效的中文分词工具，用于对原始中文文本进行分词预处理。
- **gensim**：用于训练词向量模型（如 Word2Vec、FastText），提升模型对词语语义关系的理解。
- **transformers**：由 Hugging Face 提供的预训练模型库，用于加载和微调 BERT 等主流模型。
- **datasets**：Hugging Face 提供的数据处理库，用于高效加载和预处理大规模数据集。
- **TensorBoard**：可视化工具，用于展示训练过程中的损失函数、准确率等指标变化。
- **tqdm**：用于显示进度条，帮助实时监控训练与数据处理的进度。
- **Jupyter Notebook**：交互式开发环境，用于编写、测试和可视化模型代码与实验过程。

安装命令如下。

#### 安装 PyTorch

使用 `nvidia-smi` 查看 CUDA 版本，并根据其版本选择 PyTorch 版本进行安装：

```bash
pip3 install torch --index-url https://download.pytorch.org/whl/cu128
```

::: tip
如果你的机器没有 NVIDIA 显卡，或 CUDA 版本不同，请到 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择对应命令，不要直接照抄上面的 `cu128` 源。
:::

#### 安装其余依赖

其余依赖安装最新版本即可：

```bash
pip install jieba gensim transformers datasets tensorboard tqdm jupyter
```
