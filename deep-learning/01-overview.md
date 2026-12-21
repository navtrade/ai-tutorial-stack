# 深度学习概述与神经网络基础

> 本文对应大模型技术课程深度学习部分的前两章：**深度学习概述**、**神经网络基础**。从“什么是深度学习”出发，一路走到能手写前向传播代码。

## 一、深度学习概述

### 1. 深度学习简介

深度学习作为机器学习的一个分支，专注于使用多层神经网络（深度神经网络）来建模和解决问题。

人脑中有很多相互连接的神经元，当大脑处理信息时，这些神经元之间通过电信号和化学物质相互作用，在大脑的不同区域之间传递信息。神经网络使用人工神经元模仿这种生物现象，这些人工神经元由称为节点的软件模块构成，使用数值计算来进行通信和传递信息。

![深度学习与神经网络](../public/images/dl/chapter-01/dl-01.png)

![人工神经元示意](../public/images/dl/chapter-01/dl-02.png)

### 2. 深度学习的特点

- 使用多层神经网络，能够自动提取数据的多层次特征。
- 适合处理非结构化数据，如图像、音频、文本等。
- 依赖大量数据和计算资源，训练时间较长。
- 模型复杂，通常被视为“黑箱”，解释性较差。

### 3. 深度学习应用场景

- **金融服务**：预测分析、推荐股票的算法交易、评估贷款审批的业务风险、检测欺诈行为，并帮助管理信贷和投资组合。
- **媒体和娱乐**：从网上购物到流媒体服务，跟踪用户活动及开发个性化推荐。
- **客户服务**：聊天机器人、虚拟助手和拨入式客户服务门户网站利用语音识别等工具。
- **医疗卫生**：通过图像识别应用和深度学习技术，医学影像专家可以利用数字化的医疗记录和医学影像数据来支持和改进医学诊断过程，提供更精确和高效的医疗服务。
- **工业自动化**：在工厂和仓库中，自动检测人或物体何时处于机器的安全距离之外，或协助质量控制及预测性维护。
- **自动驾驶汽车**：训练汽车检测停车标志、红绿灯、人行横道和行人等对象。
- **航空航天和军事**：在监控的大片地理区域中检测物体，从远处识别需要关注的区域，并验证安全或不安全区域。
- **执法**：语音识别、计算机视觉和自然语言处理（NLP）有助于分析大量数据，从而节省时间和资源。

## 二、神经网络基础

### 1. 神经网络的构成

在生物体中，神经元是神经系统最基本的结构和功能单位。

神经元从树突接收其它神经元细胞发出的电化学刺激脉冲，这些脉冲叠加后，一旦强度达到临界值，这个神经元就会产生动作电位，沿着轴突发送电信号。

轴突将刺激传到末端的突触，电信号触发突触上面的电压敏感蛋白，把一个内含神经递质的小泡（突触小体）推到突触的膜上，从而释放出突触小体中的神经递质。这些化学物质会扩散到其它神经元的树突或轴突上。

![生物神经元结构](../public/images/dl/chapter-02/dl-03.png)

#### 基本概念和结构

人工神经网络（Artificial Neural Network，ANN）简称神经网络（NN），是一种模仿生物神经网络结构和功能的计算模型。大多数情况下人工神经网络能在外界信息的基础上改变内部结构，是一种自适应系统（adaptive system），通俗地讲就是具备学习功能。

![神经元结构](../public/images/dl/chapter-02/dl-04.png)

人工神经网络中的神经元，一般可以对多个输入进行加权求和，再经过特定的“激活函数”转换后输出。

![多层神经网络](../public/images/dl/chapter-02/dl-05.png)

使用多个神经元就可以构建多层神经网络：最左边的一列神经元都表示输入，称为**输入层**；最右边一列表示网络的输出，称为**输出层**；输入层与输出层之间的层统称为**中间层（隐藏层）**。

相邻层的神经元相互连接（图中下一层每个神经元都与上一层所有神经元连接，称为**全连接**），每个连接都会有一个**权重**。

神经元中的信息逐层传递（一般称为**前向传播 forward**），上一层神经元的输出作为下一层神经元的输入。

#### 复习感知机

我们先复习一下在机器学习部分学习过的感知机。

感知机（Perceptron）是二分类模型，接收多个信号，输出一个信号。感知机的信号只有 0、1 两种取值。下图是一个接收两个输入信号的感知机的例子：

![两个输入信号的感知机](../public/images/dl/chapter-02/dl-06.png)

x1、x2 是输入信号，y 是输出信号，w1、w2 是权重，○ 称为神经元或节点。输入信号被送往神经元时，会分别乘以固定的权重。神经元会计算传送过来的信号的总和，只有当这个总和超过某个界限值时才会输出 1，也称之为神经元被激活。

```text
y = 0    b + w1*x1 + w2*x2 <= 0       （2.1）
y = 1    b + w1*x1 + w2*x2 >  0
```

这里将界限的阈值设为 0。除了权重 w1、w2 之外，还可以增加一个参数 b，被称为**偏置**。

![带偏置的感知机](../public/images/dl/chapter-02/dl-07.png)

感知机的多个输入信号都有各自的权重，这些权重发挥着控制各个信号重要性的作用，权重越大，对应信号的重要性越高。偏置则可以用来控制神经元被激活的容易程度。

#### 引入激活函数

可以看出，式（2.1）中包含了两步处理操作：首先按照输入各自的权重及偏置，计算出一个加权总和；然后再根据这个总和与阈值的大小关系，决定输出 0 还是 1。

如果定义一个函数：

```text
h(x) = 0    x <= 0       （2.2）
h(x) = 1    x >  0
```

那么式（2.1）就可以简化为：

```text
y = h(b + w1*x1 + w2*x2)  （2.3）
```

为了更明显地表示出两个处理步骤，可以进一步写成：

```text
a = b + w1*x1 + w2*x2      （2.4）
y = h(a)                   （2.5）
```

这里，我们将输入信号和偏置的加权总和记作 a。

![带激活函数的神经元](../public/images/dl/chapter-02/dl-08.png)

h(x) 可以将输入信号的加权总和转换为输出信号，起到“激活神经元”的作用，所以被称为**激活函数**。

### 2. 激活函数

#### 激活函数的作用

激活函数是连接感知机和神经网络的桥梁，在神经网络中起着至关重要的作用。

如果没有激活函数，整个神经网络就等效于单层线性变换，不论如何加深层数，总是存在与之等效的“无隐藏层的神经网络”。激活函数必须是非线性函数，也正是激活函数的存在为神经网络引入了非线性，使得神经网络能够学习和表示复杂的非线性关系。

#### 阶跃（Binary step）函数

之前的感知机中，式（2.2）表示的 h(x) 就是最简单的激活函数，它可以为输入设置一个“阈值”；一旦超过这个阈值，就切换输出（0 或者 1）。这种函数被称为“阶跃函数”。

```text
f(x)  = 0,  x < 0
        1,  x >= 0
f'(x) = 0
```

![阶跃函数](../public/images/dl/chapter-02/dl-09.png)

阶跃函数的导数恒为 0。

阶跃函数可以用代码实现如下：

```python
def step_function(x):
    if x > 0:
        return 1
    else:
        return 0
```

这里的 x 只能取一个数值（浮点数）。如果我们希望直接传入 NumPy 数组进行批量化的操作，可以改进如下：

```python
def step_function(x):
    return np.array(x > 0, dtype=int)
```

#### Sigmoid 函数

```text
f(x)  = 1 / (1 + e^(-x))
f'(x) = f(x) * (1 - f(x))
```

![Sigmoid 函数](../public/images/dl/chapter-02/dl-10.png)

Sigmoid（也叫 Logistic 函数）是平滑的、可微的，能将任意输入映射到区间 (0, 1)。常用于二分类的输出层。但因其涉及指数运算，计算量相对较高。

Sigmoid 的输入在 [-6, 6] 之外时，其输出值变化很小，可能导致信息丢失。

Sigmoid 的输出并非以 0 为中心，其输出值均大于 0，导致后续层的输入始终为正，可能影响后续梯度更新方向。

Sigmoid 的导数范围为 (0, 0.25)，梯度较小。当输入在 [-6, 6] 之外时，导数接近 0，此时网络参数的更新将会极其缓慢。使用 Sigmoid 作为激活函数，可能出现梯度消失（在逐层反向传播时，梯度会呈指数级衰减）。

```python
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
```

#### Tanh 函数

```text
f(x)  = (1 - e^(-2x)) / (1 + e^(-2x))
f'(x) = 1 - f(x)^2
```

![Tanh 函数](../public/images/dl/chapter-02/dl-11.png)

Tanh（双曲正切）将输入映射到区间 (-1, 1)，其关于原点中心对称，常用在隐藏层。

输入在 [-3, 3] 之外时，Tanh 的输出值变化很小，此时其导数接近 0。

Tanh 的输出以 0 为中心，且其梯度相较于 Sigmoid 更大，收敛速度相对更快。但同样也存在梯度消失现象。

#### ReLU 函数

```text
f(x)  = max(0, x)
f'(x) = 0,  x <= 0
        1,  x >  0
```

注意：x = 0 时 ReLU 函数不可导，此时我们默认使用左侧的函数。

![ReLU 函数](../public/images/dl/chapter-02/dl-12.png)

ReLU（Rectified Linear Unit，修正线性单元）会将小于 0 的输入转换为 0，大于等于 0 的输入则保持不变。ReLU 定义简单，计算量小，常用于隐藏层。

ReLU 作为激活函数不存在梯度消失。当输入小于 0 时，ReLU 的输出为 0，这意味着在神经网络中，ReLU 激活的节点只有部分是“活跃”的，这种稀疏性有助于减少计算量和提高模型的效率。

当神经元的输入持续为负数时，ReLU 的输出始终为 0。这意味着神经元可能永远不会被激活，从而导致“神经元死亡”问题。这会影响模型的学习能力，特别是如果大量的神经元都变成了“死神经元”。为解决此问题，可使用 Leaky ReLU 来代替 ReLU 作为激活函数：

```text
f(x) = α*x,  x <= 0
       x,    x >  0
```

其中 α 是一个很小的常数，在负数区域引入一个小的斜率来解决“神经元死亡”问题。

```python
def relu(x):
    return np.maximum(0, x)
```

#### Softmax 函数

```text
yk = e^(xk) / Σ(i=1..n) e^(xi)      k = 1 ~ n

∂yk/∂xi = yk * (1 - yi)   k = i
          -yk * yi         k ≠ i
```

Softmax 将一个任意的实数向量转换为一个概率分布，确保输出值的总和为 1，是二分类激活函数 Sigmoid 在多分类上的推广。Softmax 常用于多分类问题的输出层，用来表示类别的预测概率。

Softmax 会放大输入中较大的值，使得最大输入值对应的输出概率较大，其他较小的值会被压缩，即在类别之间起到了一定的区分作用。

| 输入 | 1 | 3 | 5 | 10 |
| --- | --- | --- | --- | --- |
| Softmax | 0.00012 | 0.00090 | 0.00669 | 0.99229 |

Softmax 函数可以用代码实现如下：

```python
def softmax(x):
    return np.exp(x) / np.sum(np.exp(x))
```

考虑到 x 较大时，指数函数的值会非常大，容易溢出，可以改进为：

```python
def softmax(x):
    x = x - np.max(x)  # 溢出对策
    return np.exp(x) / np.sum(np.exp(x))
```

考虑到 x 为二维数组（矩阵）的情况，可以进一步写为：

```python
def softmax(x):
    if x.ndim == 2:
        x = x.T
        x = x - np.max(x, axis=0)
        y = np.exp(x) / np.sum(np.exp(x), axis=0)
        return y.T

    x = x - np.max(x)  # 溢出对策
    return np.exp(x) / np.sum(np.exp(x))
```

#### 其他常见激活函数

##### Identity（恒等函数）

```text
f(x) = x,   f'(x) = 1
```

![Identity 函数](../public/images/dl/chapter-02/dl-13.png)

##### Leaky ReLU

```text
f(x)  = α*x,  x <= 0
        x,    x >  0
f'(x) = α,    x <= 0
        1,    x >  0
```

![Leaky ReLU](../public/images/dl/chapter-02/dl-14.png)

##### PReLU（Parametric Rectified Linear Unit）

```text
f(x)  = α*x,  x <= 0
        x,    x >  0
f'(x) = α,    x <= 0
        1,    x >  0
```

这里 α 是一个可训练的参数，而非固定的常数。

![PReLU](../public/images/dl/chapter-02/dl-15.png)

##### RReLU（Randomized Leaky ReLU）

```text
f(x)  = α*x,  x <= 0
        x,    x >  0
f'(x) = α,    x <= 0
        1,    x >  0
```

这里 α 是一个在训练时从一个均匀分布中随机选择的参数。

![RReLU](../public/images/dl/chapter-02/dl-16.png)

##### ELU（Exponential Linear Unit）

```text
f(x)  = α*(e^x - 1),  x <= 0
        x,             x >  0
f'(x) = α*e^x,         x <= 0
        1,             x >  0
```

![ELU](../public/images/dl/chapter-02/dl-17.png)

##### Swish（也称 Sigmoid Linear Unit，SiLU）

```text
f(x) = x / (1 + e^(-x))
```

![Swish](../public/images/dl/chapter-02/dl-18.png)

##### Softplus

```text
f(x)  = ln(1 + e^x)
f'(x) = 1 / (1 + e^(-x))
```

![Softplus](../public/images/dl/chapter-02/dl-19.png)

#### 如何选择激活函数

**隐藏层**

- 首选 ReLU，如果效果不好可尝试 Leaky ReLU 等。
- Sigmoid 在隐藏层易导致梯度消失，应尽量避免。
- Tanh 的输出均值为 0，对中心化数据更友好，但仍可能引发梯度消失，仅适用于浅层网络。

**输出层**

- 二分类选择 Sigmoid。
- 多分类选择 Softmax。
- 回归默认选择 Identity。

### 3. 神经网络的简单实现

深度神经网络由多个层（layer）组成，通常将其称之为**模型（Model）**。整个模型接受原始**输入（特征）**，生成**输出（预测）**，并包含一些**参数**。而在模型内部，每个单独的层都会接受一些输入（由前一层提供），生成输出（到下一层的输入），并包含一组参数；层层向下传递，就可以得到最终的输出值。

神经网络中的参数，就是每一层的权重和偏置。

#### 三层神经网络

我们这里以一个三层神经网络为例，实现从输入到输出的处理计算，这个过程就是**前向传播（forward）**。

![三层神经网络](../public/images/dl/chapter-02/dl-20.png)

简单起见，我们的输入层（第 0 层）有 2 个神经元；第 1 个隐藏层（第 1 层）有 3 个神经元；第 2 个隐藏层（第 2 层）有 2 个神经元；输出层（第 3 层）有 2 个神经元。

#### 各层之间的信号传递

上面只是三层网络的示意图，实际上每层还应该有偏置，各输入信号加权总和还要经过激活函数的处理。接下来逐层进行分析，考察信号在各层之间传递的过程。

##### 输入层（第 0 层）→ 第 1 层

![输入层到第 1 层的信号传递](../public/images/dl/chapter-02/dl-21.png)

权重和神经元的上标 (1) 表示网络层号。而下标对于神经元来说，就是这一层内的“索引号”；对于权重来说则包含两个数字，分别代表前一层和后一层神经元的索引号。所以 w21(1) 就表示这是第 1 层的权重（输入层到第 1 层），并且是从第 2 个输入节点到第 1 层第 1 个节点。偏置的下标只有 1 个，因为前一层的偏置节点只有一个。

所以，可以利用式（2.4）（2.5）得到：

```text
a1(1) = w11(1)*x1 + w21(1)*x2 + b1(1)    （2.6）
z1(1) = h(a1(1))                        （2.7）
```

同样，对于第 1 层的第 2 个、第 3 个神经元，有：

```text
a2(1) = w12(1)*x1 + w22(1)*x2 + b2(1)
a3(1) = w13(1)*x1 + w23(1)*x2 + b3(1)
```

我们可以直接写成矩阵乘法的形式：

```text
A(1) = X·W(1) + B(1)                    （2.8）

A(1) = [a1(1), a2(1), a3(1)]
X    = [x1, x2]
B(1) = [b1(1), b2(1), b3(1)]

W(1) = [ w11(1)  w12(1)  w13(1) ]
       [ w21(1)  w22(1)  w23(1) ]
```

可以看到，由于有 2 个输入节点、3 个第 1 层节点，所以全连接层的权重 W 就应该是一个 2×3 的矩阵。这样，我们就可以很容易地利用 NumPy 中的矩阵乘法计算出输出信号值了。

##### 第 1 层 → 第 2 层

第 1 层到第 2 层的处理类似，权重参数应该是一个 3×2 的矩阵。

![第 1 层到第 2 层的信号传递](../public/images/dl/chapter-02/dl-22.png)

##### 第 2 层 → 输出层（第 3 层）

第 2 层到输出层的处理也类似，权重参数为 2×2 的矩阵；不过输出层的激活函数一般与隐藏层是不同的，这里用 σ() 表示。

![第 2 层到输出层的信号传递](../public/images/dl/chapter-02/dl-23.png)

#### 代码实现

我们可以将神经网络的所有参数（每一层的权重 w 和偏置 b）保存在一个字典 `network` 中，并定义函数：

- `init_network()`：对参数进行初始化，每一个权重参数都是一个矩阵（二维），每一个偏置参数则是一个数组（一维）。
- `forward()`：前向传播，将输入信号转换为输出信号的处理操作。

这里的激活函数，隐藏层用 sigmoid，输出层用 identity（恒等函数）。

```python
import numpy as np
from common.functions import sigmoid, identity_function

def init_network():
    network = {}
    network['W1'] = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    network['b1'] = np.array([0.1, 0.2, 0.3])
    network['W2'] = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
    network['b2'] = np.array([0.1, 0.2])
    network['W3'] = np.array([[0.1, 0.3], [0.2, 0.4]])
    network['b3'] = np.array([0.1, 0.2])
    return network

def forward(network, x):
    w1, w2, w3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 = np.dot(x, w1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, w2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, w3) + b3
    y = identity_function(a3)

    return y

network = init_network()
x = np.array([1.0, 0.5])
y = forward(network, x)

print(y)
```

### 4. 应用案例：手写数字识别

我们依然使用 [Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer) 数据集来进行手写数字识别。

文件 `train.csv` 中包含手绘数字（从 0 到 9）的灰度图像，每张图像为 28×28 像素，共 784 像素。每个像素有一个 0 到 255 的值表示该像素的亮度。文件第 1 列为标签，之后 784 列分别为 784 个像素的亮度值。

我们的任务，就是要搭建一个神经网络，实现它的前向传播；也就是要根据输入的数据（28×28 = 784 数据点表示的图像），推断出它到底是哪个数字，这个过程也被称为“推理”。

这里，我们构建的也是一个三层神经网络：输入层有 784 个神经元，输出层有 10 个神经元（表示 0~9 的分类结果）；中间设置 2 个隐藏层，第一个隐藏层有 50 个神经元，第二个隐藏层有 100 个神经元。这里的参数是需要**学习**得到的；我们假设已经学习完毕，直接从保存好的文件 `nn_sample` 中读取即可。

```python
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from common.functions import sigmoid, softmax

def get_data():
    # 加载数据集
    data = pd.read_csv("../data/train.csv")

    # 划分训练集和测试集
    X = data.drop("label", axis=1)
    y = data["label"]
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

    # 归一化
    preprocessor = MinMaxScaler()
    x_train = preprocessor.fit_transform(x_train)
    x_test = preprocessor.transform(x_test)

    return x_test, y_test

def init_network():
    # 加载模型
    network = joblib.load("../data/nn_sample")
    return network

def predict(network, x):
    w1, w2, w3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 = np.dot(x, w1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, w2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, w3) + b3
    y = softmax(a3)

    return y

x, t = get_data()
network = init_network()

batch_size = 100  # 批数量
accuracy_cnt = 0

for i in range(0, len(x), batch_size):
    x_batch = x[i:i + batch_size]
    y_batch = predict(network, x_batch)
    p = np.argmax(y_batch, axis=1)
    accuracy_cnt += np.sum(p == t[i:i + batch_size])

print("Accuracy:" + str(float(accuracy_cnt) / len(x)))
```

::: tip
`common.functions` 是课程配套的工具模块，把前面实现的 `sigmoid`、`softmax`、`identity_function` 放进 `common/functions.py` 即可直接运行上面两段代码。
:::
