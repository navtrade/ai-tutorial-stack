# 卷积神经网络

> 本文对应大模型技术课程深度学习部分第 8 章：**卷积神经网络**。

## CNN概述

卷积神经网络（Convolutional Neural Network，CNN）常被用于图像识别、语音识别等各种场合。它在计算机视觉领域表现尤为出色，广泛应用于图像分类、目标检测、图像分割等任务。

卷积神经网络的灵感来自于动物视觉皮层组织的神经连接方式，单个神经元只对有限区域内的刺激作出反应，不同神经元的感知区域相互重叠从而覆盖整个视野。

CNN中新出现了卷积层（Convolution层）和池化层（Pooling层），下图是一个CNN的结构：

![图示](../public/images/dl/chapter-08/ch08-01.png)

卷积层用于提取输入数据的局部特征。

池化层用于降维，增强鲁棒性并防止过拟合。

全连接层用于整合特征并输出结果。

## 卷积层

在全连接层中，相邻层的神经元全部连接在一起，输出的数量可以任意决定，但是却忽视了数据的形状。比如，输入数据为图像时，图像通常是长、宽、通道方向上的3维数据，但是向全连接层输入时却需要将其拉平为1维数据，这种情况下3维形状的数据中的空间信息可能被全连接层忽视掉。

![图示](../public/images/dl/chapter-08/ch08-02.png)

而卷积层可以保持数据形状不变，即接收3维形状的输入数据后同样以3维形状将数据输出至下一层。在CNN中，卷积层的输入输出数据也称为特征图（feature map）。

### 卷积运算

卷积层对数据进行卷积运算，卷积运算相当于图像处理中的滤波器运算。

![图示](../public/images/dl/chapter-08/ch08-03.png)

对于输入数据，卷积运算以一定间隔滑动卷积核的窗口并应用。将各个位置上卷积核的元素和输入的对应元素相乘，然后再求和（也称为乘积累加运算、矩阵的内积）。

![图示](../public/images/dl/chapter-08/ch08-04.png)

CNN中，卷积核的参数对应之前的权重。并且CNN中也存在偏置。

![图示](../public/images/dl/chapter-08/ch08-05.png)

### 填充

在进行卷积层的处理之前，有时要向输入数据的周围填入固定的数据（比如0），这称为填充（padding）。例如，对形状为4×4的数据进行幅度为1的填充，即用幅度为1、值为0的数据填充周围：

![图示](../public/images/dl/chapter-08/ch08-06.png)

可以看到，4×4的数据进行幅度为1的填充后形状变为6×6，再经过卷积后数据的形状为4×4。使用填充主要目的是为了调整输出数据的形状大小，避免多次卷积后数据形状大小过小导致无法继续进行卷积运算。运用填充可以令数据形状在经过卷积运算后保持不变。

### 步幅

应用卷积核的位置间隔称之为步幅（stride）。

之前的例子中步幅都为1，下面我们进行步幅为3的卷积运算：

![图示](../public/images/dl/chapter-08/ch08-07.png)

![图示](../public/images/dl/chapter-08/ch08-08.png)

可以看到填充和步幅都会影响输出数据的形状大小。增大填充，输出数据形状大小会变大；增大步幅，输出数据形状大小会变小。让我们分析一下给定填充和步幅如何计算输出数据的形状大小。

假设输入数据形状为H,W，卷积核大小为FH,FW，填充为P，步幅为S，输出数据形状为OH,OW，可得：

```python
OH=H+2P-FHS+1

OW=W+2P-FWS+1
```


例如，对于形状为4,4的输入数据应用幅度为1的填充，并应用步幅为3，卷积核大小为3,3的卷积运算：

```python
OH=OW=4+2-33+1=2
```


得到形状为2,2的输出数据。

当输出大小无法除尽时，PyTorch卷积层会自动向下取整，输出整数尺寸，舍弃无法覆盖完整卷积核的输入部分。

### 3维数据的卷积运算

图像是3维数据，除了长、宽外还需要处理通道方向。在3维数据的卷积运算中，输入数据的通道数和卷积核的通道数须设为相同的值。当有多个通道时，会按通道进行输入数据和卷积核的卷积运算，并将结果相加得到输出数据。

![图示](../public/images/dl/chapter-08/ch08-09.png)

使用1个形状为C,FH,FW的卷积核，对形状为C,H,W的输入数据进行卷积运算，输出1张形状为OH,OW特征图，即输出的通道数为1。

![图示](../public/images/dl/chapter-08/ch08-10.png)

若想在通道方向获得多个卷积运算的输出，需要使用多个卷积核。

![图示](../public/images/dl/chapter-08/ch08-11.png)

使用FN个卷积核，输出特征图也变为FN个：

![图示](../public/images/dl/chapter-08/ch08-12.png)

若考虑偏置，则：

![图示](../public/images/dl/chapter-08/ch08-13.png)

### API使用

```python
torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
```


```python
# in_channels:输入通道数
```

```python
# out_channels:输出通道数
```

```python
# kernel_size:卷积核大小
```

```python
# stride:步幅
```

```python
# padding:填充幅度
```

例：

```python
import torch

import matplotlib.pyplot as plt
```


```python
# 读取图片
```

```python
img = plt.imread("data/duck.jpg")
```


```python
print("图片数据形状：", img.shape)
```

```python
# 将图片数据转换为张量并改变形状
```

```python
input = torch.tensor(img).permute(2, 0, 1).float()
```


```python
print("输入特征图形状：", input.shape)
```

```python
# 初始化卷积核
```

```python
conv = torch.nn.Conv2d(in_channels=3, out_channels=3, kernel_size=9, stride=3, padding=0, bias=False)
```


```python
# 对输入特征图进行卷积操作
```

```python
output = conv(input)
```


```python
print("输出特征图形状：", output.shape)
```

```python
# 将输出特征图转换为图片
```

```python
output = torch.clamp(output.int(), 0, 255)  # 限制输出在0到255之间
```

```python
output = output.permute(1, 2, 0).detach().numpy()

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
```


ax[0].imshow(img)

ax[1].imshow(output)

```python
plt.axis("off")

plt.show()
```


## 池化层

池化层缩小长、宽方向上的空间来进行降维，能够缩减模型的大小并提高计算速度。例如，对数据进行步幅为2的2×2的Max池化：

![图示](../public/images/dl/chapter-08/ch08-14.png)

![图示](../public/images/dl/chapter-08/ch08-15.png)

除了Max池化（计算窗口内的最大值），还有Average池化（平均池化，计算窗口内的平均值）等。一般会将池化的大小窗口和步幅设置为相同的值，比如2×2的窗口大小，步幅会设置为2。池化同样也可以设置填充。

和卷积层不同，池化层没有要学习的参数，并且池化运算按通道独立进行，经过池化运算后数据的通道数不会发生变化。

![图示](../public/images/dl/chapter-08/ch08-16.png)

池化的另一个特点是对微小偏差具有鲁棒性，数据发生微小偏差时，池化可能会返回相同的结果。例如，数据在宽度方向上偏离1个元素，返回的结果不变。

![图示](../public/images/dl/chapter-08/ch08-17.png)

API使用：

```python
# 最大池化
```

```python
torch.nn.MaxPool2d(kernel_size, stride, padding)
```


```python
# 平均池化
```

```python
torch.nn.AvgPool2d(kernel_size, stride, padding)
```


例：

```python
import torch

import matplotlib.pyplot as plt
```


```python
# 读取图片
```

```python
img = plt.imread("data/duck.jpg")
```


```python
print("图片数据形状：", img.shape)
```

```python
# 将图片数据转换为张量并改变形状
```

```python
input = torch.tensor(img).permute(2, 0, 1).float()
```


```python
print("输入特征图形状：", input.shape)
```

```python
# 初始化卷积核
```

```python
conv = torch.nn.Conv2d(in_channels=3, out_channels=3, kernel_size=9, stride=3, padding=0, bias=False)
```


```python
# 对输入特征图进行卷积操作
```

```python
output1 = conv(input)
```


```python
print("卷积后输出特征图形状：", output1.shape)
```

```python
# 初始化池化层
```

```python
pool = torch.nn.MaxPool2d(kernel_size=6, stride=6, padding=1)
```


```python
# 进行池化操作
```

```python
output2 = pool(output1)
```


```python
print("池化后输出特征图形状：", output2.shape)
```

```python
# 将输出特征图转换为图片
```

```python
output1 = torch.clamp(output1.int(), 0, 255)  # 限制输出在0到255之间
```

```python
output1 = output1.permute(1, 2, 0).detach().numpy()
```


```python
output2 = torch.clamp(output2.int(), 0, 255)  # 限制输出在0到255之间
```

```python
output2 = output2.permute(1, 2, 0).detach().numpy()

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
```


ax[0].imshow(img)

ax[1].imshow(output1)

ax[2].imshow(output2)

```python
plt.axis("off")

plt.show()
```


## 深度卷积神经网络

将神经网络的层数加深，可以更有效地提取层次信息，还可以减少参数数量，从而让学习更加高效。

基于CNN构建深度神经网络，可以提取出更多的图片信息，大幅提高图像识别精度。在人工智能的发展历程中，正是深度卷积神经网络，掀起了最近一轮深度学习的热潮。

AlexNet

![图示](../public/images/dl/chapter-08/ch08-18.png)

2012年由Alex Krizhevsky、Ilya Sutskever与 Geoffrey Hinton合作提出，是一个基于CNN构建的神经网络模型，主要架构包含8层（5个卷积层+3个全连接层），激活函数使用 ReLU，最后经全连接层输出结果，并且使用了Dropout。

AlexNet在当年的ImageNet图像分类挑战赛中大幅刷新性能纪录，引发广泛关注；这被认为是深度学习兴起的标志。

VGG

![图示](../public/images/dl/chapter-08/ch08-19.png)

2014年由牛津大学 Visual Geometry Group（视觉几何组）提出。VGG网络由多个卷积-池化层堆叠构成，将有权重的层（卷积层或全连接层）叠加至 16 或 19 层，也被称为VGG-16和VGG-19。

VGG结构简单，应用性强，因此得到了大量技术人员的青睐。

GoogleNet

![图示](../public/images/dl/chapter-08/ch08-20.png)

2014年由Google团队提出的深度卷积神经网络架构。

![图示](../public/images/dl/chapter-08/ch08-21.png)

整体上看，GoogleNet有更加复杂的网络结构，不过它的底层依然和CNN相同。它的特点是，引入了“Inception结构”，使得网络不仅纵向上有深度，在横向上也有深度。

横向上使用多个大小不同的滤波器、最后再合并；有利于 减少参数数量、解决梯度消失问题。

ResNet

2015年由微软团队（何恺明等人）提出，比之前的网络具有更深的结构。

为了解决深度网络的梯度消失问题，ResNet以 VGG 为基础，引入了“快捷结构”。这样一来，网络学习的目标就由原始的输出hx变为了hx-x，这被称为“残差学习”；引入的这个恒等映射被称为“残差连接”（或者“跳跃连接”），这种网络结构也被称为“残差网络”（Residual Network，ResNet）。

![图示](../public/images/dl/chapter-08/ch08-22.png)

ResNet有效地解决了深度网络中的梯度消失和梯度爆炸问题，在加深层的同时，提高了网络性能。

## 案例：服装分类

使用Fashion MNIST数据集：https://www.kaggle.com/datasets/zalando-research/fashionmnist。

![图示](../public/images/dl/chapter-08/ch08-23.png)

数据集中每个样本都是28×28的灰度图像，与来自10个类别的标签相关联。标签对应如下：

- 0：T恤/上衣
- 1：裤子
- 2：套头衫
- 3：连衣裙
- 4：外套
- 5：凉鞋
- 6：衬衫
- 7：运动鞋
- 8：包
- 9：靴子
### 加载数据

数据在csv文件中，每行数据为1个样本，第1列为标签，2到785列为784个像素。我们需要将其转换为28×28的形状：

```python
import torch

import pandas as pd

import torch.nn as nn

import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
```


```python
# 读取数据
```

```python
fashion_mnist_train = pd.read_csv("data/fashion-mnist_train.csv")

fashion_mnist_test = pd.read_csv("data/fashion-mnist_test.csv")
```


```python
# 将数据转换为张量，原数据形状为n×1×784，转换为n×1×28×28的张量
```

```python
X_train = torch.tensor(fashion_mnist_train.iloc[:, 1:].values, dtype=torch.float32).reshape(-1, 1, 28, 28)

y_train = torch.tensor(fashion_mnist_train.iloc[:, 0].values, dtype=torch.int64)

X_test = torch.tensor(fashion_mnist_test.iloc[:, 1:].values, dtype=torch.float32).reshape(-1, 1, 28, 28)

y_test = torch.tensor(fashion_mnist_test.iloc[:, 0].values, dtype=torch.int64)

plt.imshow(X_train[12345, 0, :, :], cmap="gray")

plt.show()
```


```python
# 构建数据集
```

```python
train_dataset = TensorDataset(X_train, y_train)

test_dataset = TensorDataset(X_test, y_test)
```


### 搭建模型

搭建如下结构的模型：

![图示](../public/images/dl/chapter-08/ch08-24.png)

```python
# 搭建模型
```

```python
model = nn.Sequential(

nn.Conv2d(1, 6, kernel_size=5, padding=2),

nn.Sigmoid(),

nn.AvgPool2d(kernel_size=2, stride=2),

nn.Conv2d(6, 16, kernel_size=5),

nn.Sigmoid(),

nn.AvgPool2d(kernel_size=2, stride=2),
```


nn.Flatten(),  # 拉平

```python
nn.Linear(400, 120),

nn.Sigmoid(),

nn.Linear(120, 84),

nn.Sigmoid(),

nn.Linear(84, 10),
```


)

给模型一个输入，测试各层输出值形状是否符合预期：

```python
# 查看各层输出数据的形状
```

```python
X = torch.rand(size=(1, 1, 28, 28), dtype=torch.float32)

for layer in model:

X = layer(X)

print(f"{layer.__class__.__name__:<12}output shape: {X.shape}")
```


### 模型训练

先初始化线性层和卷积层的权重参数。使用交叉熵损失函数和SGD优化方法。每个epoch中在训练集上训练模型，并在验证集上验证模型的准确率。

```python
# 模型训练
```

```python
def train(model, train_dataset, test_dataset, lr, epoch_num, batch_size, device):

def init_weights(layer):
```


```python
# 对线性层和卷积层使用Xavier均匀分布初始化参数
```

```python
if type(layer) == nn.Linear or type(layer) == nn.Conv2d:

nn.init.xavier_uniform_(layer.weight)
```


model.apply(init_weights)  # 初始化参数

model.to(device)  # 将模型加载到设备

```python
loss = nn.CrossEntropyLoss()  # 损失函数
```

```python
optimizer = torch.optim.SGD(model.parameters(), lr=lr)  # 优化器
```

```python
for epoch in range(epoch_num):
```


```python
# 训练过程
```

model.train()  # 将模型设置为训练模式

```python
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

loss_accumulate = 0

train_correct_accumulate = 0

for batch_count, (X, y) in enumerate(train_loader):
```


```python
# 前向传播
```

X, y = X.to(device), y.to(device)

```python
output = model(X)
```


```python
# 反向传播
```

```python
loss_value = loss(output, y)
```


optimizer.zero_grad()

loss_value.backward()

optimizer.step()

```python
# 累加损失
```

loss_accumulate += loss_value.item()

```python
# 累加正确输出的数量
```

_, pred = output.max(1)

train_correct_accumulate += pred.eq(y).sum()

```python
# 打印进度条
```

```python
print(f"\repoch:{epoch:0>2}[{'='*(int((batch_count+1) / len(train_loader) * 50)):<50}]", end="")
```


```python
this_loss = loss_accumulate / len(train_loader)  # 计算平均损失
```

```python
this_train_correct = train_correct_accumulate / len(train_dataset)  # 计算训练准确率
```

```python
# 验证过程
```

model.eval()  # 将模型设置为评估模式

```python
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=True)

test_correct_accumulate = 0
```


with torch.no_grad():  # 关闭梯度计算

```python
for X, y in test_loader:
```


```python
# 前向传播
```

X, y = X.to(device), y.to(device)

```python
output = model(X)
```


```python
# 累加正确输出的数量
```

_, pred = output.max(1)

test_correct_accumulate += pred.eq(y).sum()

```python
this_test_correct = test_correct_accumulate / len(test_dataset)  # 计算验证准确率
```

```python
# 打印损失，训练准确率，验证准确率
```

```python
print(f" loss:{this_loss:.6f}, train_acc:{this_train_correct:.6f}, test_acc:{this_test_correct:.6f}")
```


```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 如果cude可用则使用cuda，否则使用cpu
```

train(model, train_dataset, test_dataset, lr=0.9, epoch_num=20, batch_size=256, device=device)
