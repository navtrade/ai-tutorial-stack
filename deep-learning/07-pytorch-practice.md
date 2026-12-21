# 用PyTorch进行深度学习

> 本文对应大模型技术课程深度学习部分第 7 章：**用PyTorch进行深度学习**。

## 激活函数

PyTorch中已经实现了神经网络中可能用到的各种激活函数，我们在代码中只要直接调用即可。

### Sigmoid函数

```python
fx=11+e-x
```


f'x=11+e-x1-11+e-x=fx1-fx

![图示](../public/images/dl/chapter-07/ch07-01.png)

Sigmoid函数与其导数图像绘制代码：

```python
import torch

import matplotlib.pyplot as plt

x = torch.linspace(-10, 10, 1000, requires_grad=True)

fig, ax = plt.subplots(1, 2)
```


fig.set_size_inches(12, 4)

```python
ax[0].plot(x.data, torch.sigmoid(x).data, "purple")
```


ax[0].set_title("sigmoid(x)")

ax[0].spines["top"].set_visible(False)

ax[0].spines["right"].set_visible(False)

ax[0].spines["left"].set_position("zero")

ax[0].spines["bottom"].set_position("zero")

ax[0].axhline(0.5, color="gray", alpha=0.7, linewidth=1)

ax[0].axhline(1, color="gray", alpha=0.7, linewidth=1)

torch.sigmoid(x).sum().backward()  # 反向传播计算梯度

ax[1].plot(x.data, x.grad, "purple")

ax[1].set_title("sigmoid'(x)")

ax[1].spines["top"].set_visible(False)

ax[1].spines["right"].set_visible(False)

ax[1].spines["left"].set_position("zero")

ax[1].spines["bottom"].set_position("zero")

ax[1].set_ylim(0, 0.3)

```python
plt.show()
```


### Tanh函数

```python
fx=1-e-2x1+e-2x
```


f'x=1-1-e-2x1+e-2x2=1-f2x

![图示](../public/images/dl/chapter-07/ch07-02.png)

Tanh函数与其导数图像绘制代码：

```python
import torch

import matplotlib.pyplot as plt

x = torch.linspace(-5, 5, 1000, requires_grad=True)

fig, ax = plt.subplots(1, 2)
```


fig.set_size_inches(12, 4)

```python
ax[0].plot(x.data, torch.tanh(x).data, "purple")
```


ax[0].set_title("tanh(x)")

ax[0].spines["top"].set_visible(False)

ax[0].spines["right"].set_visible(False)

ax[0].spines["left"].set_position("zero")

ax[0].spines["bottom"].set_position("zero")

ax[0].axhline(-1, color="gray", alpha=0.7, linewidth=1)

ax[0].axhline(1, color="gray", alpha=0.7, linewidth=1)

torch.tanh(x).sum().backward()  # 反向传播计算梯度

ax[1].plot(x.data, x.grad, "purple")

ax[1].set_title("tanh'(x)")

ax[1].spines["top"].set_visible(False)

ax[1].spines["right"].set_visible(False)

ax[1].spines["left"].set_position("zero")

ax[1].spines["bottom"].set_position("zero")

```python
plt.show()
```


### ReLU函数

```python
fx=max0,x
```


f'x=0,x≤01,x&gt;0

注意：x=0时ReLU函数不可导，此时我们默认使用左侧的函数。

![图示](../public/images/dl/chapter-07/ch07-03.png)

ReLU函数与其导数图像绘制代码：

```python
import torch

import matplotlib.pyplot as plt

x = torch.linspace(-5, 5, 1000, requires_grad=True)

fig, ax = plt.subplots(1, 2)
```


fig.set_size_inches(12, 4)

```python
ax[0].plot(x.data, torch.relu(x).data, "purple")
```


ax[0].set_title("relu(x)")

ax[0].spines["top"].set_visible(False)

ax[0].spines["right"].set_visible(False)

ax[0].spines["left"].set_position("zero")

ax[0].spines["bottom"].set_position("zero")

torch.relu(x).sum().backward()  # 反向传播计算梯度

ax[1].plot(x.data, x.grad, "purple")

ax[1].set_title("relu'(x)")

ax[1].spines["top"].set_visible(False)

ax[1].spines["right"].set_visible(False)

ax[1].spines["left"].set_position("zero")

ax[1].spines["bottom"].set_position("zero")

```python
plt.show()
```


### Softmax函数

```python
fxi=exij=1nexj
```


∂fxi∂xj=fxi1-fxj,i=j-fxifxj,i≠j

Softmax函数直接调用即可，代码略。

## 参数初始化和正则化

### 全连接层（nn.Linear）

在神经网络中，参数主要位于全连接层（仿射层Affine）中。

PyTorch提供了torch.nn模块，专门用于神经网络的构建和训练。其中全连接层被实现为Linear类，内部有两个属性：权重 weight和偏置bias；这就是神经网络的主要参数。

```python
import torch.nn as nn

linear = nn.Linear(5, 2)
```


上面代码定义了一个有5个输入神经元、2个输出神经元的全连接层。

### 常数初始化

所有权重参数初始化为一个常数。

```python
import torch.nn as nn

linear = nn.Linear(5, 2)
```


```python
# 全部参数初始化为0
```

```python
nn.init.zeros_(linear.weight)

print(linear.weight)
```


```python
# 全部参数初始化为1
```

```python
nn.init.ones_(linear.weight)

print(linear.weight)
```


```python
# 全部参数初始化为一个常数
```

```python
nn.init.constant_(linear.weight, 10)

print(linear.weight)
```


注意：将权重初始值设为0将无法正确进行学习。严格地说，不能将权重初始值设成一样的值。因为这意味着反向传播时权重全部都会进行相同的更新，被更新为相同的值（对称的值）。这使得神经网络拥有许多不同的权重的意义丧失了。为了防止“权重均一化”（瓦解权重的对称结构），必须随机生成初始值。

### 秩初始化

权重参数初始化为单位矩阵。

```python
import torch.nn as nn

linear = nn.Linear(5, 2)
```


```python
# 参数初始化为单位矩阵
```

```python
nn.init.eye_(linear.weight)

print(linear.weight)
```


### 正态分布初始化

权重参数按指定均值与标准差正态分布初始化。

```python
import torch.nn as nn

linear = nn.Linear(5, 2)
```


```python
# 参数初始化为按指定均值与标准差正态分布
```

```python
nn.init.normal_(linear.weight, mean=0.0, std=1.0)

print(linear.weight)
```


### 均匀分布初始化

权重参数在指定区间内均匀分布初始化。

```python
import torch.nn as nn

linear = nn.Linear(5, 2)
```


```python
# 参数初始化为在区间内均匀分布
```

```python
nn.init.uniform_(linear.weight, a=0, b=10)

print(linear.weight)
```


### Xavier初始化（Glorot初始化）

Xavier初始化根据输入和输出的神经元数量调整权重的初始范围，确保每一层的输出方差与输入方差相近。适用于Sigmoid和Tanh等激活函数，能有效缓解梯度消失或爆炸问题。

Xavier正态分布初始化：均值为0，标准差为2nin+nout的正态分布。

Xavier均匀分布初始化：区间-6nin+nout,6nin+nout内均匀分布。

其中nin表示输入数，nout表示输出数。

```python
import torch.nn as nn

linear = nn.Linear(5, 2)
```


```python
# Xavier正态分布初始化
```

```python
nn.init.xavier_normal_(linear.weight)

print(linear.weight)
```


```python
# Xavier均匀分布初始化
```

```python
nn.init.xavier_uniform_(linear.weight)

print(linear.weight)
```


### He初始化（Kaiming初始化）

He初始化根据输入的神经元数量调整权重的初始范围。主要适用于ReLU及其变体（如Leaky ReLU）激活函数。

He正态分布初始化：均值为0，标准差为2nin的正态分布。

He均匀分布初始化：区间-6nin,6nin内均匀分布。

其中nin表示输入数。

```python
import torch.nn as nn

linear = nn.Linear(5, 2)
```


```python
# Kaiming正态分布初始化
```

```python
nn.init.kaiming_normal_(linear.weight)

print(linear.weight)
```


```python
# Kaiming均匀分布初始化
```

```python
nn.init.kaiming_uniform_(linear.weight)

print(linear.weight)
```


### Dropout随机失活

Dropout（随机失活，暂退法）是一种在学习的过程中随机关闭神经元的方法。

可以通过torch.nn.Dropout(p)来使用Dropout，并通过参数p来设置失活概率。

```python
import torch

dropout = torch.nn.Dropout(p=0.5)

x = torch.randint(1, 10, (10,), dtype=torch.float32)
```


```python
print("Dropout前：", x)
```

```python
print("Dropout后：", dropout(x))
```

## 搭建神经网络

### 自定义模型

在神经网络框架中，由多个层组成的组件称之为 模块（Module）。

在PyTorch中模型就是一个Module，各网络层、模块也是Module。Module是所有神经网络的基类。

在定义一个Module时，我们需要继承torch.nn.Module并主要实现两个方法：

- __init__：定义网络各层的结构，并初始化参数。
- forward：根据输入进行前向传播，并返回输出。计算其输出关于输入的梯度，可通过其反向传播函数进行访问（通常自动发生）。forward方法是每次调用的具体实现。
接下来使用PyTorch实现下图的神经网络：

![图示](../public/images/dl/chapter-07/ch07-04.png)

第1个隐藏层：使用Xavier正态分布初始化权重，激活函数使用Tanh。

第2个隐藏层：使用He正态分布初始化权重，激活函数使用ReLU。

输出层：按默认方式初始化，激活函数使用Softmax。

```python
import torch

import torch.nn as nn

class Model(nn.Module):
```


```python
# 初始化
```

```python
def __init__(self):
```


super(Model, self).__init__()  # 调用父类初始化

```python
self.linear1 = nn.Linear(3, 4)  # 第1个隐藏层，3个输入，4个输出
```

nn.init.xavier_normal_(self.linear1.weight)  # 初始化权重参数

```python
self.linear2 = nn.Linear(4, 4)  # 第2个隐藏层，4个输入，4个输出
```

nn.init.kaiming_normal_(self.linear2.weight)  # 初始化权重参数

```python
self.out = nn.Linear(4, 2)  # 输出层，4个输入，2个输出，默认使用He均匀分布初始化
```

```python
# 前向传播
```

```python
def forward(self, x):
```


```python
x = self.linear1(x)  # 经过第1个隐藏层
```

```python
x = torch.tanh(x)  # 激活函数
```

```python
x = self.linear2(x)  # 经过第2个隐藏层
```

```python
x = torch.relu(x)  # 激活函数
```

```python
x = self.out(x)  # 经过输出层
```

```python
x = torch.softmax(x, dim=1)  # 激活函数
```

```python
return x

model = Model()

output = model(torch.randn(10, 3))
```


```python
print("输出：\n", output)
```

```python
print()
```


```python
# 使用named_parameters()查看各层参数
```

```python
print("模型参数：")
```

```python
for name, param in model.named_parameters():

print(name, param)

print()
```


```python
# 使用state_dict()查看各层参数
```

```python
print("模型参数：\n", model.state_dict())
```

### 查看模型结构和参数数量

可使用torchsummary.summary来查看模型结构与参数数量。需要先安装torchsummary库：pip install torchsummary。

```python
from torchsummary import summary
```


```python
# input_size:特征数，batch_size:样本数
```

summary(model, input_size=(3,), batch_size=10, device="cpu")

![图示](../public/images/dl/chapter-07/ch07-05.png)

以第1个隐藏层为例：每个节点有3个权重与1个偏置，计4个参数，4个节点共计16个参数。

### 使用Sequential构建模型

可以通过torch.nn.Sequential来构建模型，将各层按顺序传入。

```python
# 构建模型
```

```python
model = nn.Sequential(

nn.Linear(3, 4),

nn.Tanh(),

nn.Linear(4, 4),

nn.ReLU(),

nn.Linear(4, 2),

nn.Softmax(dim=1),
```


)

```python
# 初始化参数
```

```python
def init_weights(m):
```


```python
# 对Linear层进行初始化
```

```python
if type(m) == nn.Linear:

nn.init.xavier_uniform_(m.weight)
```


m.bias.data.fill_(0.01)

model.apply(init_weights)  # apply会遍历所有子模块并依次调用函数

```python
output = model(torch.randn(10, 3))
```


```python
print("输出：\n", output)
```

Sequential类使模型构造变得简单，不必自定义类就可以组合新的架构。然而并不是所有的架构都是简单的顺序架构，当需要更强的灵活性时还是需要自定义模型。

## 损失函数

### 分类任务损失函数

##### 二分类任务损失函数

二分类任务常用二元交叉熵损失函数（Binary Cross-Entropy Loss）。

```python
L=-1ni=1nyilogyi+1-yilog1-yi
```


其中：

- yi为真实值（通常为0或1）
- yi为预测值（表示样本i为1的概率）
在PyTorch中可使用torch.nn.BCELoss实现：

```python
import torch

import torch.nn as nn
```


```python
# 真实值
```

```python
target = torch.tensor([[1], [0], [0]], dtype=torch.float32)
```


```python
# 预测值
```

```python
input = torch.randn((3, 1))

prediction = torch.sigmoid(input)
```


```python
# 实例化损失函数
```

```python
loss = nn.BCELoss()

print(loss(prediction, target))
```


##### 多分类任务损失函数

多分类任务常用多类交叉熵损失函数（Categorical Cross-Entropy Loss）。它是对每个类别的预测概率与真实标签之间差异的加权平均。

```python
L=-1ni=1nc=1Cyi,clogyi,c
```


其中：

- C是类别数
- yi,c为真实值（表示yi是否为类别c，通常为0或1）
- yi,c为预测值（表示样本i为类别c的概率）
在PyTorch中可使用torch.nn.CrossEntropyLoss 实现：

注意：调用torch.nn.CrossEntropyLoss相当于调用了torch.nn.LogSoftmax之后再调用torch.nn.NLLLoss。即使用CrossEntropyLoss时上一层的输出不需要Softmax激活函数，因为该损失函数内会自动处理。

```python
import torch

import torch.nn as nn
```


```python
# 真实值为标签
```

```python
target = torch.tensor([1, 0, 3, 2, 5, 4])  # 真实值
```

```python
input = torch.randn((6, 8))  # 预测值
```

```python
loss = nn.CrossEntropyLoss()  # 实例化损失函数
```

```python
print(loss(input, target))
```


```python
# 真实值为概率
```

```python
target = torch.randn(6, 8).softmax(dim=1)  # 真实值
```

```python
input = torch.randn((6, 8))  # 预测值
```

```python
loss = nn.CrossEntropyLoss()  # 实例化损失函数
```

```python
print(loss(input, target))
```


### 回归任务损失函数

```python
##### MAE
```


平均绝对误差（Mean Absolute Error，MAE），也称L1 Loss：

```python
L=1ni=1nyi-yi
```


![图示](../public/images/dl/chapter-07/ch07-06.png)

L1 Loss对异常值鲁棒，但在0点处不可导。

```python
##### MSE
```


均方误差（Mean Squared Error ，MSE），也称L2 Loss：

```python
L=1ni=1nyi-yi2
```


![图示](../public/images/dl/chapter-07/ch07-07.png)

L2 Loss对异常值敏感，遇到异常值时易发生梯度爆炸。

```python
##### Smooth L1
```


平滑L1：

Smooth L1=12yi-yi2,yi-yi&lt;1yi-yi-12,yi-yi≥1

![图示](../public/images/dl/chapter-07/ch07-08.png)

当误差较小时（yi-yi&lt;1）使用L2 Loss，使得损失函数平滑可导。当误差较大时（yi-yi≥1）使用L1 Loss降低异常值的影响。

示例代码：

```python
import torch

from torch import nn, optim

class Model(nn.Module):
```


```python
# 初始化
```

```python
def __init__(self):
```


```python
# 调用父类初始化
```

super(Model, self).__init__()

```python
# 全连接层
```

```python
self.linear1 = nn.Linear(5, 3)
```


```python
# 初始化权重
```

```python
self.linear1.weight.data = torch.tensor(
```


```python
[
```

```python
[0.1, 0.2, 0.3],
```

```python
[0.4, 0.5, 0.6],
```

```python
[0.7, 0.8, 0.9],
```

```python
[0.10, 1.1, 1.2],
```

```python
[1.3, 1.4, 1.5],
```

]

).T

```python
# 初始化偏置
```

```python
self.linear1.bias.data = torch.tensor([1.0, 2.0, 3.0])
```


```python
# 前向传播
```

```python
def forward(self, x):

x = self.linear1(x)

return x
```


```python
# 实例化模型
```

```python
model = Model()
```


```python
# 输入值
```

```python
X = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.float)
```


```python
# 目标值
```

```python
target = torch.tensor([[0, 0, 0], [0, 0, 0]], dtype=torch.float)
```


```python
# 计算出输出值
```

```python
output = model(X)
```


```python
# 损失函数
```

```python
loss = nn.MSELoss()
```


```python
# 反向传播
```

loss(output, target).backward()

```python
# 优化器
```

```python
optimizer = optim.SGD(model.parameters(), lr=1)
```


```python
# 更新参数
```

optimizer.step()

```python
# 清空梯度
```

optimizer.zero_grad()

```python
# 打印参数
```

```python
for i in model.state_dict():

print(i)

print(model.state_dict()[i])

print()
```


## 参数更新方法

```python
### Momentum
```


Momentum（动量法）会保存历史梯度并给予一定的权重，使其也参与到参数更新中：

V←αV-η∇

W←W+V

- V：历史（负）梯度的加权和
- α：历史梯度的权重
- ∇：当前梯度，即 ∂L∂W
- η：学习率
可以通过torch.optim.SGD() 并设置momentum历史梯度权重参数来使用动量法。

以寻找fx1,x2=0.05x12+x22的最小值为例：

```python
import torch

import numpy as np

import matplotlib.pyplot as plt

def gradient_descent(X, optimizer, n_iters):
```


```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
for epoch in range(n_iters):

y = X**2 @ w
```


y.backward()  # 反向传播

optimizer.step()  # 更新参数

optimizer.zero_grad()  # 清空梯度

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

```python
return X_arr
```


```python
# 从(-7, 2)出发
```

```python
X = torch.tensor([-7, 2], dtype=torch.float32, requires_grad=True)

w = torch.tensor([[0.05], [1.0]], requires_grad=True)
```


```python
lr = 1e-2  # 学习率
```

```python
n_iters = 500  # 迭代次数
```

```python
# 普通梯度下降
```

```python
X_clone = X.clone().detach().requires_grad_(True)

X_arr1 = gradient_descent(X_clone, torch.optim.SGD([X_clone], lr=lr), n_iters=n_iters)

plt.plot(X_arr1[:, 0], X_arr1[:, 1], "r")
```


```python
# 动量法
```

```python
X_clone = X.clone().detach().requires_grad_(True)

X_arr2 = gradient_descent(X_clone, torch.optim.SGD([X_clone], lr=lr, momentum=0.9), n_iters=n_iters)

plt.plot(X_arr2[:, 0], X_arr2[:, 1], "b")
```


```python
# 绘制等高线图
```

```python
x1_grid, x2_grid = np.meshgrid(np.linspace(-7, 7, 100), np.linspace(-2, 2, 100))

y_grid = w.detach().numpy()[0, 0] * x1_grid**2 + w.detach().numpy()[1, 0] * x2_grid**2

plt.contour(x1_grid, x2_grid, y_grid, levels=30, colors="gray")

plt.legend(["SGD", "Momentum"])

plt.show()
```


### 学习率衰减

##### 等间隔衰减

可以通过torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma)来实现学习率的等间隔衰减。

- optimizer：要实现学习率衰减的优化器
- step_size：间隔
- gamma：衰减的比例
例如，使学习率每隔20 epoch衰减为之前的0.7：

![图示](../public/images/dl/chapter-07/ch07-09.png)

```python
import torch

import numpy as np

import matplotlib.pyplot as plt
```


```python
# 从(-7, 2)出发
```

```python
X = torch.tensor([-7, 2], dtype=torch.float32, requires_grad=True)

w = torch.tensor([[0.05], [1.0]], requires_grad=True)
```


```python
lr = 0.9  # 初始学习率
```

```python
n_iters = 1000  # 迭代次数
```

```python
optimizer = torch.optim.SGD([X], lr=lr)
```


```python
scheduler_lr = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)  # 学习率衰减
```

```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
lr_list = []  # 记录学习率变化
```

```python
for epoch in range(n_iters):

y = X**2 @ w
```


y.backward()  # 反向传播

optimizer.step()  # 更新参数

optimizer.zero_grad()  # 清空梯度

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

lr_list.append(optimizer.param_groups[0]["lr"])  # 记录学习率变化

scheduler_lr.step()  # 学习率衰减

```python
plt.rcParams["font.sans-serif"] = ["KaiTi"]

plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

x1_grid, x2_grid = np.meshgrid(np.linspace(-7, 7, 100), np.linspace(-2, 2, 100))

y_grid = w.detach().numpy()[0, 0] * x1_grid**2 + w.detach().numpy()[1, 0] * x2_grid**2
```


ax[0].contour(x1_grid, x2_grid, y_grid, levels=30, colors="gray")

ax[0].plot(X_arr[:, 0], X_arr[:, 1], "r")

ax[0].set_title("梯度下降过程")

ax[1].plot(lr_list, "k")

ax[1].set_title("学习率衰减")

```python
plt.show()
```


##### 指定间隔衰减

可以通过torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma)来实现学习率的指定间隔衰减。

- optimizer：要实现学习率衰减的优化器
- milestones：指定衰减的间隔
- gamma：衰减的比例
例如，使学习率在epoch达到[10,50,200]时衰减为之前的0.7：

![图示](../public/images/dl/chapter-07/ch07-10.png)

```python
import torch

import numpy as np

import matplotlib.pyplot as plt
```


```python
# 从(-7, 2)出发
```

```python
X = torch.tensor([-7, 2], dtype=torch.float32, requires_grad=True)

w = torch.tensor([[0.05], [1.0]], requires_grad=True)
```


```python
lr = 0.9  # 初始学习率
```

```python
n_iters = 400  # 迭代次数
```

```python
optimizer = torch.optim.SGD([X], lr=lr)
```


```python
scheduler_lr = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 50, 200], gamma=0.7)  # 学习率衰减
```

```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
lr_list = []  # 记录学习率变化
```

```python
for epoch in range(n_iters):

y = X**2 @ w
```


y.backward()  # 反向传播

optimizer.step()  # 更新参数

optimizer.zero_grad()  # 清空梯度

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

lr_list.append(optimizer.param_groups[0]["lr"])  # 记录学习率变化

scheduler_lr.step()  # 学习率衰减

```python
plt.rcParams["font.sans-serif"] = ["KaiTi"]

plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

x1_grid, x2_grid = np.meshgrid(np.linspace(-7, 7, 100), np.linspace(-2, 2, 100))

y_grid = w.detach().numpy()[0, 0] * x1_grid**2 + w.detach().numpy()[1, 0] * x2_grid**2
```


ax[0].contour(x1_grid, x2_grid, y_grid, levels=30, colors="gray")

ax[0].plot(X_arr[:, 0], X_arr[:, 1], "r")

ax[0].set_title("梯度下降过程")

ax[1].plot(lr_list, "k")

ax[1].set_title("学习率衰减")

```python
plt.show()
```


##### 指数衰减

可以通过torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma)来实现学习率的指数衰减。

- optimizer：要实现学习率衰减的优化器
- gamma：底数，学习率←学习率×gammaepoch
例如，使学习率以0.99为底数，epoch为指数衰减：

![图示](../public/images/dl/chapter-07/ch07-11.png)

```python
import torch

import numpy as np

import matplotlib.pyplot as plt
```


```python
# 从(-7, 2)出发
```

```python
X = torch.tensor([-7, 2], dtype=torch.float32, requires_grad=True)

w = torch.tensor([[0.05], [1.0]], requires_grad=True)
```


```python
lr = 0.9  # 初始学习率
```

```python
n_iters = 400  # 迭代次数
```

```python
optimizer = torch.optim.SGD([X], lr=lr)
```


```python
scheduler_lr = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)  # 学习率衰减
```

```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
lr_list = []  # 记录学习率变化
```

```python
for epoch in range(n_iters):

y = X**2 @ w
```


y.backward()  # 反向传播

optimizer.step()  # 更新参数

optimizer.zero_grad()  # 清空梯度

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

lr_list.append(optimizer.param_groups[0]["lr"])  # 记录学习率变化

scheduler_lr.step()  # 学习率衰减

```python
plt.rcParams["font.sans-serif"] = ["KaiTi"]

plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

x1_grid, x2_grid = np.meshgrid(np.linspace(-7, 7, 100), np.linspace(-2, 2, 100))

y_grid = w.detach().numpy()[0, 0] * x1_grid**2 + w.detach().numpy()[1, 0] * x2_grid**2
```


ax[0].contour(x1_grid, x2_grid, y_grid, levels=30, colors="gray")

ax[0].plot(X_arr[:, 0], X_arr[:, 1], "r")

ax[0].set_title("梯度下降过程")

ax[1].plot(lr_list, "k")

ax[1].set_title("学习率衰减")

```python
plt.show()

### AdaGrad
```


AdaGrad（Adaptive Gradient，自适应梯度）会为每个参数适当地调整学习率，并且随着学习的进行，梯度会逐渐减小。

H←H+∇2

W←W-η1H∇

- H：历史梯度的平方和
可以通过torch.optim.Adagrad()来使用AdaGrad。

同样以寻找fx1,x2=0.05x12+x22的最小值为例：

```python
import torch

import numpy as np

import matplotlib.pyplot as plt

def adagrad(X, lr, n_iters):
```


"""AdaGrad手动实现"""

```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
H = torch.zeros_like(X)  # 存放历史梯度信息
```

```python
for epoch in range(n_iters):
```


```python
grad = 2 * X * w.T  # 当前梯度
```

grad.squeeze_()  # 降维

H += grad**2  # 平方和

X.data -= lr / (torch.sqrt(H) + 1e-8) * grad  # 更新参数，这里H后面加1e-8防止分母为0

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

```python
return X_arr

def gradient_descent(X, optimizer, n_iters):
```


```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
for epoch in range(n_iters):

y = X**2 @ w
```


y.backward()  # 反向传播

optimizer.step()  # 更新参数

optimizer.zero_grad()  # 清空梯度

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

```python
return X_arr
```


```python
# 从(-7, 2)出发
```

```python
X = torch.tensor([-7, 2], dtype=torch.float32, requires_grad=True)

w = torch.tensor([[0.05], [1.0]], requires_grad=True)
```


```python
lr = 0.9  # 学习率
```

```python
n_iters = 500  # 迭代次数
```

```python
# 普通梯度下降
```

```python
X_clone = X.clone().detach().requires_grad_(True)

X_arr1 = gradient_descent(X_clone, torch.optim.SGD([X_clone], lr=lr), n_iters=n_iters)

plt.plot(X_arr1[:, 0], X_arr1[:, 1], "r")

# AdaGrad

X_clone = X.clone().detach().requires_grad_(True)

X_arr2 = gradient_descent(X_clone, torch.optim.Adagrad([X_clone], lr=lr), n_iters=n_iters)

plt.plot(X_arr2[:, 0], X_arr2[:, 1], "b")
```


```python
# AdaGrad手动实现
```

```python
X_clone = X.clone().detach().requires_grad_(True)

X_arr1 = adagrad(X_clone, lr=lr, n_iters=n_iters)

plt.plot(X_arr1[:, 0], X_arr1[:, 1], c="orange", linestyle="--", linewidth=3)
```


```python
# 绘制等高线图
```

```python
x1_grid, x2_grid = np.meshgrid(np.linspace(-7, 7, 100), np.linspace(-2, 2, 100))

y_grid = w.detach().numpy()[0, 0] * x1_grid**2 + w.detach().numpy()[1, 0] * x2_grid**2

plt.contour(x1_grid, x2_grid, y_grid, levels=30, colors="gray")

plt.legend(["SGD", "AdaGrad", "Manual AdaGrad"])

plt.show()

### RMSProp
```


RMSProp（Root Mean Square Propagation，均方根传播）是在AdaGrad基础上的改进，它并非将过去所有梯度一视同仁的相加，而是逐渐遗忘过去的梯度，采用指数移动加权平均，呈指数地减小过去梯度的尺度。

H←αH+1-α∇2

W←W-η1H∇

- H：历史梯度平方和的指数移动加权平均
- α：权重
可以通过torch.optim. RMSprop ()并设置alpha权重参数来使用RMSprop。

同样以寻找fx1,x2=0.05x12+x22的最小值为例：

```python
import torch

import numpy as np

import matplotlib.pyplot as plt

def rmspropp(X, lr, alpha, n_iters):
```


"""rmspropp手动实现"""

```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
H = torch.zeros_like(X)  # 存放历史梯度信息
```

```python
for epoch in range(n_iters):
```


```python
grad = 2 * X * w.T  # 当前梯度
```

grad.squeeze_()  # 降维

```python
H = alpha * H + (1 - alpha) * grad**2  # 历史梯度平方和的指数加权平均
```

X.data -= lr / (torch.sqrt(H) + 1e-8) * grad  # 更新参数，这里H后面加1e-8防止分母为0

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

```python
return X_arr

def gradient_descent(X, optimizer, n_iters):
```


```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
for epoch in range(n_iters):

y = X**2 @ w
```


y.backward()  # 反向传播

optimizer.step()  # 更新参数

optimizer.zero_grad()  # 清空梯度

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

```python
return X_arr
```


```python
# 从(-7, 2)出发
```

```python
X = torch.tensor([-7, 2], dtype=torch.float32, requires_grad=True)

w = torch.tensor([[0.05], [1.0]], requires_grad=True)
```


```python
lr = 1e-1  # 学习率
```

```python
n_iters = 1000  # 迭代次数
```

```python
# 普通梯度下降
```

```python
X_clone = X.clone().detach().requires_grad_(True)

X_arr1 = gradient_descent(X_clone, torch.optim.SGD([X_clone], lr=lr), n_iters=n_iters)

plt.plot(X_arr1[:, 0], X_arr1[:, 1], "r")

# RMSProp

X_clone = X.clone().detach().requires_grad_(True)

X_arr2 = gradient_descent(X_clone, torch.optim.RMSprop([X_clone], lr=lr, alpha=0.99), n_iters=n_iters)

plt.plot(X_arr2[:, 0], X_arr2[:, 1], "b")
```


```python
# RMSProp手动实现
```

```python
X_clone = X.clone().detach().requires_grad_(True)

X_arr1 = rmspropp(X_clone, lr=lr, alpha=0.99, n_iters=n_iters)

plt.plot(X_arr1[:, 0], X_arr1[:, 1], c="orange", linestyle="--", linewidth=3)
```


```python
# 绘制等高线图
```

```python
x1_grid, x2_grid = np.meshgrid(np.linspace(-7, 7, 100), np.linspace(-2, 2, 100))

y_grid = w.detach().numpy()[0, 0] * x1_grid**2 + w.detach().numpy()[1, 0] * x2_grid**2

plt.contour(x1_grid, x2_grid, y_grid, levels=30, colors="gray")

plt.legend(["SGD", "RMSProp", "Manual RMSProp"])

plt.show()

### Adam
```


Adam（Adaptive Moment Estimation，自适应矩估计）融合了Momentum和AdaGrad的方法。

v←α1v+1-α1∇

h←α2h+1-α2∇2

```python
v=v1-α1t

h=h1-α2t
```


W←W-ηvh

- η：学习率
- α1、α2：一次动量系数和二次动量系数
- t：迭代次数，从1开始
![图示](../public/images/dl/chapter-07/ch07-12.png)

可以通过torch.optim. Adam ()并设置betas权重参数元组，其中包含两个权重参数，来使用Adam。

```python
import torch

import numpy as np

import matplotlib.pyplot as plt

def adam(X, lr, betas, n_iters):
```


"""Adam手动实现"""

```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
V = torch.zeros_like(X)  # 存放历史梯度信息
```

```python
H = torch.zeros_like(X)  # 存放历史梯度信息
```

```python
for epoch in range(n_iters):
```


```python
grad = 2 * X * w.T  # 当前梯度
```

grad.squeeze_()  # 降维

```python
V = betas[0] * V + (1 - betas[0]) * grad  # 历史梯度的指数加权平均
```

```python
H = betas[1] * H + (1 - betas[1]) * grad**2  # 历史梯度平方和的指数加权平均
```

```python
V_hat = V / (1 - betas[0] ** (epoch + 1))

H_hat = H / (1 - betas[1] ** (epoch + 1))
```


X.data -= lr * V_hat / (torch.sqrt(H_hat) + 1e-8)  # 更新参数，这里H后面加1e-8防止分母为0

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

```python
return X_arr

def gradient_descent(X, optimizer, n_iters):
```


```python
X_arr = X.detach().numpy().copy()  # 拷贝，用于记录优化过程
```

```python
for epoch in range(n_iters):

y = X**2 @ w
```


y.backward()  # 反向传播

optimizer.step()  # 更新参数

optimizer.zero_grad()  # 清空梯度

```python
X_arr = np.vstack([X_arr, X.detach().numpy()])  # 记录优化过程
```

```python
return X_arr
```


```python
# 从(-7, 2)出发
```

```python
X = torch.tensor([-7, 2], dtype=torch.float32, requires_grad=True)

w = torch.tensor([[0.05], [1.0]], requires_grad=True)
```


```python
lr = 1e-1  # 学习率
```

```python
n_iters = 1000  # 迭代次数
```

```python
# 普通梯度下降
```

```python
X_clone = X.clone().detach().requires_grad_(True)

X_arr1 = gradient_descent(X_clone, torch.optim.SGD([X_clone], lr=lr), n_iters=n_iters)

plt.plot(X_arr1[:, 0], X_arr1[:, 1], "r")

# Adam

X_clone = X.clone().detach().requires_grad_(True)

X_arr2 = gradient_descent(X_clone, torch.optim.Adam([X_clone], lr=lr, betas=(0.9, 0.999)), n_iters=n_iters)

plt.plot(X_arr2[:, 0], X_arr2[:, 1], "b")
```


```python
# Adam手动实现
```

```python
X_clone = X.clone().detach().requires_grad_(True)

X_arr1 = adam(X_clone, lr=lr, betas=(0.9, 0.999), n_iters=n_iters)

plt.plot(X_arr1[:, 0], X_arr1[:, 1], c="orange", linestyle="--", linewidth=3, alpha=0.7)
```


```python
# 绘制等高线图
```

```python
x1_grid, x2_grid = np.meshgrid(np.linspace(-7, 7, 100), np.linspace(-2, 2, 100))

y_grid = w.detach().numpy()[0, 0] * x1_grid**2 + w.detach().numpy()[1, 0] * x2_grid**2

plt.contour(x1_grid, x2_grid, y_grid, levels=30, colors="gray")

plt.legend(["SGD", "Adam", "Manual Adam"])

plt.show()
```


## 应用案例：房价预测

先安装pandas和scikit-learn库：pip install pandas scikit-learn。

使用House Prices数据集：https://www.kaggle.com/c/house-prices-advanced-regression-techniques。

![图示](../public/images/dl/chapter-07/ch07-13.png)

![图示](../public/images/dl/chapter-07/ch07-14.png)

### 导入所需的模块

```python
import torch

import pandas as pd

import torch.nn as nn

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import StandardScaler, OneHotEncoder

from torch.utils.data import TensorDataset, DataLoader
```


### 特征工程

对特征进行处理，数值型特征使用均值填充缺失值，再标准化；类别型特征使用字符串“NaN”填充缺失值，再独特编码。之后构造数据集：

```python
def create_dataset():
```


"""构造数据集"""

```python
# 读取数据
```

```python
data = pd.read_csv("data/house_prices.csv")
```


```python
# 去除无关特征
```

data.drop(["Id"], axis=1, inplace=True)

```python
# 划分特征和目标
```

```python
X = data.drop("SalePrice", axis=1)

y = data["SalePrice"]
```


```python
# 筛选出数值型特征
```

```python
numerical_features = X.select_dtypes(exclude="object").columns
```


```python
# 筛选出类别型特征
```

```python
categorical_features = X.select_dtypes(include="object").columns
```


```python
# 划分训练集和测试集
```

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

```python
# 特征预处理
```

```python
#   数值型特征先用平均值填充缺失值，再进行标准化
```

```python
numerical_transformer = Pipeline(

steps=[
```


("fillna", SimpleImputer(strategy="mean")),

("std", StandardScaler()),

]

)

```python
#   类别型特征先将缺失值替换为字符串"NaN"，再进行独热编码
```

```python
categorical_transformer = Pipeline(

steps=[
```


("fillna", SimpleImputer(strategy="constant", fill_value="NaN")),

("onehot", OneHotEncoder(handle_unknown="ignore")),

]

)

```python
#   组合特征预处理器
```

```python
preprocessor = ColumnTransformer(

transformers=[
```


("num", numerical_transformer, numerical_features),

("cat", categorical_transformer, categorical_features),

]

)

```python
#   进行特征预处理
```

```python
x_train = pd.DataFrame(preprocessor.fit_transform(x_train).toarray(), columns=preprocessor.get_feature_names_out())

x_test = pd.DataFrame(preprocessor.transform(x_test).toarray(), columns=preprocessor.get_feature_names_out())
```


```python
# 构建数据集
```

```python
train_dataset = TensorDataset(torch.tensor(x_train.values).float(), torch.tensor(y_train.values).float())

test_dataset = TensorDataset(torch.tensor(x_test.values).float(), torch.tensor(y_test.values).float())
```


```python
# 返回训练集，测试集，特征数量
```

```python
return train_dataset, test_dataset, x_train.shape[1]
```


train_dataset, test_dataset, feature_num = create_dataset()

### 搭建模型

```python
# 搭建模型
```

```python
model = nn.Sequential(

nn.Linear(feature_num, 128),

nn.BatchNorm1d(128),

nn.ReLU(),

nn.Dropout(0.2),

nn.Linear(128, 1),
```


)

### 损失函数

关于房价的预测我们更加关心相对误差y-yy而非绝对误差y-y，比如房价原本20万元而误差10万元，那么误差可能难以接受；但若房价原本1000万元而误差为10万元，那误差可能并不算大。因此这里我们使用对数来衡量误差：

```python
Loss=1ni=1nlogy-logy2
```


```python
# 损失函数
```

```python
def log_rmse(pred, target):

mse = nn.MSELoss()
```


pred.squeeze_()

```python
pred = torch.clamp(pred, 1, float("inf"))  # 限制输出在1到正无穷之间
```

```python
return torch.sqrt(mse(torch.log(pred), torch.log(target)))
```


### 模型训练

```python
# 模型训练
```

```python
def train(model, train_dataset, test_dataset, lr, epoch_num, batch_size, device):

def init_weight(layer):
```


```python
# 对线性层的权重进行初始化
```

```python
if type(layer) == nn.Linear:

nn.init.xavier_normal_(layer.weight)
```


model.apply(init_weight)  # 初始化参数

```python
model = model.to(device)  # 将模型加载到设备中
```

```python
optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 优化器
```

```python
train_loss_list = []  # 记录训练损失
```

```python
test_loss_list = []  # 记录验证损失
```

```python
for epoch in range(epoch_num):
```


```python
# 训练过程
```

model.train()  # 将模型设置为训练模式

```python
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

train_loss_accumulate = 0
```


```python
# 训练模型
```

```python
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
loss_value = log_rmse(output, y)
```


optimizer.zero_grad()

loss_value.backward()

optimizer.step()

```python
# 累加损失
```

train_loss_accumulate += loss_value.item()

```python
# 打印进度条
```

```python
print(f"\repoch:{epoch:0>3}[{'='*(int((batch_count+1) / len(train_loader)* 50 )):<50}]", end="")
```


```python
this_train_loss = train_loss_accumulate / len(train_loader)  # 计算平均损失
```

train_loss_list.append(this_train_loss)  # 记录训练损失

```python
# 验证过程
```

model.eval()  # 将模型设置为评估模式

```python
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=True)

test_loss_accumulate = 0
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
# 累加损失
```

test_loss_accumulate += loss_value.item()

```python
this_test_loss = test_loss_accumulate / len(test_loader)  # 计算平均损失
```

test_loss_list.append(this_test_loss)  # 记录验证损失

```python
# 打印训练损失，验证损失
```

```python
print(f" train_loss:{this_train_loss:.6f}, test_loss:{this_test_loss:.6f}")

return train_loss_list, test_loss_list
```


```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 如果cude可用则使用cuda，否则使用cpu
```

train_loss_list, test_loss_list = train(model, train_dataset, test_dataset, 0.1, 200, 64, device)

plt.plot(train_loss_list, "r-", label="train_loss", linewidth=3)  # 绘制训练损失

plt.plot(test_loss_list, "k--", label="test_loss", linewidth=2)  # 绘制验证损失

```python
plt.legend()

plt.show()
```
