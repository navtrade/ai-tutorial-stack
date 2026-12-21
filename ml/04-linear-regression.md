# 线性回归

> 本文对应大模型技术课程《机器学习》V1.3.1 教程，原文章节：**线性回归**。

## 线性回归简介

### 什么是线性回归

线性回归（Linear Regression）是一种用于建模两个或多个变量之间线性关系的统计方法。它通过拟合一条直线（或超平面）来描述自变量（输入特征）与因变量（输出目标）之间的关联，并可用于预测或分析变量间的影响关系。

假设因变量$y$与自变量$x_{1},x_{2},\ldots,x_{n}$之间的关系可以用如下线性方程表示：

$$
y=\beta_{0}+\beta_{1}x_{1}+\beta_{2}x_{2}+\ldots+\beta_{n}x_{n}
$$

$\beta_{0}$：截距，模型在自变量全为0时的基准值

$\beta_{1},\beta_{2},\ldots,\beta_{n}$：自变量的系数，表示每个自变量对因变量的影响程度

通过估计这些系数，使模型预测值尽可能接近真实值。

一元线性回归

仅有一个自变量：$y=\beta_{0}+\beta_{1}x_{1}$。

![图示](../public/images/ml/04-linear-regression/033.png)

多元线性回归

包含多个自变量：$y=\beta_{0}+\beta_{1}x_{1}+\beta_{2}x_{2}+\ldots+\beta_{n}x_{n}$。

![图示](../public/images/ml/04-linear-regression/034.png)

### 线性回归应用场景

GDP预测：用历史数据（如投资、消费、出口）建立回归模型，预测GDP增长趋势。

广告效果评估：量化不同渠道广告投入对销售额的影响，优化预算分配。

药物剂量研究：分析药物剂量与患者生理指标（如血压、血糖）之间的关系。

产品质量控制：通过生产参数（温度、压力、原料配比）预测产品性能（如强度、耐久）。

政策效果评估：分析最低工资政策对就业率的影响，或环保法规对污染排放的抑制作用。

气候变化建模：用工业排放量、森林覆盖率等变量预测全球气温变化趋势。

### API使用

例如，某中学教师想研究学生每周学习时间（小时）与数学考试成绩（0-100分）之间的关系，并预测学生成绩。

```python
from sklearn.linear_model import LinearRegression

# 自变量，每周学习时长
X = [[5], [8], [10], [12], [15], [3], [7], [9], [14], [6]]
# 因变量，数学考试成绩
y = [55, 65, 70, 75, 85, 50, 60, 72, 80, 58]
# 实例化线性回归模型
model = LinearRegression()
# 模型训练
model.fit(X, y)
# 系数，每周每学习1小时，成绩会增加多少分
print(model.coef_)
# 截距
print(model.intercept_)
# 预测,每周学习11小时，成绩可能是多少分
print(model.predict([[11]]))
```

![图示](../public/images/ml/04-linear-regression/035.png)

## 线性回归求解

### 损失函数

模型的预测值与真实值之间存在误差。

![图示](../public/images/ml/04-linear-regression/036.png)

损失函数用于衡量模型预测值与真实值之间的误差，并通过最小化损失函数来优化模型参数。当损失函数最小时，得到的自变量系数就是最优解。

均方误差（MSE）

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}{(f(x_{i})-y_{i})}^{2}
$$

$n$：样本个数。

$y_{i}$：第i个样本的真实值。

$f(x_{i})$：第i个样本的预测值。

均方误差是回归任务中最常用的损失函数。均方误差对应了欧氏距离。基于均方误差最小化来进行模型求解的方法称为“最小二乘法”。在线性回归中，最小二乘法就是试图找到一条直线（或超平面），使所有样本到直线（或超平面）上的欧氏距离之和最小。

均方误差的特点

均方误差对大误差比较敏感，因为平方项会放大较大的误差（如误差2→4，误差10→100）。

均方误差是凸函数，存在全局的唯一最小值，平方项又使损失函数处处可导，便于求解最优参数。

最小二乘法（最小化MSE）的解析解可通过矩阵运算直接求出（如$\beta={(X^{T}X)}^{-1}X^{T}y$）。

若误差服从正态分布，则均方误差对应极大似然估计，是最优的损失函数。

误差服从正态分布时，均方误差与极大似然估计的关系

假设因变量$y$与自变量$x$的关系为$y_{i}=\beta^{T}x_{i}+\varepsilon_{i}$，$\varepsilon_{i}$为误差项。

当误差独立且具有相同分布，并且都服从正态分布时：

$$
p(\varepsilon_{i})=\frac{1}{\sqrt{2\pi\sigma^{2} }}\exp(-\frac{ {\varepsilon_{i} }^{2} }{2\sigma^{2} })
$$

将$y_{i}$与$x_{i}$代入：

$$
p(y_{i}|x_{i};\beta)=\frac{1}{\sqrt{2\pi\sigma^{2} }}\exp(-\frac{ {\left( y_{i}-\beta^{T}x_{i} \right)}^{2} }{2\sigma^{2} })
$$

似然函数：

$$
L\left( \beta \right)=\prod_{i=1}^{n}p(y_{i}|x_{i};\beta)=\prod_{i=1}^{n}\frac{1}{\sqrt{2\pi\sigma^{2} }}\exp(-\frac{ {\left( y_{i}-\beta^{T}x_{i} \right)}^{2} }{2\sigma^{2} })
$$

对数似然函数：

$$
=-nln\sqrt{2\pi}\sigma-\frac{1}{2\sigma^{2} }\sum_{i=1}^{n}{\left( y_{i}-\beta^{T}x_{i} \right)}^{2}
$$

为使似然函数最大，需求解$\frac{1}{2\sigma^{2} }\sum_{i=1}^{n}{\left( y_{i}-\beta^{T}x_{i} \right)}^{2}=\frac{1}{2\sigma^{2} }\sum_{i=1}^{n}{\left( y_{i}-f(x_{i}) \right)}^{2}$的最小值，发现其与均方误差直接相关。即最大化对数似然函数等价于最小化均方误差。

平均绝对误差（MAE）

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}\left| f(x_{i})-y_{i} \right|
$$

平均绝对误差受异常值影响较小，但对小误差的惩罚较弱。适用与数据中存在显著异常值（如金融风险预测）的场景。

### 一元线性回归解析解

对于一元线性回归，有

$$
f\left( x_{i} \right)=\beta_{0}+\beta_{1}x_{i}
$$

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}{(\beta_{0}+\beta_{1}x_{i}-y_{i})}^{2}
$$

对$\beta_{0}$求偏导：

$$
=\frac{2}{n}\sum_{i=1}^{n}(\beta_{0}+\beta_{1}x_{i}-y_{i})
$$

令偏导等于0：

$$
=\overline{y}-\beta_{1}\overline{x}
$$

对$\beta_{1}$求偏导：

$$
=\frac{2}{n}\sum_{i=1}^{n}(\beta_{0}+\beta_{1}x_{i}-y_{i})x_{i}
$$

将$\beta_{0}=\overline{y}-\beta_{1}\overline{x}$代入：

$$
=\frac{2}{n}\sum_{i=1}^{n}(\beta_{1}\left( x_{i}^{2}-x_{i}\overline{x} \right)+x_{i}\left( \overline{y}-y_{i} \right))
$$

令偏导等于0：

$$
\frac{2}{n}\sum_{i=1}^{n}\left( \beta_{1}\left( x_{i}^{2}-x_{i}\overline{x} \right)+x_{i}\left( \overline{y}-y_{i} \right) \right)=0
$$

$$
\beta_{1}\sum_{i=1}^{n}\left( x_{i}^{2}-x_{i}\overline{x} \right)=\sum_{i=1}^{n}x_{i}\left( y_{i}-\overline{y} \right)
$$

解得：

$$
=\frac{\sum_{i=1}^{n}\left( x_{i}-\overline{x} \right)\left( y_{i}-\overline{y} \right)+\overline{x}\sum_{i=1}^{n}\left( y_{i}-\overline{y} \right)}{\sum_{i=1}^{n}\left( x_{i}-\overline{x} \right)\left( x_{i}-\overline{x} \right)+\overline{x}\sum_{i=1}^{n}\left( x_{i}-\overline{x} \right)}
$$

其中$\sum_{i=1}^{n}\left( y_{i}-\overline{y} \right)=\sum_{i=1}^{n}y_{i}-n\overline{y}=0$，$\sum_{i=1}^{n}\left( x_{i}-\overline{x} \right)=\sum_{i=1}^{n}x_{i}-n\overline{x}=0$

所以

$$
\beta_{1}=\frac{\sum_{i=1}^{n}\left( x_{i}-\overline{x} \right)\left( y_{i}-\overline{y} \right)}{\sum_{i=1}^{n}{\left( x_{i}-\overline{x} \right)}^{2} }
$$

以前述学生每周学习时间（小时）与数学考试成绩（0-100分）之间的关系为例：

```python
# 自变量，每周学习时长
X = [[5], [8], [10], [12], [15], [3], [7], [9], [14], [6]]
# 因变量，数学考试成绩
y = [55, 65, 70, 75, 85, 50, 60, 72, 80, 58]
```

$$
\beta_{0}=\overline{y}-\beta_{1}\overline{x}=67-2.8707\times8.9=41.4507
$$

解得$\beta=\begin{matrix} 41.4507 \\ 2.8707 \end{matrix}$

### 正规方程法（解析法）

正规方程法介绍

正规方程法（Normal Equation）是一种用于求解线性回归的解析解的方法。它基于最小二乘法，通过求解矩阵方程来直接获得参数值。

将损失函数转换为矩阵形式：

$$
={\frac{1}{n}\left( X\beta-y \right)}^{T}\left( X\beta-y \right)
$$

$X$：$n\times(m+1)$的矩阵，包含一个全1的列

$$
X=\begin{matrix} 1 & x_{11} & x_{12} & \cdots & x_{1m} \\ 1 & x_{21} & x_{22} & \cdots & x_{2m} \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 1 & x_{n1} & x_{n2} & \cdots & x_{nm} \end{matrix}
$$

$\beta$：$(m+1)\times1$的参数向量（包含截距项$\beta_{0}$）

$$
\beta=\begin{matrix} \beta_{0} \\ \beta_{1} \\ \vdots \\ \beta_{m} \end{matrix}
$$

$y$：$n\times1$的因变量向量

对$\beta$求偏导

$$
=\frac{2}{n}X^{T}\left( X\beta-y \right)
$$

当$X^{T}X$为满秩矩阵或正定矩阵时，令偏导等于0

$$
\frac{2}{n}X^{T}X\beta-{\frac{2}{n}X}^{T}y=0
$$

$$
X^{T}X\beta=X^{T}y
$$

$$
\beta={ {\left( X^{T}X \right)}^{-1}X}^{T}y
$$

正规方程法适用于特征数量较少的情况。当特征数量较大时，计算逆矩阵的复杂度会显著增加，此时梯度下降法更为适用。

API使用

```python
# fit_intercept: 是否计算偏置
model = sklearn.linear_model.LinearRegression(fit_intercept=True)
model.fit([[0, 3], [1, 2], [2, 1]], [0, 1, 2])
# coef_: 系数
print(model.coef_)
# intercept_: 偏置
print(model.intercept_)
```

### 梯度下降法

更新公式

梯度下降法（Gradient Descent）是一种用于最小化目标函数的迭代优化算法。核心是沿着目标函数（如损失函数）的负梯度方向逐步调整参数，从而逼近函数的最小值。梯度方向指示了函数增长最快的方向，因此负梯度方向是函数下降最快的方向。

假设目标函数为$\ J(\beta)$，其中$\beta$是模型参数。梯度下降的更新公式为：

$$
\beta_{t+1}=\beta_{t}-\alpha\cdot\nabla J(\beta_{t})
$$

$\alpha$：学习率（Learning Rate），用于控制步长

$\nabla J(\beta_{t})$：目标函数在$\beta_{t}$处的梯度（偏导数组成的向量）

计算示例

以前述学生每周学习时间（小时）与数学考试成绩（0-100分）之间的关系为例。

自变量（学习时长）$x={\left[ \begin{matrix} 5 & 8 & 10 & 12 & 15 & 3 & 7 & 9 & 14 & 6 \end{matrix} \right$}^{T}]。

因变量（数学考试成绩）$y={\left[ \begin{matrix} 55 & 65 & 70 & 75 & 85 & 50 & 60 & 72 & 80 & 58 \end{matrix} \right$}^{T}] 。

求$\beta={\left[ \begin{matrix} \beta_{0} & \beta_{1} \end{matrix} \right$}^{T}] 使得损失函数$\ J(\beta)=\frac{1}{n}\sum_{i=1}^{n}{(f(x_{i})-y_{i})}^{2}$最小，为此需要求出损失函数相对$\beta$的梯度。

$x$添加一列1，转换为$X={\left[ \begin{matrix} 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\ 5 & 8 & 10 & 12 & 15 & 3 & 7 & 9 & 14 & 6 \end{matrix} \right$}^{T}]。则损失函数

$J(\beta)=\frac{1}{n}{\left\| X\beta-y \right\|}_{2}^{2}$。

求得损失函数的梯度

$$
\nabla J\left( \beta \right)=\frac{2}{n}X^{T}\left( X\beta-y \right)
$$

使用梯度下降法求解$\beta={\left[ \begin{matrix} \beta_{0} & \beta_{1} \end{matrix} \right$}^{T}]。

$\beta$初始值取${\left[ \begin{matrix} 1 & 1 \end{matrix} \right$}^{T}]

学习率$\alpha$取0.01

$$
\nabla J\left( \beta \right)=\frac{2}{n}X^{T}\left( X\beta-y \right)
$$

$$
\beta_{n}=\begin{matrix} 41.45069394 \\ 2.87070855 \end{matrix}，J\left( \beta_{n} \right)=2.98115413，\nabla J\left( \beta_{n} \right)=\begin{matrix} -2.33768560\times{10}^{-12} \\ 1.17950094\times{10}^{-13} \end{matrix}
$$

![图示](../public/images/ml/04-linear-regression/037.png)

示例代码：

```python
import numpy as np

def J(beta):
```

"""目标函数"""

```python
    return np.sum((X @ beta - y) ** 2, axis=0).reshape(-1, 1) / n

def gradient(beta):
```

"""梯度"""

```python
    return X.T @ (X @ beta - y) / n * 2
```

X = np.array([[5], [8], [10], [12], [15], [3], [7], [9], [14], [6]])  # 自变量，每周学习时长

y = np.array([[55], [65], [70], [75], [85], [50], [60], [72], [80], [58]])  # 因变量，数学考试成绩

beta = np.array([[1], [1]])  # 初始化参数

n = X.shape[0]  # 样本数

X = np.hstack([np.ones((n, 1)), X])  # X添加一列1，与偏置项相乘

alpha = 1e-2  # 学习率

epoch = 0  # 迭代次数

```python
while (j := J(beta)) > 1e-10 and (epoch := epoch + 1) <= 10000:
```

grad = gradient(beta)  # 求解梯度

```python
    if epoch % 1000 == 0:
        print(f"beta={beta.reshape(-1)}\tJ={j.reshape(-1)}")
```

beta = beta - alpha * grad  # 更新参数

学习率的选择

学习率过大：可能导致跳过最优解，甚至发散。

学习率过小：收敛速度慢，易陷入局部极小。

自适应学习率：高级优化器（如Adam、Adagrad）动态调整学习率以提升性能。

梯度下降法常见问题

特征缩放

通常需要提前对特征进行缩放（如标准化或归一化），以加快收敛速度。

局部极小值、鞍点问题

可能陷入局部极小值（非全局最优解），或遇到鞍点（梯度为零但非极值点）。

解决方案：使用动量（Momentum）、自适应优化器（如Adam）或二阶方法（如牛顿法）。

API使用

```python
model = sklearn.linear_model.SGDRegressor(
```

loss="squared_error",  # 损失函数，默认为均方误差

fit_intercept=True,  # 是否计算偏置

learning_rate="constant",  # 学习率策略

eta0=0.1,  # 初始学习率

max_iter=1000,  # 最大迭代次数

tol=1e-8,  # 损失值变化量小于tol时停止迭代

)

```python
model.fit([[0, 3], [1, 2], [2, 1]], [0, 1, 2])
# coef_: 系数
print(model.coef_)
# intercept_: 偏置
print(model.intercept_)
```

## 案例：广告投放效果预测

### 数据集说明

Advertising数据集：[Hyperlink]。

ID：序号

TV：电视广告投放金额，单位千元

Radio：广播广告投放金额，单位千元

Newspaper：报纸广告投放金额，单位千元

Sales：销售额，单位百万元

### 使用线性回归预测广告投放效果

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler  # 标准化
from sklearn.model_selection import train_test_split  # 划分数据集
from sklearn.linear_model import LinearRegression, SGDRegressor  # 线性回归-正规方程，线性回归-随机梯度下降
from sklearn.metrics import mean_squared_error  # 均方误差

# 加载数据集
advertising = pd.read_csv("data/advertising.csv")
advertising.drop(advertising.columns[0], axis=1, inplace=True)
advertising.dropna(inplace=True)
advertising.info()
print(advertising.head())

# 划分训练集与测试集
X = advertising.drop("Sales", axis=1)
y = advertising["Sales"]
```

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

```python
# 标准化
preprocessor = StandardScaler()
```

x_train = preprocessor.fit_transform(x_train)  # 计算训练集的均值和标准差，并标准化训练集

x_test = preprocessor.transform(x_test)  # 使用训练集的均值和标准差对测试集标准化

```python
# 使用正规方程法拟合线性回归模型
normal_equation = LinearRegression()
normal_equation.fit(x_train, y_train)
print("正规方程法解得模型系数:", normal_equation.coef_)
print("正规方程法解得模型偏置:", normal_equation.intercept_)

# 使用随机梯度下降法拟合线性回归模型
gradient_descent = SGDRegressor()
gradient_descent.fit(x_train, y_train)
print("随机梯度下降法解得模型系数:", gradient_descent.coef_)
print("随机梯度下降法解得模型偏置:", gradient_descent.intercept_)

# 使用均方误差评估模型
print("正规方程法均方误差:", mean_squared_error(y_test, normal_equation.predict(x_test)))
print("随机梯度下降法均方误差:", mean_squared_error(y_test, gradient_descent.predict(x_test)))
```
