# 线性代数

> 本文对应大模型技术课程《数学基础》V1.2.1 教程，原文章节：**线性代数**。

## 标量与向量

### 标量与向量的概念

标量（scalar）

标量是一个单独的数，只有大小。

向量（vector）

向量由标量组成，有大小有方向。

行向量：$\left( \begin{matrix} 2 & 5 & 8 \end{matrix} \right)$

列向量：$\left( \begin{matrix} 2 \\ 5 \\ 8 \end{matrix} \right)$

### 向量运算

向量转置：列向量转置结果为行向量

$$
x^{T}=\left( \begin{matrix} 2 & 5 & 8 \end{matrix} \right)
$$

向量相加：对应元素相加

$$
\left( \begin{matrix} 2 \\ 5 \\ 8 \end{matrix} \right)+\left( \begin{matrix} 1 \\ 3 \\ 7 \end{matrix} \right)=\left( \begin{matrix} 3 \\ 8 \\ 15 \end{matrix} \right)
$$

向量与标量相乘：标量与向量每个元素相乘

$$
3\times\left( \begin{matrix} 2 \\ 5 \\ 8 \end{matrix} \right)=\left( \begin{matrix} 6 \\ 15 \\ 24 \end{matrix} \right)
$$

向量内积：又称向量点乘，两向量对应元素乘积之和，结果为标量

$$
\left\langle x,y \right\rangle=\left\langle \left( \begin{matrix} 2 \\ 5 \\ 8 \end{matrix} \right),\left( \begin{matrix} 1 \\ 3 \\ 7 \end{matrix} \right) \right\rangle=2+15+56=73
$$

两向量之间夹角表示为

$$
\cos\theta=\frac{\left\langle x,y \right\rangle}{\sqrt{\left\langle x,x \right\rangle}\sqrt{\left\langle y,y \right\rangle} }
$$

### 向量范数

范数（norm）是具有“长度”概念的函数。

L0范数（也称0范数）

$$
{\left\| x \right\|}_{0}=非零元素的个数
$$

例如：

$$
x=\left( \begin{matrix} 0 \\ 2 \\ -1 \end{matrix} \right),{\left\| x \right\|}_{0}=2
$$

L1范数（也称和范数或1范数）

$$
{\left\| x \right\|}_{1}=\sum_{i=1}^{m}\left| x_{i} \right|=\left| x_{1} \right|+\ldots+\left| x_{m} \right|
$$

例如：

$$
x=\left( \begin{matrix} 0 \\ 2 \\ -1 \end{matrix} \right),\ {\left\| x \right\|}_{1}=0+2+1=3
$$

L2范数（也称欧几里得范数或2范数）

$$
{\left\| x \right\|}_{2}={\left( \sum_{i=1}^{m}{\left| x_{i} \right|}^{2} \right)}^{\frac{1}{2} }=\sqrt{\left( {\left| x_{1} \right|}^{2}+\ldots+{\left| x_{m} \right|}^{2} \right)}
$$

例如：

$$
x=\left( \begin{matrix} 0 \\ 2 \\ -1 \end{matrix} \right),\ {\left\| x \right\|}_{2}=\sqrt{0+4+1}=\sqrt{5}
$$

Lp范数

$$
{\left\| x \right\|}_{p}={\left( \sum_{i=1}^{m}{\left| x_{i} \right|}^{p} \right)}^{\frac{1}{p} }={\left( {\left| x_{1} \right|}^{p}+\ldots+{\left| x_{m} \right|}^{p} \right)}^{\frac{1}{p} }
$$

在numpy中，可以利用linalg.norm 函数方便地计算向量的范数。

## 矩阵与张量

### 矩阵的概念

一个$m\times n$的矩阵（matrix）是一个有m行n列元素的矩形阵列。用$R^{m\times n}$表示所有$m\times n$实数矩阵的向量空间。

$\left[ \begin{matrix} 1 & 2 \\ 3 & 5 \\ 4 & 8 \end{matrix} \right$\in R^{3\times2}]

方阵：行数等于列数的矩阵

$\left[ \begin{matrix} 1 & 2 \\ 3 & 4 \end{matrix} \right$\in R^{2\times2}]

对角矩阵：主对角线以外元素全为0的方阵

$$
\left[ \begin{matrix} 1 & 0 & 0 \\ 0 & 5 & 0 \\ 0 & 0 & 9 \end{matrix} \right]
$$

单位矩阵：主对角线元素全为1的对角矩阵

$$
I_{3\times3}=\left[ \begin{matrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{matrix} \right]
$$

### 矩阵乘法

矩阵乘法运算

两个矩阵的乘法仅当矩阵$A$的列数和矩阵$B$的行数相等时才能定义。如$A\in R^{m\times n}$，$B\in R^{n\times p}$，它们的乘积$AB\in R^{m\times p}$

${\left[ AB \right$}_{ij}=a_{i1}b_{1j}+a_{i2}b_{2j}+\ldots+a_{in}b_{nj}=\sum_{r=1}^{n}a_{ik}b_{kj}]

例如：

$\left[ \begin{matrix} 1 & 0 & 2 \\ -1 & 3 & 1 \end{matrix} \right$\times\left[ \begin{matrix} 3 & 1 \\ 2 & 1 \\ 1 & 0 \end{matrix} \right]=\left[ \begin{matrix} 1\times3+0\times2+2\times1 & 1\times1+0\times1+2\times0 \\ \left( -1 \right)\times3+3\times2+1\times1 & \left( -1 \right)\times1+3\times1+1\times0 \end{matrix} \right]=\left[ \begin{matrix} 5 & 1 \\ 4 & 2 \end{matrix} \right]]

特别地，矩阵与单位矩阵相乘等于矩阵本身：

$AI=A\left( A\in R^{m\times n},I\in R^{n\times n} \right)$ 或 $IA=A\left( I\in R^{n\times n},A\in R^{n\times m} \right)$

例如：

$AI=\left[ \begin{matrix} 1 & 2 \\ 3 & 5 \\ 4 & 8 \end{matrix} \right$\times\left[ \begin{matrix} 1 & 0 \\ 0 & 1 \end{matrix} \right]=\left[ \begin{matrix} 1\times1+2\times0 & 1\times0+2\times1 \\ 3\times1+5\times0 & 3\times0+5\times1 \\ 4\times1+8\times0 & 4\times0+8\times1 \end{matrix} \right]=\left[ \begin{matrix} 1 & 2 \\ 3 & 5 \\ 4 & 8 \end{matrix} \right]=A]

矩阵乘法的性质

矩阵乘法满足结合律、左分配律和右分配律。不满足交换律即$AB\neq BA$。

结合律：若$A\in R^{m\times n},B\in R^{n\times p},C\in R^{p\times q}$，则$\left( AB \right)C=A\left( BC \right)$

左分配律：若$A\in R^{m\times n},B\in R^{m\times n},C\in R^{n\times p}$，则$\left( A+B \right)C=AC+BC$

右分配律：若$A\in R^{m\times n},B\in R^{n\times p},C\in R^{n\times p}$，则$A\left( B+C \right)=AB+AC$

### 矩阵转置

矩阵转置运算

矩阵$A\in R^{m\times n}$的转置是一个$n\times m$的矩阵，记为$A^{T}$。其中的第$i$个行向量是原矩阵的第$i$个列向量；或者说，转置矩阵$A^{T}$第$i$行第$j$列的元素是原矩阵$A$第$j$行第$i$列的元素。

$A^{T}=\left[ \begin{matrix} 1 & 3 & 4 \\ 2 & 5 & 8 \end{matrix} \right$\in R^{2\times3}]

矩阵转置的性质

$$
{\left( A^{T} \right)}^{T}=A
$$

$$
{\left( A+B \right)}^{T}=A^{T}+B^{T}
$$

$$
{\left( kA \right)}^{T}={kA}^{T}
$$

$$
{\left( AB \right)}^{T}=B^{T}A^{T}
$$

### 矩阵的逆

对于方阵$A$，如果存在另一个方阵$A^{-1}$，使得$AA^{-1}=I$成立，此时$A^{-1}A=I$也同样成立。称$A^{-1}$为$A$的逆矩阵。例如：

$AA^{-1}=\left[ \begin{matrix} 1 & 2 \\ 3 & 5 \end{matrix} \right$\times\left[ \begin{matrix} -5 & 2 \\ 3 & -1 \end{matrix} \right]=\left[ \begin{matrix} 1\times\left( -5 \right)+2\times3 & 1\times2+2\times\left( -1 \right) \\ 3\times\left( -5 \right)+3\times5 & 3\times2+5\times\left( -1 \right) \end{matrix} \right]=\left[ \begin{matrix} 1 & 0 \\ 0 & 1 \end{matrix} \right]=I]

### 其他矩阵运算

矩阵的向量化

矩阵$A\in R^{m\times n}$的向量化$vec\left( A \right)$将矩阵$A$的元素按列排列成一个$mn\times1$的向量。

$vec\left( A \right)={\left[ a_{11},\ldots a_{m1},\ldots a_{1n},\ldots a_{mn} \right$}^{T}]

矩阵也可以转化为行向量$rvec\left( A \right)$，称为矩阵的行向量化。

$$
rvec\left( A \right)=\left[ a_{11},\ldots a_{1n},\ldots a_{m1},\ldots a_{mn} \right]
$$

例如：$A=\left[ \begin{matrix} 1 & 2 \\ 3 & 4 \end{matrix} \right$,vec\left( A \right)=\left( \begin{matrix} 1 \\ 3 \\ 2 \\ 4 \end{matrix} \right),\ rvec\left( A \right)=\left( \begin{matrix} 1 & 2 & 3 & 4 \end{matrix} \right)]。

矩阵的内积

矩阵$A\in R^{m\times n}$和矩阵$B\in R^{m\times n}$的内积记作$\left\langle A,B \right\rangle$，它是两个矩阵对应元素乘积之和，是一个标量。

$$
\left\langle A,B \right\rangle=\left\langle vec\left( A \right),vec\left( B \right) \right\rangle=\suma_{i,j}b_{i,j}
$$

矩阵的Hadamard积

矩阵$A\in R^{m\times n}$和矩阵$B\in R^{m\times n}$的Hadamard积记作$A\bigodot B$，它是两个矩阵对应元素的乘积，是一个$m\times n$的矩阵。

$$
{\left( A\bigodot B \right)}_{ij}=a_{ij}b_{ij}
$$

矩阵的Kronecker积

矩阵$A\in R^{m\times n}$和矩阵$B\in R^{p\times q}$的Kronecker积记作$A\bigotimes B$，它是矩阵$A$中每个元素与矩阵$B$的乘积，是一个$mp\times nq$的矩阵。

$\begin{aligned} {\left( A\bigotimes B \right)}_{ij}=&\left[ \begin{matrix} a_{1}B & a_{2}B & \cdots & a_{n}B \end{matrix} \right$ \\ =&{\left[ \begin{matrix} a_{ij}B \end{matrix} \right]}_{i=1,j=1}^{m,n} \\ =&\left[ \begin{matrix} a_{11}B & a_{12}B & \cdots & a_{1n}B \\ a_{21}B & a_{22}B & \cdots & a_{2n}B \\ \vdots & \vdots & \ddots & \vdots \\ a_{m1}B & a_{m2}B & \cdots & a_{mn}B \end{matrix} \right] \end{aligned}]

Kronecker积也称为直积或张量积。

### 张量

张量（tensor）可视为多维数组，是标量，1维向量和2维矩阵的n维推广。

例如：3维张量

$\left[ \begin{matrix} \left[ \begin{matrix} 1 & 2 \\ 3 & 5 \\ 4 & 8 \end{matrix} \right$ & \left[ \begin{matrix} 3 & 2 \\ 1 & 6 \\ 7 & 3 \end{matrix} \right] & \left[ \begin{matrix} 5 & 6 \\ 9 & 1 \\ 2 & 4 \end{matrix} \right] \end{matrix} \right]]

## 矩阵求导

矩阵求导的本质就是函数对变元的每个元素逐个求导，只是写成了向量、矩阵的形式。

为方便理解，这里对变元（自变量）和函数作统一的符号规定：

$x={\left[ x_{1},x_{2},\ldots,x_{m} \right$}^{T}\in R^{m}]为实向量变元。

$X={\left[ x_{1},x_{2},\ldots,x_{m} \right$}^{T}\in R^{m\times n}]为实矩阵变元。

$f\left( x \right)\in R$为实标量函数，其变元$x$为实向量。

$f\left( X \right)\in R$为实标量函数，其变元$X$为实矩阵。

$f\left( x \right)\in R^{p}$为实向量函数，其变元$x$为实向量。

$f\left( X \right)\in R^{p}$为实向量函数，其变元$X$为实矩阵。

当然，函数也可以是矩阵形式F，可以看作是向量函数的扩展。

### 典型计算场景

（1）标量$f\left( x \right)$对向量$x$求导

数学上，一般定义向量为列向量形式。由于$x={\left[ x_{1},x_{2},\ldots,x_{m} \right$}^{T}]，所以

$$
f\left( x \right)=\ f\left( x_{1},x_{2},\ldots,x_{m} \right)
$$

它对向量变元$\ x$求导，本质就是对$\ x$的每个元素求偏导：

$\frac{\partial f(x)}{\partial x}={\left[ \frac{\partial f}{\partial x_{1} },\frac{\partial f}{\partial x_{2} },\ldots,\frac{\partial f}{\partial x_{m} } \right$}^{T}]

例如：

函数 $f\left( x_{1},x_{2} \right)={x_{1} }^{2}+x_{1}x_{2}+{2x_{2} }^{2}$，令$x={\left[ x_{1},x_{2} \right$}^{T}]，则

$\frac{\partial f(x)}{\partial x}={\left[ \frac{\partial f}{\partial x_{1} },\frac{\partial f}{\partial x_{2} } \right$}^{T}={\left[ 2x_{1}+x_{2},{\ x}_{1}+{4x}_{2} \right]}^{T}=\left[ \begin{aligned} 2x_{1}+x_{2} \\ x_{1}+{4x}_{2} \end{aligned} \right]]

（2）标量$f\left( x \right)$对矩阵$X$求导

变元$\ X$是一个$m\times n$的矩阵，可以看成是m个行向量的组合，每个向量维度为n。

$X={\left[ x_{1},x_{2},\ldots,x_{m} \right$}^{T}={\left[ \begin{aligned} x_{11}\ \ x_{21}\ \ldots\ \ x_{m1} \\ x_{12}\ \ x_{22}\ \ldots\ \ x_{m2} \\ \vdots\ \ \ \ \ \vdots\ \ \ \ \ \ddots\ \ \ \ \ \vdots \\ x_{1n}\ \ x_{2n}\ \ldots\ \ x_{mn} \end{aligned} \right]}^{T}=\left[ \begin{aligned} x_{11}\ \ x_{12}\ \ldots\ \ x_{1n} \\ x_{21}\ \ x_{22}\ \ldots\ \ x_{2n} \\ \vdots\ \ \ \ \ \vdots\ \ \ \ \ \ddots\ \ \ \ \ \vdots \\ x_{m1}\ \ x_{m2}\ \ldots\ \ x_{mn} \end{aligned} \right]\in R^{m\times n}]

那么f对X求导，同样也是对其中的每个元素求导，结果形状与X相同：

$\frac{\partial f(X)}{\partial X}={\left[ \frac{\partial f}{\partial x_{1} },\frac{\partial f}{\partial x_{2} },\ldots,\frac{\partial f}{\partial x_{m} } \right$}^{T}={\left[ \begin{aligned} \frac{\partial f}{\partial x_{11} }\ \ \frac{\partial f}{\partial x_{21} }\ \ldots\ \ \frac{\partial f}{\partial x_{m1} } \\ \frac{\partial f}{\partial x_{12} }\ \ \frac{\partial f}{\partial x_{22} }\ \ldots\ \ \frac{\partial f}{\partial x_{m2} } \\ \vdots\ \ \ \ \ \ \ \ \vdots\ \ \ \ \ \ \ \ddots\ \ \ \ \ \ \ \vdots \\ \frac{\partial f}{\partial x_{1n} }\ \ \frac{\partial f}{\partial x_{2n} }\ \ldots\ \ \frac{\partial f}{\partial x_{mn} } \end{aligned} \right]}^{T}=\left[ \begin{aligned} \frac{\partial f}{\partial x_{11} }\ \ \frac{\partial f}{\partial x_{12} }\ \ldots\ \ \frac{\partial f}{\partial x_{1n} } \\ \frac{\partial f}{\partial x_{21} }\ \ \frac{\partial f}{\partial x_{22} }\ \ldots\ \ \frac{\partial f}{\partial x_{2n} } \\ \vdots\ \ \ \ \ \ \ \ \vdots\ \ \ \ \ \ \ \ddots\ \ \ \ \ \ \ \vdots \\ \frac{\partial f}{\partial x_{m1} }\ \ \frac{\partial f}{\partial x_{m2} }\ \ldots\ \ \frac{\partial f}{\partial x_{mn} } \end{aligned} \right]]

（3）向量$f\left( x \right)$对标量$x$求导

对于向量函数f，可以写为：

$f\left( x \right)=\ {\left[ f_{1}(x),f_{2}(x),\ldots,f_{p}(x) \right$}^{T}]

显然，此时的f可以看作多个函数的组合，对x求导时，只要让其中的每个元素分别对x求导即可：

$\frac{\partial f(x)}{\partial x}={\left[ \frac{\partial f_{1} }{\partial x},\frac{\partial f_{2} }{\partial x},\ldots,\frac{\partial f_{p} }{\partial x} \right$}^{T}]

例如：

函数 $f\left( x \right)=\ {\left[ f_{1}(x),f_{2}(x) \right$}^{T}=\ \left[ \begin{aligned} {2x}^{2}+3x+1\  \\ sinx \end{aligned} \right]]，则

$\frac{\partial f(x)}{\partial x}={\left[ \frac{\partial f_{1} }{\partial x},\frac{\partial f_{2} }{\partial x} \right$}^{T}={\left[ 4x+3,\ cosx \right]}^{T}=\left[ \begin{aligned} 4x+3 \\ cosx \end{aligned} \right]]

（4）向量$f\left( x \right)$对向量$x$求导（了解）

类似（3）中的分析，向量函数f可以写为：

$f\left( x \right)=\ {\left[ f_{1}(x),f_{2}(x),\ldots,f_{p}(x) \right$}^{T}]

这里f的每一个元素，都是变元x为向量的实标量函数。

接下来只要应用（1）中的结论，将f中的每个标量函数对x求导即可：

$\ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \frac{\partial f\left( x \right)}{\partial x}={\left[ \frac{\partial f_{1} }{\partial x},\frac{\partial f_{2} }{\partial x},\ldots,\frac{\partial f_{p} }{\partial x} \right$}^{T}]

$=\ {\left[ \begin{aligned} \frac{\partial f_{1} }{\partial x_{1} }\ \ \frac{\partial f_{2} }{\partial x_{1} }\ \ \ldots\ \ \frac{\partial f_{p} }{\partial x_{1} } \\ \frac{\partial f_{1} }{\partial x_{2} }\ \ \frac{\partial f_{2} }{\partial x_{2} }\ \ \ldots\ \ \frac{\partial f_{p} }{\partial x_{2} } \\ \vdots\ \ \ \ \ \ \ \ \vdots\ \ \ \ \ \ \ \ddots\ \ \ \ \ \ \ \vdots \\ \frac{\partial f_{1} }{\partial x_{m} }\ \ \frac{\partial f_{2} }{\partial x_{m} }\ \ \ldots\ \ \frac{\partial f_{p} }{\partial x_{m} } \end{aligned} \right$}^{T}\in R^{p\times m}]

### 常用求导结果

$$
\frac{\partial x^{T}a}{\partial x}=\frac{\partial a^{T}x}{\partial x}=a
$$

$$
\frac{\partial x^{T}x}{\partial x}=2x
$$

$$
\frac{\partial Ax}{\partial x}=A^{T}
$$

$$
\frac{\partial x^{T}A}{\partial x}=A
$$

$$
\frac{\partial x^{T}Ax}{\partial x}=\left( A^{T}+A \right)x
$$

$$
\frac{\partial a^{T}Xb}{\partial X}=ab^{T}
$$

$$
\frac{\partial a^{T}X^{T}b}{\partial X}=\frac{\partial{ {(a}^{T}X^{T}b)}^{T} }{\partial X}=\frac{\partial b^{T}Xa}{\partial X}=ba^{T}
$$

$$
\frac{\partial a^{T}XX^{T}b}{\partial X}=ab^{T}X+ba^{T}X
$$

$$
\frac{\partial a^{T}X^{T}Xb}{\partial X}=Xba^{T}+Xab^{T}
$$

### 梯度矩阵

对于实向量变元$\ x$，实标量函数$f\left( x \right)$的梯度向量，为$m\times1$的列向量（与$\ x$形状相同）：

$\nabla_{x}f\left( x \right)=\frac{\partial f\left( x \right)}{\partial x}={\left[ \frac{\partial f\left( x \right)}{\partial x_{1} },\frac{\partial f\left( x \right)}{\partial x_{2} },\ldots,\frac{\partial f\left( x \right)}{\partial x_{m} } \right$}^{T}]

对于矩阵变元$\ X（m\times n）$，可以类似地得到$\ f\left( X \right)$的梯度矩阵：

$\nabla_{X}f\left( X \right)=\frac{\partial f\left( X \right)}{\partial X}=\left[ \begin{matrix} \frac{\partial f\left( X \right)}{\partial x_{11} } & \cdots & \frac{\partial f\left( X \right)}{\partial x_{1n} } \\ \vdots & \ddots & \vdots \\ \frac{\partial f\left( X \right)}{\partial x_{m1} } & \cdots & \frac{\partial f\left( X \right)}{\partial x_{mn} } \end{matrix} \right$\in R^{m\times n}]

类似地，$f\left( x \right)$ 的二阶偏导构成的矩阵被称为“黑塞矩阵”（Hessian Matrix）：

$H\left( x \right)={\left[ \frac{\partial^{2}f}{\partial x_{i}\partial x_{j} } \right$}_{n\times n}]
