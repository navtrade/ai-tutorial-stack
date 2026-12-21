# 高等数学

> 本文对应大模型技术课程《数学基础》V1.2.1 教程，原文章节：**高等数学**。

## 导数

### 导数的概念

导数（derivative）是微积分中的一个概念。函数在某一点的导数是指这个函数在这一点附近的变化率（即函数在这一点的切线斜率）。导数的本质是通过极限的概念对函数进行局部的线性逼近。

![图示](../public/images/math/01-calculus/001.png)

当函数$f$的自变量在一点$x_{0}$上产生一个增量$h$时，函数输出值的增量$∆y$与自变量增量$∆x$的比值在$∆x$趋于0时的极限如果存在，即为$f$在$x_{0}$处的导数，记作$f'(x_{0})$、$\frac{df}{dx}(x_{0})$或${\frac{df}{dx}|}_{x=x_{0} }$。

$$
f^{'}\left( x_{0} \right)=\lim_{∆x\rightarrow0}\frac{f\left( x_{0}+∆x \right)-f(x_{0})}{∆x}
$$

![图示](../public/images/math/01-calculus/002.png)

例如在运动学中，物体的位移对于时间的导数就是物体的瞬时速度：$v=\frac{dx}{dt}$。

### 基本函数的导数

| 说明 | 公式 | 例子 |
| --- | --- | --- |
| 常数的导数 | C'=0 | 3'=0 |
| 幂函数的导数 | xα'=αxα-1 | x3'=3x2 |
| 指数函数的导数 | ax'=axlna | 3x'=3xln3 |
| 指数函数的导数 | ex'=ex | — |
| 对数函数的导数 | logax'=1xlna | log3x'=1xln3 |
| 对数函数的导数 | lnx'=1x | — |
| 三角函数的导数 | sinx'=cosx | — |
| 三角函数的导数 | cosx'=-sinx | — |
| 三角函数的导数 | tanx'=sec2x=1cos2x | — |
| 三角函数的导数 | cotx'=-csc2x=-1sin2x | — |

### 导数的求导法则

| 说明 | 公式 |
| --- | --- |
| 两函数之和求导 | f+g'=f'+g' |
| 两函数之积求导 | fg'=f'g+fg' |
| 两函数之商求导 | fg'=f'g-fg'g2 |
| 复合函数的导数 | 若fx=hgx,则f'x=h'gx∙g'(x) |

例如：求函数$f\left( x \right)=x^{4}+\sin\left( x^{2} \right)-\ln\left( x \right)e^{x}+7$在$x=3$处的导数。

$$
f^{'}\left( 3 \right)=108+6\cos\left( 9 \right)-\frac{e^{3} }{3}-\ln\left( 3 \right)e^{3}
$$

### 利用导数求极值

导数等于零的点称为函数的驻点（或极值可疑点），在这类点上函数可能会取得极大值或极小值。进一步判断则需要知道导数在附近的符号。

例如，$f\left( x \right)=x^{3}$ 在 $x=0$ 处导数为0，但并不会取得极大值或者极小值。

![图示](../public/images/math/01-calculus/003.png)

![图示](../public/images/math/01-calculus/004.png)

### 二阶导数

二阶导数的概念

在微积分中，函数的二阶导数是函数导数的导数。粗略来说，某个量的二阶导数描述该量变化率变化的快慢。例如物体位置对时间的二阶导数是物体的瞬时加速度，即该物体速度随时间的变化率：$a=\frac{dv}{dt}=\frac{d^{2}x}{dt^{2} }$。

函数$f$的二阶导数通常记作$f''$、$\frac{d^{2}y}{dx^{2} }$或$\frac{d}{dx}\left( \frac{dy}{dx} \right)$。

二阶导数与函数凹凸的关系

函数的二阶导数描述了函数图像的凹凸方向和程度。若二阶导数在某区间恒为正，则函数在该区间向上弯（也称下凸函数）。反之，若二阶导数在某区间恒为负，则函数在该区间向下弯（也称上凸函数）。

![图示](../public/images/math/01-calculus/005.png)

若函数的二阶导数在某点左右异号，则图像由向上弯转为向下弯，或反之。这种点称之为拐点。若二阶导数连续，则在该点处二阶导数为0。但反之二阶导数为0的点不一定是拐点。如$f\left( x \right)=x^{4}$，在$x=0$处有$f''\left( 0 \right)=0$，但$f\left( x \right)$在实数系上无拐点。

![图示](../public/images/math/01-calculus/006.png)

二阶导数与凹凸性的关系有助于判断函数的驻点是否为极大值点或极小值点：

若$f^{'}\left( x \right)=0$，$f^{''}\left( x \right)<0$，则$f$在$x$取得极大值。

若$f^{'}\left( x \right)=0$，$f^{''}\left( x \right)>0$，则$f$在$x$取得极小值。

若$f^{'}\left( x \right)=0$，$f^{''}\left( x \right)=0$，则该点可能是拐点，也可能是极大值点或极小值点。

## 偏导与梯度

### 偏导数

如果函数$f$的自变量并非单个元素，而是多个元素，例如：

$$
f\left( x,y \right)=x^{2}+xy+y^{2}
$$

![图示](../public/images/math/01-calculus/007.png)

可将其中一个元素$x$看作常数，此时$f$可看作关于另一元素$y$的函数。

$$
f_{x}\left( y \right)=x^{2}+xy+y^{2}
$$

在$x=a$固定的情况下，可计算$f_{x}$关于$y$的导数：

$$
f_{x=a}'\left( y \right)=a+2y
$$

这种导数称为偏导数，一般记作：

$$
\frac{\partial f}{\partial y}\left( x,y \right)=x+2y
$$

更一般地来说，一个多元函数$f\left( x_{1},x_{2},\ldots,x_{n} \right)$在点$\left( a_{1},a_{2},\ldots,a_{n} \right)$处对$x_{i}$的偏导数定义为：

$$
\frac{\partial f}{\partial x_{i} }\left( a_{1},a_{2},\ldots,a_{n} \right)=\lim_{∆x_{i}\rightarrow0}\frac{f\left( a_{1},\ldots a_{i}+∆x_{i},\ldots,a_{n} \right)-f(a_{1},\ldots a_{i},\ldots,a_{n})}{∆x_{i} }
$$

### 方向导数

偏导数可以看作是多元函数$\ f$沿某个自变量轴方向的变化率。

如果我们任意选取一个方向l，那么在某个点$\left( x_{0},y_{0} \right)$处，二元函数$f\left( x,y \right)$沿着这个方向的变化率可以用极限定义为：

$$
\frac{\partial f}{\partial l}\left( x_{0},y_{0} \right)=\lim_{∆l\rightarrow0}\frac{f\left( x_{0}+∆x,\ y_{0}+∆y \right)-f(x_{0},\ y_{0})}{∆l}
$$

这里，$∆l$ 就是沿方向l的微小改变量，$∆x$ 和 $∆y$ 与 $∆l$ 的关系为：

$∆x=\ ∆l\cdot\ \cos\alpha$，$∆y=\ ∆l\cdot\ \cos\beta$

![图示](../public/images/math/01-calculus/008.png)

根据全微分公式，上式可以表示为：

$$
\frac{\partial f}{\partial l}\left( x_{0},y_{0} \right)=f_{x}\left( x_{0},y_{0} \right)\cos\alpha+f_{y}\left( x_{0},y_{0} \right)\cos\beta
$$

其中$f_{x}\left( x_{0},y_{0} \right)、f_{y}\left( x_{0},y_{0} \right)$ 表示点$\left( x_{0},y_{0} \right)$处f对x、y的偏导数；$\cos\alpha、\cos\beta$是方向l的方向余弦，即l方向的单位方向向量可以表示为$l_{0}=(\cos\alpha,\ \ \cos\beta)$。

这个“沿某个方向的变化率”，就被称为$f\left( x,y \right)$沿方向l的方向导数。

### 梯度

多元函数$f\left( x_{1},\ldots,x_{n} \right)$关于每个变量$x_{i}$都有偏导数$\frac{\partial f}{\partial x_{i} }$，在点$a=\left( a_{1},a_{2},\ldots,a_{n} \right)$ 处，这些偏导数定义出一个向量：

$$
\nabla f\left( a \right)=\left[ \frac{\partial f}{\partial x_{1} }\left( a \right),\frac{\partial f}{\partial x_{2} }\left( a \right),\ldots,\frac{\partial f}{\partial x_{n} }\left( a \right) \right]
$$

这个向量称为$f$在点$a$的梯度，记作 $\nabla f\left( a \right)$ 或者$\ grad\ f\left( a \right)$。

例如：$f\left( x,y \right)=x^{2}+xy+y^{2}$在$(1,1)$处的梯度为$\left[ 3,3 \right]$。

![图示](../public/images/math/01-calculus/009.png)

梯度向量表示的方向，就是函数在这一点处，方向导数取最大值的方向。换句话说，梯度的方向，就是函数值变化最快的方向。
