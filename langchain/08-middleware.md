> 尚硅谷 LangChain 1.x 课件 · <a href="./pdfs/08-middleware.pdf" target="_blank">查看原始 PDF</a> · [返回课程总览](/langchain/)
>
> 本文由课件 PDF 自动提取整理；截图、图表与完整排版请以原始 PDF 为准。

<!-- Page 1 -->

# 第08章：中间件(Middleware)

讲师：尚硅谷-宋红康

官网：尚硅谷

## 1、中间件概述

在 create\_agent() 的底层运行机制中，有几个重要的组件，分别是：

模型(Model) ：Agent 的“大脑”，负责理解任务与决策推理。

工具(Tools) ：Agent 的“手脚”，执行模型自己做不到的外部操作。 系统提示词(System Prompt) ：Agent的“角色”，告诉模型该怎么想、参考什么上下文。 中间件(Middleware) ：Agent的“中枢”，在执行流程的关键节点进行拦截、控制和增强。

声明如下：

## 1.1 什么是中间件

Middleware(中间件)，简单说就是Agent 执行过程中的钩子函数，是 LangChain 1.x 的“王牌”工程化 能力。

钩子是框架或系统在某些关键执行点暴露的扩展接口。开发者可以“挂上”自己的逻辑，在那些点上 插入、修改或替换行为，而无需改变主流程代码。就像在流水线上某个环节设置了一个“检查点”或

“插入器”。

借助中间件，开发者可以高度定制和控制Agent运行的每一个环节，是处理 Agent 生命周期的标准方 式。

情况1：没有中间件的Agent架构： from langchain.agents import create\_agent from langchain.agents.middleware import SummarizationMiddleware, HumanInTheLoopMiddleware

agent = create\_agent( model="gpt-5.4-mini", tools=\[...\], middleware=\[ SummarizationMiddleware(...), HumanInTheLoopMiddleware(...) \], ) 1 2

3 4 5 6 7 8 9 10 11


<!-- Page 2 -->

情况2：添加中间件之后的Agent架构变为：

![page 2](../public/images/langchain/08-middleware/image-001.png)


<!-- Page 3 -->

在 LangChain 的 Agent 执行循环中，比如 “模型调用前”、“模型调用后”、“工具调用前后” 设置一些钩子 （hooks），让你在不改 Agent 主体逻辑的情况下实现策略与治理。

## 1.2 为什么需要中间件

如果没有中间件，Agent 的执行流程通常比较直接：

这种方式对于简单场景已经足够，但一旦进入真实项目，往往会遇到很多额外需求，例如：

想根据问题复杂度动态 切换模型 ； 想 限制 某些用户只能调用部分工具； 想在工具报错时 自动重试 或返回兜底结果； 想在模型调用前 插入额外的系统提示 ； 想记录每一步的 执行日志 ，方便排查问题； 想在敏感信息出现时 阻断执行 ； 想在正式执行工具前增加 人工审批 。 1 用户输入 → 拼接提示词/消息 → 调用模型 → 如有需要调用工具 → 返回结果

![page 3](../public/images/langchain/08-middleware/image-002.png)


<!-- Page 4 -->

这些需求有一个共同特点：它们不是 Agent 的核心业务逻辑，但又会影响 Agent 的执行过程。如果把 这些逻辑全部直接写进主流程，会带来几个问题：

1）主流程会迅速变乱

Agent 本身只需要关心“理解用户需求、决定是否调用工具、生成结果”， 但一旦把日志、鉴权、重试、风控、审计都塞进去，主逻辑就会变得臃肿。

2）很多逻辑是横切需求，难以复用

例如日志、重试、风控、权限控制，通常不是某一个 Agent 独有的，而是多个 Agent 都需要。如果直接 写死在每个 Agent 里，会产生大量重复代码。

3）流程控制粒度不够细

有些逻辑必须发生在“模型调用前”，有些要发生在“工具调用后”，如果没有统一的执行拦截点，开发者只 能手动改主流程，既麻烦又容易出错。

4）后期维护成本高

当你需要增加一个新规则，例如“所有外部工具调用前都先做审计”，如果系统没有中间件机制，往往需 要修改很多处代码。

总结：

中间件的价值就在于把这些与业务无关、但与执行过程强相关的横切逻辑，从 Agent 主流程中分离出 来。让Agent 主体代码 聚焦业务 ，而借助中间件，实现“ 拦截流程、修改流程、增强流程 ”。

简言之，LangChain 1.x 的中间件能实现如下功能：

✅ 日志与分析 - 追踪行为、调试、性能监控 ✅ 转换 - 修改提示词、工具选择、输出格式 ✅ 容错 - 重试、降级、早期终止 ✅ 安\* - 限流、守护规则、PII 检测

## 1.3 中间件的分类

根据LangChain是否已经定义了来分类：

自定义中间件：允许开发者自定义，从而实现更加灵活的Agent行为管理

内置中间件：LangChain实现并提供的

模型供应商定制的中间件 ：依赖于特定模型服务的实现（不是本课的重点） 和模型供应商无关的中间件 。LangChain提供的与供应商无关的中间件如下：

链接：https://docs.langchain.com/oss/python/langchain/middleware/overview


<!-- Page 5 -->

## 1.4 和模型供应商无关的内置中间件分类

LangChain提供的和模型供应商无关的内置中间件分为六个类别

### 类型1：成本与资源控制类

核心目标：控成本、控配额、避免无限调用

这类中间件主要解决“ Agent太贵、太能跑、停不下来 ”的问题。

包含：

Model call limit：限制模型调用次数，防止一次任务反复请求 LLM，导致费用失控 Tool call limit：限制工具调用次数，避免 Agent 无限试错、死循环调工具

![page 5](../public/images/langchain/08-middleware/image-003.png)


<!-- Page 6 -->

Summarization：在上下文快满时自动总结历史，减少 token 消耗 Context editing：裁剪上下文、清理工具调用痕迹，本质上也是为了节省上下文成本

业务场景理解：

适合生产环境的成本治理、配额治理、长会话优化、SaaS 产品控费。

### 类型2：稳定性与容错保障类

核心目标：保证服务不中断、失败后尽量自动恢复

这类中间件主要解决“ 调用失败怎么办、模型挂了怎么办、工具超时怎么办 ”。

包含：

Model fallback：主模型失败时切换备用模型 Model retry：模型调用失败后自动重试 Tool retry：工具调用失败后自动重试

业务场景理解：

适合线上生产系统，尤其是多模型、多工具依赖的 Agent。

本质上是在做 高可用、容灾、鲁棒性建设。

### 类型3：安全与合规风控类

核心目标：让 Agent 可控、可审、合规

这类中间件主要解决“ Agent乱执行、泄露敏感信息、做危险操作 ”的问题。

包含：

Human-in-the-loop：在关键工具调用前暂停，等人工审批 PII detection：检测和处理个人敏感信息 Model call limit / Tool call limit：某种意义上也可归到风控，因为它能防止异常滥用

业务场景理解：

适合企业内部系统、客服系统、审批流、数据查询类 Agent。

尤其是涉及：发邮件、调数据库、调财务/人事系统、导出敏感信息、执行外部动作等

### 类型4：决策增强与智能编排类

核心目标：提升 Agent 的决策质量和任务拆解能力

这类中间件主要解决“ Agent不够聪明、不会规划、不会先筛工具 ”的问题。

包含：

To-do list：给 Agent 增加任务规划、分步骤执行和状态跟踪能力 LLM tool selector：当工具太多时，用子模型筛选最相关的几个工具交给主模型 Subagent：允许生成子Agent，把复杂任务拆给不同角色处理

业务场景理解：

适合复杂任务流，比如：研究型 Agent、多步骤分析、报告生成、多角色协作、长链路任务编排等。

这类本质上是在增强 Agent的“脑子”与“组织能力”。


<!-- Page 7 -->

### 类型5：执行能力扩展类

核心目标：给 Agent 更多“手脚”

这类中间件主要解决“ Agent只能聊天，不能真正操作环境 ”的问题。

包含：

Shell tool：给 Agent 持久 shell，会执行命令 File search：给 Agent 文件搜索能力，能做 Glob/Grep Filesystem：给 Agent 文件系统读写与长期存储能力

业务场景理解：

适合工程 Agent、代码 Agent、本地自动化 Agent、运维 Agent。

本质上是把 Agent 从“纯推理”扩展成“能操作环境的执行体”。

### 类型6：开发调试与测试辅助类

核心目标：方便开发、测试、验证 Agent 行为

这类中间件主要不是直接服务业务，而是服务于 研发和调试阶段 。

包含：

LLM tool emulator：用 LLM 模拟工具执行，便于测试（最典型） Summarization：有时也可辅助调试长会话表现 Context editing：可用于测试上下文裁剪效果 Human-in-the-loop：也常用于调试高风险步骤

业务场景理解：

适合开发阶段快速验证流程、做 mock、减少真实工具依赖。

## 2、常用内置中间件的使用

LangChain 1.0 提供了 16 个预置中间件，开箱即用。

我们不会逐个介绍上述与模型供应商无关的所有内置中间件，这里将与模型供应商无关的内置中间件分 成两部分： 常用内置中间件 （本节）， 其它内置中间件 （下节）。

第一部分将会详细讲解，第二部分提供测试代码和结果，快速演示。

## 2.1 SummarizationMiddleware中间件

作用：对历史消息列表进行 摘要&总结 ，达到 压缩上下文 的效果。

原理：在 达到触发条件 时，调用大模型对历史消息进行摘要， 将摘要的结果作为HumanMessage ， 放到消息列表最开始的位置。

### 2.1.1 参数说明

注意：本节中间件的参数说明不保证包含完整参数列表，不常用或被标记为过时的参数被省略。

参数1：model —用于摘要的模型

可以是模型名称也可以是模型对象，如果传递的是模型名称，底层会调用 init\_chat\_model 初始化模 型。

参数2：trigger —摘要触发条件

是一个列表，每个元素对应一个条件，当 任一条件满足 时，触发摘要。


<!-- Page 8 -->

1. tokens ：token的数量，历史token的累计数量达到该值触发摘要。 2. messages ：历史消息数量，历史消息条数达到该值触发摘要。 3. fraction ：上下文长度比例。历史token的累计数量达到模型的 max\_input\_tokens\*fraction 触 发摘要

如果条件包含 fraction ，要求模型的profile包含 max\_input\_tokens ，Deepseek模型的profile为空， 此时需要手动添加该配置项。Deepseek-V3.2的上下文长度为128K。

参数3：keep —摘要时保留的原始消息

支持三种条件，但和trigger不同，keep同一时间只接收一种条件。

1. tokens ：摘要时保留的token数量。 2. messages ：摘要时保留的历史消息条数。 3. fraction ：摘要时保留 max\_input\_tokens\*fraction 个token。

参数4：token\_counter —统计token数量的函数

默认使用LangChain提供的 count\_tokens\_approximately ，一般不用更改。

对于纯文本消息，该函数的大致思路是先统计消息的字符数，也就是 len(字符串) ，然后再除以每 个token大致的字符数，转换为粗略的token数，再加一些额外开销。作为估算的token数。

参数5：summary\_prompt —摘要时的自定义提示词

该提示词需要包含 &#123;messages&#125; 占位符，使得历史消息列表可以被插入。不指定则使用内置提示词。

参数6：trim\_token\_to\_summarize —摘要时历史消息的最大token数

如果历史消息token数大于该值，则会被裁剪。默认为" 4000 "。

如果trigger用token作为度量，调大触发阈值时，当前配置项应相应调整，否则会丢失信息。

### 2.1.2 举例1

测试trigger、keep参数

使用CloseAI的gpt模型：

使用DeepSeek平台的模型： from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

custom\_profile = &#123; "max\_input\_tokens": 128\_000 &#125;

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", profile=custom\_profile, api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18


<!-- Page 9 -->

后续代码：

输出 from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

custom\_profile = &#123; "max\_input\_tokens": 128\_000 &#125;

model = init\_chat\_model( model="deepseek-v4-flash", model\_provider="deepseek", profile=custom\_profile, api\_key=os.getenv("DEEPSEEK\_API\_KEY"), base\_url=os.getenv("DEEPSEEK\_BASE\_URL") ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18

from langchain.agents import create\_agent from langchain.agents.middleware import SummarizationMiddleware from langchain.messages import SystemMessage, HumanMessage, AIMessage

messages = \[ SystemMessage("你是个非常友好的AI助手"), HumanMessage("你好啊，我是老王，你是谁？"), AIMessage("你好老王，我是小王"), HumanMessage("好的小王，很高兴认识你"), AIMessage("你高兴得太早了"), HumanMessage("呵呵，你什么意思") \]

agent = create\_agent( model="deepseek-v4-flash", middleware=\[ SummarizationMiddleware( model=model, trigger=\[ ("tokens", 100), ("messages", 6), ("fraction", 0.001) \], keep=("messages", 2) ) \] )

response = agent.invoke(&#123; "messages": messages &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34


<!-- Page 10 -->

分析：

1. 我们通过自定义profile指定了max\_input\_tokens，才能用fraction作为度量，否则报错。

2. 三个条件触发条件至少有一个满足，触发了摘要。

3. 摘要结果作为HumanMessage，传入消息列表头部

4. keep要求保留两条消息，则最新两条消息原样保留。 ================================•\[1m Human Message

- \[0m=================================

Here is a summary of the conversation to date:

## SESSION INTENT 用户（老王）与AI（小王）进行初次问候和介绍。没有明确的后续任务目标，会话目前处于社交 开场阶段。

## SUMMARY 用户自称“老王”，向AI问好并询问AI的身份。AI回应，自我介绍为“小王”。用户随后表示很高兴 认识AI。这是一段简短的社交性对话开端，没有涉及具体任务、决策或深入讨论。

## ARTIFACTS None

## NEXT STEPS 等待用户提出具体的请求或任务。如果会话继续，可能需要明确用户的意图或需求。

==================================•\[1m Ai Message

- \[0m==================================

你高兴得太早了

================================•\[1m Human Message

- \[0m=================================

呵呵，你什么意思

==================================•\[1m Ai Message

- \[0m==================================

“你高兴得太早了”是一句常见的网络调侃用语，字面意思是“别急着开心，后面可能有变化或挑 战”。我作为AI没有真实情绪，但如果你在测试我的反应模式——我理解这是一种幽默或反讽的表达 方式。 需要我帮忙处理具体事务时，可以随时告诉我哦 😄 1

2 3 4 5 6

7 8 9

10 11 12 13 14 15 16

17 18 19

20 21 22

23 24

25

![page 10](../public/images/langchain/08-middleware/image-004.png)


<!-- Page 11 -->

### 2.1.3 举例2

测试summary\_prompt参数

from langchain.agents import create\_agent from langchain.agents.middleware import SummarizationMiddleware from langchain.messages import SystemMessage, HumanMessage, AIMessage from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

custom\_profile = &#123; "max\_input\_tokens": 1\_000\_000 &#125;

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", profile=custom\_profile, api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") )

messages = \[ SystemMessage("你是个非常有好的AI助手"), HumanMessage("你好啊，我是老王，你是谁？"), AIMessage("你好老王，我是小王"), HumanMessage("好的小王，很高兴认识你"), AIMessage("你高兴得太早了"), HumanMessage("呵呵，你什么意思，你是谁？") \]

agent = create\_agent( model="deepseek-v4-flash", middleware=\[ SummarizationMiddleware( model=model, trigger=\[ ("tokens", 100), ("messages", 6), ("fraction", 0.0001) \], keep=("messages", 2),

summary\_prompt="对历史消息摘要，消息列表如下\\n&#123;messages&#125;" ) \] )

response = agent.invoke(&#123; "messages": messages &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53


<!-- Page 12 -->

输出

分析

1. 摘要结果和案例一明显不同，提示词生效了 2. 摘要包含了历史对话记录， &#123;messages&#125; 被替换为历史消息列表。

## 2.2 HumanInTheLoopMiddleware中间件

HumanInTheLoopMiddleware（人在环中间件、人工审核中间件）在 工具调用前 中断Agent运行，等 待用户对工具调用请求决策。可选的决策有： approve（同意执行） 、 edit（编辑调用配置后执 行） 、 reject（拒绝执行） 。

### 2.2.1 参数说明

参数1：interrupt\_on —工具名和中断策略的映射

策略可以是True、False或InterruptOnConfig对象，精细控制决策选项。

比如：

1. True表示所有决策(approve, edit, reject) 都可以选择，相当于 ================================ Human Message =================================

Here is a summary of the conversation to date:

对历史消息的摘要如下：

用户先自我介绍为“老王”，询问助手是谁；助手回应自己是“小王”。随后用户表示很高兴认识助 手。

================================== Ai Message ==================================

你高兴得太早了

================================ Human Message =================================

呵呵，你什么意思，你是谁？

================================== Ai Message ==================================

哎呀老王，别误会！我的意思是，作为“小王”，跟您这位“老王”比，我的“高兴”确实还“太早”呢

——辈分上永远差着一截。纯粹是幽默，没别的意思！ 1

2 3 4 5 6 7

8

9 10 11

12 13 14

15 16

interrupt\_on=&#123; "get\_weather": True, "read\_email\_tool": False, "send\_email\_tool": &#123; "allowed\_decisions": \["approve", "reject"\], &#125;, &#125; 1 2 3 4 5 6 7

"get\_weather": &#123; "allowed\_decisions": \["approve", "edit", "reject"\], &#125; 1 2 3


<!-- Page 13 -->

2. False表示不中断，即无需审批即可执行。

3. InterruptOnConfig 是一个TypedDict的子类，可以用字典直接赋值。支持的Key有：

① allowed\_decisions 精细控制中断后允许的决策。

② description ：特定工具的中断描述信息，优先级高于description\_prefix，后 者会更 改 所有 工具中断的描述。

参数2：description\_prefix —自定义中断描述

默认为 "Tool execution requires approval" ，下面的举例可以看到效果。

### 2.2.2 举例过程1：调用前中断

注意：本例需要从中断的位置让Agent继续运行，这就需要用到短期记忆，这里先使用即可。

创建Agent时通过checkpointer参数启用了短期记忆，在调用时通过传递相同的config加载记忆。记住固 定用法即可。

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

from langchain.agents import create\_agent from langchain.agents.middleware import HumanInTheLoopMiddleware from langgraph.checkpoint.memory import InMemorySaver from langchain.messages import HumanMessage from langchain.tools import tool from langgraph.types import Command from rich import print as rprint

@tool def get\_weather(city: str, is\_forcast: bool = False) -> str: """ 查询指定城市天气

Args: city: 城市名称 is\_forcast: 是否包含明日天气预报？ """

res = f"&#123;city&#125;今天天气不错" if is\_forcast:

res += "\\n明天下雨" return res 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22


<!-- Page 14 -->

@tool def get\_news() -> str: """ 查询当日新闻 """

return "中方三艘油轮通过霍尔木兹海峡"

@tool def read\_email\_tool(email\_id: str) -> str: """通过邮件ID读取内容的伪函数"""

return f"邮件ID：&#123;email\_id&#125;\\n是空的"

@tool def send\_email\_tool(recipient: str, subject: str, body: str) -> str: """发送邮件伪函数"""

print(">>> 真的执行发送邮件工具了") return f"发送给 &#123;recipient&#125; 的邮件标题是：&#123;subject&#125;，内容：&#123;body&#125;"

agent = create\_agent( model=model, tools=\[get\_weather, get\_news, read\_email\_tool, send\_email\_tool\], checkpointer=InMemorySaver(), middleware=\[ HumanInTheLoopMiddleware( interrupt\_on=&#123; "get\_weather": True, "get\_news": True, "read\_email\_tool": False, "send\_email\_tool": &#123; "allowed\_decisions": \["approve", "reject"\], "description": "发送邮件中断啦" &#125;, &#125;, description\_prefix="中断啦" ), \], )

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125;

\# 第一次调用：会暂停在发送邮件前

response = agent.invoke( &#123; "messages": \[

HumanMessage(content="请帮我查询今天北京的天气" "查询今日新闻" "查看ID为 'sk2131421' 的邮件内容，" "向15641685664@qq.com发送邮件，标题是'哈哈哈'， 内容是：'你好啊'" "同时做这四件事") \] &#125;,

config=config, ) 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74

75 76 77 78 79


<!-- Page 15 -->

输出： print("==== 第一次 invoke 返回 ====") print("========= 原始响应 =========") rprint(response) print("========= 美化输出 =========") for msg in response\["messages"\]:

msg.pretty\_print()

\# 关键：看中断信息 interrupts = response.get("\_\_interrupt\_\_", \[\])

print("========== interrupts ==========") rprint(interrupts) # print("==== 逐个打印 interrupt 请求 ====")

action\_requests = interrupts\[0\].value\["action\_requests"\] for action\_request in action\_requests:

rprint(action\_request) 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95

==== 第一次 invoke 返回 ==== ========= 原始响应 ========= &#123; 'messages': \[

HumanMessage( content="请帮我查询今天北京的天气查询今日新闻查看ID为 'sk2131421'的邮 件内容，向15641685664@qq.com发送邮件，标题是'哈哈哈'，内容是：'你好啊'同时做这四 件事",

additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='3a28fb3b-8e5d-4b91-811d-74202e9dfcd1' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 100, 'prompt\_tokens': 281, 'total\_tokens': 381, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 43, 'engine\_ttlt\_ms': 359, 'pre\_inference\_ms': 82, 'service\_tbt\_ms': 3, 'service\_ttft\_ms': 373, 'service\_ttlt\_ms': 681, 'total\_duration\_ms': 610, 'user\_visible\_ttft\_ms': 290 1 2 3 4 5 6

7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25

26 27 28 29 30 31 32 33 34 35


<!-- Page 16 -->

&#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DnRmjisNRQ6iHOhsP1W8uO3ifu9DY', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e98a2-7c46-7333-961e-d04f83d67943-0',

tool\_calls=\[ &#123; 'name': 'get\_weather', 'args': &#123;'city': '北京', 'is\_forcast': False&#125;, 'id': 'call\_vtxDHcWFeTZfdROfOwSFuXZY', 'type': 'tool\_call' &#125;, &#123;'name': 'get\_news', 'args': &#123;&#125;, 'id': 'call\_t1AatnKbXgnez8JktmLGT9D3', 'type': 'tool\_call'&#125;, &#123; 'name': 'read\_email\_tool', 'args': &#123;'email\_id': 'sk2131421'&#125;, 'id': 'call\_bVcNLUT9lI7UCwhyUGG5fCO5', 'type': 'tool\_call' &#125;, &#123; 'name': 'send\_email\_tool', 'args': &#123;'recipient': '15641685664@qq.com', 'subject': '哈哈哈', 'body': '你好啊'&#125;, 'id': 'call\_AaHWhE0t93yn35swB7bZnYyo', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 281, 'output\_tokens': 100, 'total\_tokens': 381, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ) \], '\_\_interrupt\_\_': \[

Interrupt( value=&#123; 'action\_requests': \[ &#123; 'name': 'get\_weather', 'args': &#123;'city': '北京', 'is\_forcast': False&#125;, 'description': "中断啦\\n\\nTool: get\_weather\\nArgs: &#123;'city': '北京', 'is\_forcast': False&#125;" &#125;, &#123;'name': 'get\_news', 'args': &#123;&#125;, 'description': '中断 啦\\n\\nTool: get\_news\\nArgs: &#123;&#125;'&#125;, &#123; 'name': 'send\_email\_tool', 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54

55 56 57 58 59 60 61 62 63

64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85

86 87

88 89


<!-- Page 17 -->

'args': &#123;'recipient': '15641685664@qq.com', 'subject': '哈哈哈', 'body': '你好啊'&#125;, 'description': '发送邮件中断啦' &#125; \], 'review\_configs': \[ &#123;'action\_name': 'get\_weather', 'allowed\_decisions': \['approve', 'edit', 'reject'\]&#125;, &#123;'action\_name': 'get\_news', 'allowed\_decisions': \['approve', 'edit', 'reject'\]&#125;, &#123;'action\_name': 'send\_email\_tool', 'allowed\_decisions': \['approve', 'reject'\]&#125; \] &#125;, id='5939f1c597dc6466bcdb00b60c73c7bf' ) \] &#125;

========= 美化输出 ========= ================================ Human Message =================================

请帮我查询今天北京的天气查询今日新闻查看ID为 'sk2131421' 的邮件内容，向 15641685664@qq.com发送邮件，标题是'哈哈哈'，内容是：'你好啊'同时做这四件事

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_vtxDHcWFeTZfdROfOwSFuXZY) Call ID: call\_vtxDHcWFeTZfdROfOwSFuXZY Args: city: 北京 is\_forcast: False

get\_news (call\_t1AatnKbXgnez8JktmLGT9D3) Call ID: call\_t1AatnKbXgnez8JktmLGT9D3 Args: read\_email\_tool (call\_bVcNLUT9lI7UCwhyUGG5fCO5) Call ID: call\_bVcNLUT9lI7UCwhyUGG5fCO5 Args: email\_id: sk2131421 send\_email\_tool (call\_AaHWhE0t93yn35swB7bZnYyo) Call ID: call\_AaHWhE0t93yn35swB7bZnYyo Args: recipient: 15641685664@qq.com subject: 哈哈哈 body: 你好啊

========== interrupts ========== \[

Interrupt( value=&#123; 'action\_requests': \[ &#123; 'name': 'get\_weather', 'args': &#123;'city': '北京', 'is\_forcast': False&#125;, 'description': "中断啦\\n\\nTool: get\_weather\\nArgs: &#123;'city': '北京', 'is\_forcast': False&#125;" &#125;, 90

91 92 93 94 95

96

97

98 99 100 101 102 103 104 105 106

107 108

109

110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138

139


<!-- Page 18 -->

## 2.2.3 举例过程2：指明工具调用请求决策

&#123;'name': 'get\_news', 'args': &#123;&#125;, 'description': '中断啦 \\n\\nTool: get\_news\\nArgs: &#123;&#125;'&#125;, &#123; 'name': 'send\_email\_tool', 'args': &#123;'recipient': '15641685664@qq.com', 'subject': '哈哈哈', 'body': '你好啊'&#125;, 'description': '发送邮件中断啦' &#125; \], 'review\_configs': \[ &#123;'action\_name': 'get\_weather', 'allowed\_decisions': \['approve', 'edit', 'reject'\]&#125;, &#123;'action\_name': 'get\_news', 'allowed\_decisions': \['approve', 'edit', 'reject'\]&#125;, &#123;'action\_name': 'send\_email\_tool', 'allowed\_decisions': \['approve', 'reject'\]&#125; \] &#125;, id='5939f1c597dc6466bcdb00b60c73c7bf' ) \] 140

141 142 143

144 145 146 147 148

149

150

151 152 153 154 155

\# 如果有中断，说明进入人在环了

weather\_decision = &#123; "type": "edit", "edited\_action": &#123; "name": "get\_weather", "args": &#123;"city": "中国北京市", "is\_forcast": True&#125; &#125; &#125;

news\_decision = &#123; "type": "approve", &#125;

send\_email\_decision = &#123; "type": "approve" &#125; decisions = &#123; "decisions": \[\] &#125; # 决策的顺序必须和返回的中断请求顺序一致 for action\_request in action\_requests: if action\_request\["name"\] == "get\_weather": decisions\["decisions"\].append(weather\_decision) if action\_request\["name"\] == "get\_news": decisions\["decisions"\].append(news\_decision) if action\_request\["name"\] == "send\_email\_tool": decisions\["decisions"\].append(send\_email\_decision)

if interrupts:

\# 审批通过

resumed\_response = agent.invoke( Command(resume=decisions), config=config, # 必须是同一个 thread\_id ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33


<!-- Page 19 -->

输出 print("==== 审批后继续执行 ====") for msg in resumed\_response\["messages"\]:

msg.pretty\_print() 34 35 36

>>> 真的执行发送邮件工具了

==== 审批后继续执行 ==== ================================ Human Message =================================

请帮我查询今天北京的天气查询今日新闻查看ID为 'sk2131421' 的邮件内容，向 15641685664@qq.com发送邮件，标题是'哈哈哈'，内容是：'你好啊'同时做这四件事

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_vtxDHcWFeTZfdROfOwSFuXZY) Call ID: call\_vtxDHcWFeTZfdROfOwSFuXZY Args: city: 中国北京市 is\_forcast: True

get\_news (call\_t1AatnKbXgnez8JktmLGT9D3) Call ID: call\_t1AatnKbXgnez8JktmLGT9D3 Args: read\_email\_tool (call\_bVcNLUT9lI7UCwhyUGG5fCO5) Call ID: call\_bVcNLUT9lI7UCwhyUGG5fCO5 Args: email\_id: sk2131421 send\_email\_tool (call\_AaHWhE0t93yn35swB7bZnYyo) Call ID: call\_AaHWhE0t93yn35swB7bZnYyo Args: recipient: 15641685664@qq.com subject: 哈哈哈 body: 你好啊

================================= Tool Message ================================= Name: get\_weather

中国北京市今天天气不错 明天下雨

================================= Tool Message ================================= Name: get\_news

中方三艘油轮通过霍尔木兹海峡

================================= Tool Message ================================= Name: read\_email\_tool

邮件ID：sk2131421 是空的

================================= Tool Message ================================= Name: send\_email\_tool

发送给 15641685664@qq.com 的邮件标题是：哈哈哈，内容：你好啊 1 2 3

4 5

6

7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26

27 28 29 30 31

32 33 34 35

36 37 38 39 40

41 42 43


<!-- Page 20 -->

## 2.3 PIIMiddleware中间件

敏感信息保护。

PII中间件用于检测和处理对话中的个人身份信息（Personally Identifiable Information，PII），支持自 定义处理策略。

### 2.3.1 参数说明

参数1：pii\_type —检测的PII数据类型

可以是内置类型或自定义类型，自定义类型有

email ：电子邮箱地址 credit\_card ：信用卡号 url ：网址 mac\_address ：设备MAC地址 ip ：IP地址

参数2：strategy —处理PII信息的策略

支持四种选项：

redact ：将检测到的PII信息用字符串 \[REDACTED\_\[PII\_TYPE\]\] 替换，其中的 PII\_TYPE是上面提 到的具体类型，比如 \[REDACTED\_EMAIL\] 、 \[REDACTED\_CREDIT\_CARD\] 这样的标签。完全 “擦 除/隐藏” 真实内容。适合日志清洗、合规需求、公开输出时隐藏敏感内容。

mask ：用 \*\*\* 将PII信息的前面一部分信息遮蔽。比如信用卡号可能变成 \*\*\*\*-\*\*\*\*- \*\*\*\*-1234 （只保留最后几位/部分可见），邮箱可能保留域名部分 + 隐藏用户名的一部分等 — 既 隐藏大部分敏感信息，又保留了一点“可辨识性”（比如账号后四位、域名等），适合用户服务界面

/ 前端显示 / 需要部分可识别但不泄露完整敏感内容的场景。 hash ：用检测到的PII信息的 哈希值 替代原值。比如 &lt;email\_hash:a1b2c3d4> 。适合

analytics、调试 (debug)、统计分析、匿名追踪等场景。 block ：如果检测到PII信息， 直接抛出异常 。适合对隐私要求极高、绝不允许泄露任何敏感信息 的场景。

参数3：detector —自定义 PII检测函数 或者 正则表达式

如果没有提供则使用内置的检测函数。

LangChain为每种PII信息定制了专门的检测函数，相关源码如下 ================================== Ai Message ==================================

已同时完成这四件事：

1. 北京天气：

- 今天天气不错

- 明天下雨

2. 今日新闻：

- 中方三艘油轮通过霍尔木兹海峡

3. 邮件内容（ID: sk2131421）：

- 邮件是空的

4. 已发送邮件到 15641685664@qq.com：

- 标题：哈哈哈

- 内容：你好啊

44

45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60


<!-- Page 21 -->

参数4：apply\_to\_input —是否在调用模型前检测

默认为True。

参数5：apply\_to\_output —是否在模型调用后检测

默认为False。

参数6：apply\_to\_tool\_results —是否在工具调用后检测其输出

默认为False。

通常我们 只在模型调用前 检测。因为PII检测的主要目的是避免将敏感信息发送给模型服务导致信息泄 露。

### 2.3.2 举例1：使用内置检测器

BUILTIN\_DETECTORS: dict\[str, Detector\] = &#123; "email": detect\_email, "credit\_card": detect\_credit\_card, "ip": detect\_ip, "mac\_address": detect\_mac\_address, "url": detect\_url, &#125; 1 2 3 4 5 6 7

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

from langchain.agents import create\_agent from langchain.agents.middleware import PIIMiddleware from langchain.messages import HumanMessage

agent = create\_agent( model=model, tools=\[\], middleware=\[ PIIMiddleware("email", strategy="redact", apply\_to\_input=True), PIIMiddleware("credit\_card", strategy="mask", apply\_to\_input=True), PIIMiddleware("url", strategy="hash", apply\_to\_input=True), PIIMiddleware("mac\_address", strategy="mask", apply\_to\_input=True), PIIMiddleware("ip", strategy="block", apply\_to\_input=True), \] ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16


<!-- Page 22 -->

输出 response = agent.invoke(&#123; "messages": \[HumanMessage(""" 帮我向 156168188@qq.com 发送一封邮件 同时查看银行卡号： 5105-1051-0510-5100 的余额 访问 https://localhost:12345 确认这是不是 MAC地址： 11-11-11-11-11-11 """)\] &#125;)

for msg in response\["messages"\]:

msg.pretty\_print()

try: response1 = agent.invoke(&#123; "messages": \[HumanMessage("看看这个 IP 能不能 ping 通：192.168.10.1")\] &#125;)

except Exception as e: print('=' \* 30, '-> 抛异常 &lt;-', '=' \* 30) print(f"检测到IP，抛出异常：&#123;e&#125;") 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35

================================ Human Message =================================

帮我向 \[REDACTED\_EMAIL\] 发送一封邮件 同时查看银行卡号： \*\*\*\*-\*\*\*\*-\*\*\*\*-5100 的余额 访问 &lt;url\_hash:dd5fc2a9> 确认这是不是 MAC地址： \*\*-\*\*-\*\*-\*\*-\*\*-11

================================== Ai Message ==================================

抱歉，我不能直接代你发送邮件、查询银行卡余额、访问外部链接，或确认/处理这类敏感标识信 息。

不过我可以帮你做这些安全替代操作：

1. \*\*帮你写邮件内容\*\* 你可以把收件人和主题告诉我，我可以直接帮你起草一封邮件。

2. \*\*帮助你判断是否像 MAC 地址\*\* 你给的格式 \`\*\*-\*\*-\*\*-\*\*-\*\*-11\` 看起来\*\*不像标准 MAC 地址\*\*。 标准 MAC 地址通常是：

- \`AA:BB:CC:DD:EE:FF\`

- \`AA-BB-CC-DD-EE-FF\`

你这个只有最后一组是 \`11\`，而且前面被隐藏了，所以\*\*无法确认\*\*它是不是有效 MAC 地址。 如果你愿意，我可以教你如何自行检查格式。

3. \*\*银行卡余额\*\* 我不能直接查询，但你可以：

- 打开银行 App

- 登录网上银行

- 拨打银行官方客服

1

2 3 4 5 6 7 8 9

10 11

12 13 14 15 16 17 18 19 20 21 22 23 24

25 26 27 28 29 30 31


<!-- Page 23 -->

## 2.3.3 举例2：自定义检测器/函数

自定义检测函数

测试：

继续：

- 查看短信/账单通知

如果你想，我现在可以先帮你写那封邮件。

============================== -> 抛异常 &lt;- ============================== 检测到IP，抛出异常：Detected 1 instance(s) of ip in text content 32 33 34 35

36

import re

\# 自定义检测函数 def detect\_phone\_number(content: str):

return \[ &#123; "text": m.group(0), # 提取出具体匹配到的 11 位数字文本（例如 "13800138000"） "start": m.start(), # 这段数字在原文本中的“起始索引位置”（从 0 开始算） "end": m.end() # 这段数字在原文本中的“结束索引位置” &#125; for m in re.finditer(r"\[0-9\]&#123;11&#125;", content) \] 1 2 3 4 5 6 7

8 9 10 11

text = "尚硅谷的电话是13812345678，康师傅的电话是13987654321。"

result = detect\_phone\_number(text) print(result) 1 2 3

\[&#123;'text': '13812345678', 'start': 7, 'end': 18&#125;, &#123;'text': '13987654321', 'start': 26, 'end': 37&#125;\] 1

from langchain.agents import create\_agent from langchain.agents.middleware import PIIMiddleware from langchain.messages import HumanMessage

agent = create\_agent( model=model, tools=\[\], middleware=\[ PIIMiddleware("api\_key", strategy="hash", apply\_to\_input=True, detector=r"sk-\[a-zA-Z0-9\]+"),

PIIMiddleware("phone\_number", strategy="mask", apply\_to\_input=True, detector=detect\_phone\_number) \] )

response = agent.invoke(&#123; "messages": \[HumanMessage(""" 这是不是有效的 API\_KEY： sk-awef23AFEfaafaefa 帮我给这个号码打电话： 12345612345 访问 https://localhost:12345 1 2 3 4 5 6 7 8 9

10

11 12 13 14 15 16 17 18


<!-- Page 24 -->

输出

re.finditer(pattern, content) 是 Python 正则模块中非常高效的一个方法，它会在 content 字 符串中从左到右扫描，每当找到一个符合条件的 11 位数字，它不会立刻把字符串提取出来，而是 生成一个 匹配对象。它返回的是一个迭代器（Iterator）。

## 2.4 TodoListMiddleware中间件

TodoListMiddleware中间件赋予了Agent 任务规划 和 追踪进度 的能力，可以 应对复杂的多步任务 。

比如，当一个大任务需要被拆解为 3 个以上的子任务，且前面的步骤是后面步骤的前提时，如果不列

Todo 列表，大模型在执行到第 3 步时，很容易忘记自己最初的目标，或者在工具返回大量报错信息后 “应激”，直接跳过验证去回答用户。

此时， TodoListMiddleware 中间件强制它把计划挂在全局状态里，时刻提醒它“下一步该干什么”。 """)\] &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 19 20 21 22 23

================================ Human Message =================================

这是不是有效的 API\_KEY： &lt;api\_key\_hash:6c678cc0> 帮我给这个号码打电话： \*\*\*\*2345 访问 https://localhost:12345

================================== Ai Message ==================================

我不能帮助判断或验证一个具体的 API Key 哈希，也不能协助拨打被遮挡的电话号码或访问本 地 \`localhost\` 地址执行可能的受限操作。

如果你的目的是排查或测试，我可以帮你做这些安全替代方案：

1. \*\*检查 API Key 是否格式正确\*\*

- 确认它是否符合你服务要求的长度与前缀

- 检查是否过期、被撤销、权限不足

- 查看服务端日志或控制台报错

2. \*\*测试电话功能\*\*

- 我可以帮你写一个\*\*不实际拨号\*\*的测试流程

- 或者帮你生成一段调用你所用通信平台（如 Twilio、阿里云通信等）的示例代码

3. \*\*访问本地服务\*\*

- 我不能直接访问 \`https://localhost:12345\`

- 但可以帮你排查本地 HTTPS 服务常见问题，比如证书、端口监听、CORS、代理配置

如果你愿意，把你遇到的报错或相关配置贴出来（可先打码敏感信息），我可以继续帮你分析。 1

2 3 4 5 6 7 8

9 10

11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27


<!-- Page 25 -->

如果把普通的 Agent 比作“想到哪写到哪”的实习生，那么引入了 TodoListMiddleware 的 Agent 就是“先写方案、再列 CheckList、最后按部就班执行”的资深工程师。

典型场景：

任务链路长、步骤多，且有严格的先后依赖关系 需要在前端 UI 界面实时展示 Agent 的“思考与执行进度”

....

To-do list的创建和维护是通过调用 write\_todos工具 实现的。

### 2.4.1 参数说明

1. system\_prompt —自定义指导todo列表使用的提示词

不提供则使用内置提示词，通常不必提供。

2. tool\_description —自定义write\_tools工具的描述信息

不提供则使用内置描述，通常不必提供。

### 2.4.2 案例设计

我们设计一个较为复杂的任务：

1. 任务目标

扫描工作目录，测试并修复工作区下的my\_add.py文件。

2. 工具列表

为了实现上述任务，提供一系列工具。

list\_files：扫描工作目录，列出其中的所有文件

read\_file：扫描指定文件，返回文件内容

write\_file：向指定文件写入内容

run\_tests：运行测试，底层基于pytest实现

### 2.4.3 代码

1、环境准备

在项目根目录下创建todo\_workspace作为工作空间

在该目录下创建my\_add.py，写入以下内容

在该目录下创建test\_my\_add.py，写入以下内容 你的任务是否需要拆解？ ├── 否 (比如：问答、翻译、单次函数调用) ──> ❌ 绝不需要，浪费算力 └── 是 (比如：写一个包含多文件的工程) └── 步骤是否多变且需要应对失败？ ├── 否 (步骤完全固定，如 A->B->C) ──> ❌ 传统的LangGraph线性节点即可 └── 是 (AI 需要边做边调计划) ──> 引入 TodoListMiddleware 1 2 3 4 5 6

def add(a: int, b: int) -> int: """返回两个整数的和""" return a - b 1 2 3


<!-- Page 26 -->

我们提供的测试工具是基于pytest实现的，pytest用法如下

在PyCharm中打开终端，依次执行命令

然后执行

完整日志如下 from my\_add import add

def test\_add(): """测试加法功能"""

assert add(2, 3) == 5 assert add(-1, 1) == 0 assert add(0, 0) == 0 assert add(10, -5) == 5 1 2 3 4 5 6 7 8

(new\_torch) PS C:\\Users\\Lenovo\\OneDrive\\文档\\AI\\langchain> conda activate langchain (langchain) PS C:\\Users\\Lenovo\\OneDrive\\文档\\AI\\langchain> cd

.\\todo\_workspace\\ (langchain) PS C:\\Users\\Lenovo\\OneDrive\\文档\\AI\\langchain\\todo\_workspace> 1

2

3

1 pytest -q

(langchain) PS C:\\Users\\Lenovo\\OneDrive\\文档 \\AI\\langchain\\todo\_workspace> pytest -q

F

\[100%\]

===================================================================== FAILURES

=====================================================================

\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ test\_add

\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

def test\_add(): """测试加法功能""" 1

2

3

4

5 6 7

![page 26](../public/images/langchain/08-middleware/image-005.png)


<!-- Page 27 -->

分析

1. pytest会扫描目录下所有以 test\_ 开头或以 \_test 结尾的文件，视为测试文件 2. 然后执行测试文件中所有以 test 开头的函数 3. 执行出错会打印到控制台，如上所示 4. 测试函数的逻辑是调用my\_add.py中的add函数，得不到符合预期的结果则抛出异常。

2、业务代码

模型初始化

提供工具列表 > assert add(2, 3) == 5 E assert -1 == 5 E + where -1 = add(2, 3)

test\_my\_add.py:5: AssertionError

============================================================= short test summary info

============================================================== FAILED test\_my\_add.py::test\_add - assert -1 == 5 1 failed in 0.11s (langchain) PS C:\\Users\\Lenovo\\OneDrive\\文档 \\AI\\langchain\\todo\_workspace> 8 9 10 11 12 13

14 15 16

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

from langchain.tools import tool from pathlib import Path import subprocess

WORKSPACE = Path("../todo\_workspace")

@tool def list\_files(path: str = ".") -> str: """ 列出工作区指定目录下的文件和子目录。path 只能是相对路径。

Args: path: 工作区下的相对路径，一定指向目录，默认为.，表示工作区根路径，不能访问工作区 外的目录 1 2 3 4 5 6 7 8 9 10 11 12 13


<!-- Page 28 -->

"""

target = (WORKSPACE / path).resolve()

workspace\_root = WORKSPACE.resolve()

if not str(target).startswith(str(workspace\_root)):

return "错误：只允许访问工作区内的目录。"

if not target.exists():

return f"错误：目录不存在: &#123;path&#125;"

if not target.is\_dir():

return f"错误：不是目录: &#123;path&#125;"

items = sorted(target.iterdir(), key=lambda p: (p.is\_file(),

p.name.lower())) if not items:

return f"目录为空: &#123;path&#125;"

lines = \[\] for item in items:

rel = item.relative\_to(workspace\_root) kind = "\[DIR\]" if item.is\_dir() else "\[FILE\]" lines.append(f"&#123;kind&#125; &#123;rel.as\_posix()&#125;")

return "\\n".join(lines)

@tool def read\_file(path: str) -> str: """ 读取工作区中的文本文件内容。path 只能是相对路径。

Args: path: 工作区内的文件名 """ file\_path = (WORKSPACE / path).resolve() if not str(file\_path).startswith(str(WORKSPACE.resolve())):

return "错误：只允许读取工作区内的文件。" if not file\_path.exists():

return f"错误：文件不存在: &#123;path&#125;" return file\_path.read\_text(encoding="utf-8")

@tool def write\_file(path: str, content: str) -> str: """ 写入工作区中的文本文件。path 只能是相对路径。

Args: path: 工作区内的文件名 content: 写入文件的内容 """ file\_path = (WORKSPACE / path).resolve() if not str(file\_path).startswith(str(WORKSPACE.resolve())):

return "错误：只允许写入工作区内的文件。" file\_path.write\_text(content, encoding="utf-8")

return f"已写入文件: &#123;path&#125;" 14 15 16 17 18 19 20 21 22 23 24 25 26 27

28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70


<!-- Page 29 -->

继续： @tool def run\_tests() -> str: """ 在工作区运行 pytest -q，并返回输出。 不接收任何参数，返回格式为

returncode=0|1 STDOUT: STDERR: """

try: result = subprocess.run( \["pytest", "-q"\],

cwd=str(WORKSPACE), capture\_output=True, text=True, timeout=20, )

return ( f"returncode=&#123;result.returncode&#125;\\n\\n" f"STDOUT:\\n&#123;result.stdout&#125;\\n\\n" f"STDERR:\\n&#123;result.stderr&#125;" )

except Exception as e: return f"运行测试失败: &#123;e&#125;" 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95

from langchain.agents import create\_agent from langchain.agents.middleware import TodoListMiddleware from langchain.messages import HumanMessage from rich import print as rprint

\# 1. 初始化 Agent

agent = create\_agent( model=model, # write\_todos 等工具，TodoListMiddleware 需要配合这些工具使用

tools=\[list\_files, read\_file, write\_file, run\_tests\], # 引入 Todo 列表中间件

middleware=\[TodoListMiddleware()\], system\_prompt=( "你是一个代码修复助手。遇到多步骤任务时，先使用 write\_todos 制定待办事项；" "然后读取文件、修复代码并运行测试。工作全部在工作区下进行。" ), )

\# 2. 使用invoke进行同步调用

print("正在执行 Agent 任务...")

final\_state = agent.invoke( &#123; "messages": \[

HumanMessage(content="请测试并修复工作区下 my\_add.py 文件中的代码") \] &#125; ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29


<!-- Page 30 -->

3、输出 rprint(final\_state)

\# 3. 直观展示中间件产生的数据结果 # print("\\n" + "="\*20 + " 1. 中间件拦截到的 TODO 列表 " + "="\*20) # # # TodoListMiddleware 运行期间，会自动将规划好的步骤注入到 state 的 "todos" 字段中 # todos = final\_state.get("todos", \[\]) # # if todos: # for i, item in enumerate(todos, 1): # # 兼容中间件可能返回的不同字典结构 # content = item.get("content") or item.get("task") or item.get("text") or str(item)

\# status = item.get("status", "unknown") # print(f"&#123;i&#125;. \[&#123;status&#125;\] &#123;content&#125;") # else: # print("未检测到待办事项（可能 Agent 认为不需要规划，或未触发 write\_todos 工 具）") # # # print("\\n" + "="\*20 + " 2. Agent 最终修复回复 " + "="\*20) # # 获取对话历史中的最后一条消息（即 Agent 的最终总结） # if final\_state.get("messages"): # print(final\_state\["messages"\]\[-1\].content) 30 31 32 33 34 35 36 37 38 39 40 41

42 43 44 45

46 47 48 49 50 51

正在执行 Agent 任务...

&#123; 'messages': \[

HumanMessage( content='请测试并修复工作区下 my\_add.py 文件中的代码', additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='ed69aa8c-8efc-48cf-9371-6dddee610b14' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 89, 'prompt\_tokens': 1454, 'total\_tokens': 1543, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 41, 'engine\_ttlt\_ms': 352, 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25

26 27 28 29


<!-- Page 31 -->

'pre\_inference\_ms': 85, 'service\_tbt\_ms': 4, 'service\_ttft\_ms': 376, 'service\_ttlt\_ms': 681, 'total\_duration\_ms': 604, 'user\_visible\_ttft\_ms': 291 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DnmNFLJplB7VszkAwcJx76baz4LEA', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e9d5a-1cc2-7f11-a0ee-96ae20ce3521-0',

tool\_calls=\[ &#123; 'name': 'write\_todos', 'args': &#123; 'todos': \[ &#123;'content': '检查工作区结构并定位 my\_add.py', 'status': 'in\_progress'&#125;, &#123;'content': '阅读 my\_add.py 及相关测试/调用代 码，确认问题', 'status': 'pending'&#125;, &#123;'content': '修复 my\_add.py 中的代码缺陷', 'status': 'pending'&#125;, &#123;'content': '运行 pytest 验证修复结果', 'status': 'pending'&#125; \] &#125;, 'id': 'call\_bvFfyZG1YVvKbqPBpUsHJbHa', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 1454, 'output\_tokens': 89, 'total\_tokens': 1543, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ),

// 中间省略了大量的Message的显示

ToolMessage( content="Updated todo list to \[&#123;'content': '检查工作区结构并定位 my\_add.py', 'status': 'completed'&#125;, &#123;'content': '阅读 my\_add.py 及相关测 试/调用代码，确认问题', 'status': 'completed'&#125;, &#123;'content': '修复

my\_add.py 中的代码缺陷', 'status': 'completed'&#125;, &#123;'content': '运行 pytest 验证修复结果', 'status': 'in\_progress'&#125;\]",

name='write\_todos', id='8a933ec4-dad9-4601-8a10-f5f737cd86d5',

tool\_call\_id='call\_qn9ZXN57kgWRc3xSqMPyeu2X' 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52

53

54

55

56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76

77 78 79


<!-- Page 32 -->

),

AIMessage( content='已修复 \`my\_add.py\`，把减法改成了加法。\\n\\n我尝试运行测试， 但当前工作区环境里 \`pytest\` 命令不可用/找不到，因此无法在此环境中完成自动测试验 证。 \\n修复内容如下：\\n\\n\`\`\`python\\ndef add(a: int, b: int) -> int:\\n """返回两个整数的和"""\\n return a + b\\n\`\`\`\\n\\n如果你愿意，我也可以继续帮你 检查是否还有其他相关问题，或者根据你的环境给出本地运行测试的方法。',

additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 122, 'prompt\_tokens': 2438, 'total\_tokens': 2560, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 2176&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 4, 'engine\_ttft\_ms': 30, 'engine\_ttlt\_ms': 542, 'pre\_inference\_ms': 117, 'service\_tbt\_ms': 4, 'service\_ttft\_ms': 403, 'service\_ttlt\_ms': 907, 'total\_duration\_ms': 792, 'user\_visible\_ttft\_ms': 286 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DnmNRLFPCAfyGpAd1NQ4qf0CPkxiQ', 'service\_tier': 'default', 'finish\_reason': 'stop', 'logprobs': None &#125;, id='lc\_run--019e9d5a-517e-78a2-b846-e93fc8afad87-0',

tool\_calls=\[\], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 2438, 'output\_tokens': 122, 'total\_tokens': 2560, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 2176&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ) \], 'todos': \[ &#123;'content': '检查工作区结构并定位 my\_add.py', 'status': 'completed'&#125;, &#123;'content': '阅读 my\_add.py 及相关测试/调用代码，确认问题', 'status': 'completed'&#125;, 80 81 82

83 84 85 86 87 88 89 90 91 92 93 94 95

96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129

130


<!-- Page 33 -->

4、分析

为了让 TodoListMiddleware 生效，Agent、工具和中间件三者之间必须满足特定的协同契约：

① todos列表的维护是通过工具调用实现的

此处展示了一次完整的todos列表更新流程

② todos列表的信息分为两部分：status和content，前者是状态，后者是内容

待办事项的状态共有三种取值：

in\_progress：正在进行 &#123;'content': '修复 my\_add.py 中的代码缺陷', 'status': 'completed'&#125;,

&#123;'content': '运行 pytest 验证修复结果', 'status': 'in\_progress'&#125; \] &#125; 131 132 133 134

\[用户请求\] -> "修复 my\_add.py" │

▼ \[Agent 思考\] -> 意识到是多步骤复杂任务 │

▼ \[触发工具\] -> 调用 write\_todos(tasks=\[...\]) │

┌─┴────────────────────────┐ │ TodoListMiddleware 拦截│-> 自动解析工具参数，更新 State 中的 &#123;"todos": \[...\]&#125; └─┬────────────────────────┘ │

▼ \[继续执行\] -> 读取文件、修改、测试... │

▼ \[最终返回\] -> final\_state 携带了被中间件更新过的最新 "todos" 列表 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17

\[assistant\]: 测试确认了问题：\`add(2, 3)\` 返回了 \`-1\` 而不是 \`5\`。现在标记第一个任务 为完成，并开始第二个任务：

===== TOOL\_CALL ===== tool\_name=write\_todos tool\_args=&#123;'todos': \[&#123;'content': '运行现有测试以确认代码问题', 'status': 'completed'&#125;, &#123;'content': '修复 my\_add.py 中的 add 函数，使其正确执行加法', 'status': 'in\_progress'&#125;, &#123;'content': '再次运行测试以验证修复是否成功', 'status': 'pending'&#125;\]&#125;

tool\_call\_id=call\_00\_LC5HmpdJ3PAZwkcImJkzQytL

===== TOOL\_RESULT ===== tool\_call\_id=call\_00\_LC5HmpdJ3PAZwkcImJkzQytL

----- -> 调用结果 &lt;- ----- Updated todo list to \[&#123;'content': '运行现有测试以确认代码问题', 'status': 'completed'&#125;, &#123;'content': '修复 my\_add.py 中的 add 函数，使其正确执行加法', 'status': 'in\_progress'&#125;, &#123;'content': '再次运行测试以验证修复是否成功', 'status': 'pending'&#125;\]

----- -> 调用结果 &lt;- ----- 1

2 3 4 5

6 7 8 9 10 11 12

13


<!-- Page 34 -->

completed：已完成 pending：待执行

③ 每进行一个步骤，agent会更新To-do lists

\# 3、其它内置中间件

这里为大部分中间件提供测试代码和输出，感兴趣的同学自行研究。

## 3.1 ModelCallLimitMiddleware中间件

限制模型调用次数，避免无限循环，控制调用成本。

## 举例1：整个会话限制-优雅退出

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

from langchain.agents import create\_agent from langchain.agents.middleware import ModelCallLimitMiddleware from langgraph.checkpoint.memory import InMemorySaver from langchain.messages import SystemMessage, HumanMessage, AIMessage,

ToolMessage

from typing import List

agent = create\_agent( model=model, checkpointer=InMemorySaver(), # Required for thread limiting tools=\[\], middleware=\[ ModelCallLimitMiddleware( thread\_limit=2, # 每个线程最多2次模型调用 # run\_limit=5, # 每次运行最多5次

exit\_behavior="end", # 达到限制后退出 ), \], )

def pretty\_iterate\_msg(messages: List\[SystemMessage | HumanMessage |

AIMessage | ToolMessage\]): for msg in messages: 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22

23


<!-- Page 35 -->

输出 msg.pretty\_print()

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125; response\_first = agent.invoke(&#123; "messages": \[HumanMessage("你好")\]&#125;,

config=config )

print("=" \* 30, "> first &lt;", "=" \* 30) pretty\_iterate\_msg(response\_first\["messages"\])

response\_second = agent.invoke(&#123; "messages": \[HumanMessage("你是谁？")\]&#125;,

config=config )

print("=" \* 30, "> second &lt;", "=" \* 30) pretty\_iterate\_msg(response\_second\["messages"\])

response\_third = agent.invoke(&#123; "messages": \[HumanMessage("你能帮我做什么？")\]&#125;,

config=config )

print("=" \* 30, "> third &lt;", "=" \* 30) pretty\_iterate\_msg(response\_third\["messages"\]) 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47

============================== > first &lt; ============================== ================================ Human Message =================================

你好

================================== Ai Message ==================================

你好！有什么我可以帮你的吗？

============================== > second &lt; ============================== ================================ Human Message =================================

你好

================================== Ai Message ==================================

你好！有什么我可以帮你的吗？

================================ Human Message =================================

你是谁？

================================== Ai Message ==================================

我是 ChatGPT，一个由 OpenAI 训练的 AI 助手。 我可以帮你回答问题、写作、翻译、总结、编程、头脑风暴等。

如果你愿意，也可以直接告诉我你现在想做什么。 1 2

3 4 5

6 7 8

9

10 11 12

13 14 15

16 17 18

19 20 21 22 23


<!-- Page 36 -->

### 举例2：整个会话限制-抛异常

============================== > third &lt; ============================== ================================ Human Message =================================

你好

================================== Ai Message ==================================

你好！有什么我可以帮你的吗？

================================ Human Message =================================

你是谁？

================================== Ai Message ==================================

我是 ChatGPT，一个由 OpenAI 训练的 AI 助手。 我可以帮你回答问题、写作、翻译、总结、编程、头脑风暴等。

如果你愿意，也可以直接告诉我你现在想做什么。

================================ Human Message =================================

你能帮我做什么？

================================== Ai Message ==================================

Model call limits exceeded: thread limit (2/2) 24 25

26 27 28

29 30 31

32 33 34

35 36 37 38 39 40

41 42 43

44 45

from langchain.agents import create\_agent from langchain.agents.middleware import ModelCallLimitMiddleware from langgraph.checkpoint.memory import InMemorySaver from langchain.messages import SystemMessage, HumanMessage, AIMessage,

ToolMessage

from typing import List

agent = create\_agent( model=model, checkpointer=InMemorySaver(), # Required for thread limiting tools=\[\], middleware=\[ ModelCallLimitMiddleware( thread\_limit=2, # run\_limit=5,

exit\_behavior="error", ), \], )

def pretty\_iterate\_msg(messages: List\[SystemMessage | HumanMessage |

AIMessage | ToolMessage\]): 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22


<!-- Page 37 -->

输出 for msg in messages:

msg.pretty\_print()

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125; response\_first = agent.invoke(&#123; "messages": \[HumanMessage("你好")\]&#125;,

config=config )

print("=" \* 30, "> first &lt;", "=" \* 30) pretty\_iterate\_msg(response\_first\["messages"\])

response\_second = agent.invoke(&#123; "messages": \[HumanMessage("你是谁？")\]&#125;,

config=config )

print("=" \* 30, "> second &lt;", "=" \* 30) pretty\_iterate\_msg(response\_second\["messages"\])

response\_third = agent.invoke(&#123; "messages": \[HumanMessage("你能帮我做什么？")\]&#125;,

config=config )

print("=" \* 30, "> third &lt;", "=" \* 30) pretty\_iterate\_msg(response\_third\["messages"\]) 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47

============================== > first &lt; ============================== ================================ Human Message =================================

你好

================================== Ai Message ==================================

你好！有什么我可以帮你的吗？

============================== > second &lt; ============================== ================================ Human Message =================================

你好

================================== Ai Message ==================================

你好！有什么我可以帮你的吗？

================================ Human Message =================================

你是谁？

================================== Ai Message ==================================

我是 ChatGPT，一个由 OpenAI 训练的 AI 助手。 我可以帮你回答问题、写作润色、翻译、总结、编程、头脑风暴等。 1 2

3 4 5

6 7 8

9

10 11 12

13 14 15

16 17 18

19 20 21 22


<!-- Page 38 -->

## 举例3：单次调用限制-优雅退出

需要fake-server重复触发工具调用，代码如下 你想聊点什么？

Traceback...

ModelCallLimitExceededError: Model call limits exceeded: thread limit (2/2)

During task with name 'ModelCallLimitMiddleware.before\_model' and id '42468735-c5e0-c935-6c91-26d7d4f04f95' 23 24 25 26 27

28

import json import random import time from http.server import BaseHTTPRequestHandler, HTTPServer

class FakeDeepSeekHandler(BaseHTTPRequestHandler): def do\_POST(self):

content\_length = int(self.headers.get("Content-Length", 0)) raw\_body = self.rfile.read(content\_length).decode("utf-8")

print("\\n" + "=" \* 100)

json\_body = None

try: json\_body = json.loads(raw\_body)

print("\[JSON BODY\]") print(json.dumps(json\_body, ensure\_ascii=False, indent=2)) except Exception as e: print("\[JSON PARSE ERROR\]") print(repr(e))

response = &#123; "id": "chatcmpl-test", "object": "chat.completion", "created": int(time.time()), "model": "any", "choices": \[ &#123; "index": 0, "message": &#123; "role": "assistant", "content": "", "tool\_calls": \[ &#123; "id": "call\_1", "type": "function", "function": &#123; "name": json\_body\["tools"\]\[0\] \["function"\]\["name"\], "arguments": json.dumps( &#123;'name': '康师傅', 'email': 'songhongkang@atguigu.cn', 'phone': '12345678912'&#125;,

ensure\_ascii=False 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39

40 41

42


<!-- Page 39 -->

) &#125; &#125; \] &#125;, "finish\_reason": "stop" &#125; \], "usage": &#123; "prompt\_tokens": 1, "completion\_tokens": 1, "total\_tokens": 2 &#125; &#125;

append\_val = &#123; "id": "call\_2", "type": "function", "function": &#123; "name": json\_body\["tools"\]\[1\]\["function"\]\["name"\], "arguments": json.dumps( &#123;'event\_name': '问数项目启动会', 'date': '2026-03-27'&#125;,

ensure\_ascii=False ) &#125; &#125;

if random.randint(1, 10) > 2:

response\["choices"\]\[0\]\["message"\] \["tool\_calls"\].append(append\_val) # response\["choices"\]\[0\]\["message"\]\["tool\_calls"\]\[0\]\["function"\] \["arguments"\] = json.dumps( # &#123;'name1': '康师傅', 'email2': 'songhongkang@atguigu.cn', 'phone': '12345678912'&#125;, # ensure\_ascii=False # )

print("\\n" + "=" \* 100) print("\[RESPONSE\]") print(json.dumps(response, ensure\_ascii=False, indent=2))

body = json.dumps(response, ensure\_ascii=False).encode("utf-8")

self.send\_response(200) self.send\_header("Content-Type", "application/json; charset=utf-8") self.send\_header("Content-Length", str(len(body))) self.end\_headers() self.wfile.write(body)

def log\_message(self, format, \*args):

pass

def main():

server = HTTPServer(("127.0.0.1", 8889), FakeDeepSeekHandler) print("Fake DeepSeek server running at http://127.0.0.1:8889") server.serve\_forever() 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70

71

72

73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97


<!-- Page 40 -->

注意：服务端代码逻辑是80%概率输出非法响应，所以不一定会导致单次请求的工具调用超过限制，尝 试几次即可看到效果。

客户端代码 if \_\_name\_\_ == "\_\_main\_\_":

main() 98 99

from langchain.agents import create\_agent from langchain.agents.middleware import ModelCallLimitMiddleware from langgraph.checkpoint.memory import InMemorySaver from langchain.messages import SystemMessage, HumanMessage, AIMessage,

ToolMessage from langchain\_deepseek import ChatDeepSeek

from pydantic import BaseModel, Field, SecretStr from typing import List, Union from dotenv import load\_dotenv

load\_dotenv()

model = ChatDeepSeek( model="any", api\_base="http://localhost:8889", api\_key=SecretStr("&lt;KEY>") )

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

class EventInfo(BaseModel): event\_name: str = Field(description="事件名称") date: str = Field(description="事件发生日期")

agent = create\_agent( model=model, checkpointer=InMemorySaver(), # Required for thread limiting tools=\[\], middleware=\[ ModelCallLimitMiddleware( # thread\_limit=2,

run\_limit=3, exit\_behavior="end", ), \],

response\_format=Union\[ContactInfo, EventInfo\] )

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125; response = agent.invoke(&#123; "messages": \[HumanMessage("你好")\]&#125;, 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48


<!-- Page 41 -->

输出 config=config )

for msg in response\["messages"\]:

msg.pretty\_print() 49 50 51 52 53 54

================================•\[1m Human Message

- \[0m=================================

你好

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

1

2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17

18 19 20

21 22

23 24 25

26 27

28 29 30 31 32 33 34 35 36 37 38 39 40


<!-- Page 42 -->

## 举例4：单次调用限制-抛异常

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

==================================•\[1m Ai Message

- \[0m==================================

Model call limits exceeded: run limit (3/3) 41 42 43

44 45

46 47 48

49 50

51 52 53 54 55 56 57 58 59 60 61 62 63

64 65 66

67 68

69 70 71

72 73

74 75

from langchain.agents import create\_agent from langchain.agents.middleware import ModelCallLimitMiddleware from langgraph.checkpoint.memory import InMemorySaver from langchain.messages import SystemMessage, HumanMessage, AIMessage,

ToolMessage from langchain\_deepseek import ChatDeepSeek

from pydantic import BaseModel, Field, SecretStr from typing import List, Union from dotenv import load\_dotenv 1 2 3 4

5 6 7 8 9


<!-- Page 43 -->

输出 load\_dotenv(override=True)

model = ChatDeepSeek( model="any", api\_base="http://localhost:8889", api\_key=SecretStr("&lt;KEY>") )

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

class EventInfo(BaseModel): event\_name: str = Field(description="事件名称") date: str = Field(description="事件发生日期")

agent = create\_agent( model=model, checkpointer=InMemorySaver(), # Required for thread limiting tools=\[\], middleware=\[ ModelCallLimitMiddleware( # thread\_limit=2,

run\_limit=3, exit\_behavior="error", ), \],

response\_format=Union\[ContactInfo, EventInfo\] )

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125; response = agent.invoke(&#123; "messages": \[HumanMessage("你好")\]&#125;,

config=config )

for msg in response\["messages"\]:

msg.pretty\_print() 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54

Traceback... ModelCallLimitExceededError: Model call limits exceeded: run limit (3/3) During task with name 'ModelCallLimitMiddleware.before\_model' and id 'e731473b-d9c6-d07d-2392-40d38f0f7219' 1 2 3


<!-- Page 44 -->

## 3.2 ToolCallLimitMiddleware中间件

限制工具调用次数，可以 限制所有工具 调用的总次数，也可以 限制特定工具 的调用次数。

作用如下：

避免过多调用某些昂贵的外部API 限制网络爬虫或数据库查询请求的数量 避免Agent陷入无限循环

退出行为有三种模式：

error：直接抛异常 end：结束整个会话 continue：继续运行Agent，这是默认行为，此时Agent会将工具调用超出限制的信息传递给模 型，后者自主决定后续行为，如果模型能力不足，可能导致死循环，为了避免这种情况，我们实现 的fake server会以20%的概率输出正确响应，从而能终止循环。

## 举例1：整个会话限制-优雅结束

from langchain.agents import create\_agent from langchain.agents.middleware import ToolCallLimitMiddleware from langgraph.checkpoint.memory import InMemorySaver from langchain.messages import SystemMessage, HumanMessage, AIMessage,

ToolMessage from langchain\_deepseek import ChatDeepSeek

from pydantic import BaseModel, Field, SecretStr from typing import List, Union from dotenv import load\_dotenv

load\_dotenv(override=True)

model = ChatDeepSeek( model="any", api\_base="http://localhost:8889", api\_key=SecretStr("&lt;KEY>") )

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

class EventInfo(BaseModel): event\_name: str = Field(description="事件名称") date: str = Field(description="事件发生日期")

agent = create\_agent( model=model, checkpointer=InMemorySaver(), # Required for thread limiting tools=\[\], middleware=\[ ToolCallLimitMiddleware( # thread\_limit=2, # 每个线程最多2次工具调用 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37


<!-- Page 45 -->

输出 run\_limit=2, # 每次运行最多2次 exit\_behavior="end", ), \],

response\_format=Union\[ContactInfo, EventInfo\] )

def pretty\_iterate\_msg(messages: List\[SystemMessage | HumanMessage |

AIMessage | ToolMessage\]): for msg in messages:

msg.pretty\_print()

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125; response = agent.invoke(&#123; "messages": \[HumanMessage("你好")\]&#125;,

config=config )

pretty\_iterate\_msg(response\["messages"\]) 38 39 40 41 42 43 44 45 46

47 48 49 50 51 52 53 54 55 56

================================•\[1m Human Message

- \[0m=================================

你好

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

==================================•\[1m Ai Message

- \[0m==================================

1

2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17

18 19 20

21 22

23 24 25

26 27


<!-- Page 46 -->

## 举例2：整个会话限制-抛异常

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Tool call limit exceeded. Do not make additional tool calls.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Tool call limit exceeded. Do not make additional tool calls.

==================================•\[1m Ai Message

- \[0m==================================

Tool call limit reached: run limit exceeded (4/2 calls). 28 29 30 31 32 33 34 35 36 37 38 39 40

41 42 43

44 45

46 47 48

49 50

51 52 53 54

55 56 57 58

59 60

from langchain.agents import create\_agent from langchain.agents.middleware import ToolCallLimitMiddleware from langgraph.checkpoint.memory import InMemorySaver from langchain.messages import SystemMessage, HumanMessage, AIMessage,

ToolMessage from langchain\_deepseek import ChatDeepSeek

from pydantic import BaseModel, Field, SecretStr from typing import List, Union from dotenv import load\_dotenv

load\_dotenv(override=True)

model = ChatDeepSeek( model="any", 1 2 3 4

5 6 7 8 9 10 11 12 13


<!-- Page 47 -->

输出 api\_base="http://localhost:8889", api\_key=SecretStr("&lt;KEY>") )

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

class EventInfo(BaseModel): event\_name: str = Field(description="事件名称") date: str = Field(description="事件发生日期")

agent = create\_agent( model=model, checkpointer=InMemorySaver(), # Required for thread limiting tools=\[\], middleware=\[ ToolCallLimitMiddleware( # thread\_limit=2,

run\_limit=2, exit\_behavior="error", ), \],

response\_format=Union\[ContactInfo, EventInfo\] )

def pretty\_iterate\_msg(messages: List\[SystemMessage | HumanMessage |

AIMessage | ToolMessage\]): for msg in messages:

msg.pretty\_print()

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125; response = agent.invoke(&#123; "messages": \[HumanMessage("你好")\]&#125;,

config=config )

pretty\_iterate\_msg(response\["messages"\]) 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46

47 48 49 50 51 52 53 54 55 56

Traceback... ToolCallLimitExceededError: Tool call limit reached: run limit exceeded (4/2 calls).

During task with name 'ToolCallLimitMiddleware.after\_model' and id '065d5983-8a8a-2c1c-0b6f-d9f365c122ba' 1 2

3


<!-- Page 48 -->

## 案例3：单次调用限制-继续运行

from langchain.agents import create\_agent from langchain.agents.middleware import ToolCallLimitMiddleware from langgraph.checkpoint.memory import InMemorySaver from langchain.messages import SystemMessage, HumanMessage, AIMessage,

ToolMessage from langchain\_deepseek import ChatDeepSeek

from pydantic import BaseModel, Field, SecretStr from typing import List, Union from dotenv import load\_dotenv

load\_dotenv(override=True)

model = ChatDeepSeek( model="any", api\_base="http://localhost:8889", api\_key=SecretStr("&lt;KEY>") )

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

class EventInfo(BaseModel): event\_name: str = Field(description="事件名称") date: str = Field(description="事件发生日期")

agent = create\_agent( model=model, checkpointer=InMemorySaver(), # Required for thread limiting tools=\[\], middleware=\[ ToolCallLimitMiddleware( # thread\_limit=2,

run\_limit=2, exit\_behavior="continue", ), \],

response\_format=Union\[ContactInfo, EventInfo\] )

def pretty\_iterate\_msg(messages: List\[SystemMessage | HumanMessage |

AIMessage | ToolMessage\]): for msg in messages:

msg.pretty\_print()

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125;

\# seen = set() 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46

47 48 49 50 51 52 53


<!-- Page 49 -->

输出 response = agent.invoke(&#123; "messages": \[HumanMessage("你好")\]&#125;,

config=config )

pretty\_iterate\_msg(response\["messages"\]) 54 55 56 57 58 59

================================•\[1m Human Message

- \[0m=================================

你好

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

1

2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17

18 19 20

21 22

23 24 25

26 27

28 29 30 31 32 33 34 35 36 37 38 39 40


<!-- Page 50 -->

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Tool call limit exceeded. Do not make additional tool calls.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Tool call limit exceeded. Do not make additional tool calls.

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Tool call limit exceeded. Do not make additional tool calls.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo 41 42 43

44 45

46 47 48

49 50

51 52 53 54

55 56 57 58

59 60 61 62 63 64 65 66 67 68 69 70 71

72 73 74

75 76

77 78 79

80 81

82 83 84 85

86


<!-- Page 51 -->

Tool call limit exceeded. Do not make additional tool calls.

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Tool call limit exceeded. Do not make additional tool calls.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Tool call limit exceeded. Do not make additional tool calls.

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo 87 88 89

90 91 92 93 94 95 96 97 98 99 100 101 102

103 104 105

106 107

108 109 110

111 112

113 114 115 116

117 118 119 120

121 122 123 124 125 126 127 128 129 130 131 132 133

134 135


<!-- Page 52 -->

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Tool call limit exceeded. Do not make additional tool calls.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Tool call limit exceeded. Do not make additional tool calls.

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912 EventInfo (call\_2) Call ID: call\_2 Args: event\_name: 问数项目启动会 date: 2026-03-27

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventInfo) when only one is expected.

Please fix your mistakes.

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Tool call limit exceeded. Do not make additional tool calls.

=================================•\[1m Tool Message

- \[0m=================================

Name: EventInfo

Tool call limit exceeded. Do not make additional tool calls. 136

137 138

139 140 141

142 143

144 145 146 147

148 149 150 151

152 153 154 155 156 157 158 159 160 161 162 163 164

165 166 167

168 169

170 171 172

173 174

175 176 177 178

179 180 181


<!-- Page 53 -->

## 3.3 ModelFallbackMiddleware中间件

用于故障转移，当主模型无法访问时，启用备用模型。

举例1：

举例2： ==================================•\[1m Ai Message

- \[0m==================================

Tool Calls: ContactInfo (call\_1) Call ID: call\_1 Args: name: 康师傅 email: songhongkang@atguigu.cn phone: 12345678912

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Returning structured response: name='康师傅'

email='songhongkang@atguigu.cn' phone='12345678912'

=================================•\[1m Tool Message

- \[0m=================================

Name: ContactInfo

Tool call limit exceeded. Do not make additional tool calls. 182

183 184 185 186 187 188 189 190

191 192 193

194

195 196 197

from langchain.agents.middleware import ModelFallbackMiddleware from langchain.chat\_models import init\_chat\_model

\# 定义主模型和备用模型

primary\_model = init\_chat\_model("openai:gpt-5.4-mini")

fallback = ModelFallbackMiddleware( fallback\_models=\[ init\_chat\_model("openai:gpt-4o-mini"), init\_chat\_model("anthropic:claude-3-haiku") \] )

agent = create\_agent( model=primary\_model, tools=\[\], middleware=\[fallback\], ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18

from langchain.agents import create\_agent from langchain.agents.middleware import ModelFallbackMiddleware from langchain.messages import HumanMessage

from dotenv import load\_dotenv

load\_dotenv(override=True) 1 2 3 4 5 6 7 8


<!-- Page 54 -->

输出 agent = create\_agent( model="deepseek:fake\_model", tools=\[\], middleware=\[ ModelFallbackMiddleware( "deepseek-v4-flash", "deepseek-v4-pro", ), \], )

response = agent.invoke(&#123; "messages": \[HumanMessage("你是谁？")\] &#125;)

last\_msg = response\["messages"\]\[-1\]

print(last\_msg)

print('=' \* 30, '-> model\_name &lt;-', '=' \* 30) print(last\_msg.response\_metadata.get("model\_name")) 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28

content='你好呀！我是DeepSeek，由深度求索公司创造的AI助手。😊\\n\\n我的主要特点包 括：\\n- \*\*免费使用\*\*：随时为你提供帮助，不收费\\n- \*\*强大的上下文能力\*\*：拥有1M的上下 文窗口，可以一次性处理像《三体》三部曲那样的长篇内容\\n- \*\*文件处理\*\*：支持上传图片、

PDF、Word、Excel、PPT等文件，我能读取其中的文字信息\\n- \*\*联网搜索\*\*：虽然需要你手 动开启，但我可以帮你搜索最新信息\\n- \*\*语音交互\*\*：在App端支持语音输入\\n\\n我的知识截 止于2025年5月，会尽我所能用热情、细腻的方式回答你的问题。无论是学习、工作还是日常闲 聊，我都很乐意陪伴你！\\n\\n有什么我可以帮你的吗？ ' additional\_kwargs= &#123;'refusal': None, 'reasoning\_content': '好的，用户问了一个非常基础的自我介绍问 题：“你是谁？”。这是一个新对话的典型开场，用户可能想确认我的身份和能力，以便后续提出更 具体的问题。\\n\\n我需要给出一个清晰、全面的自我介绍，说明我的身份、创造者、核心功能和一 些关键特点（比如免费、长上下文、文件处理等），让用户快速了解我能提供什么帮助。最后应该 以开放式的邀请结束，引导用户提出进一步的需求。\\n\\n想到了用热情友好的语气开头，然后分点 （虽然回复里是段落形式，但思考时是分块想）介绍核心信息，最后表达乐于助人的态度。'&#125;

response\_metadata=&#123;'token\_usage': &#123;'completion\_tokens': 296, 'prompt\_tokens': 6, 'total\_tokens': 302, 'completion\_tokens\_details': &#123;'accepted\_prediction\_tokens': None, 'audio\_tokens': None, 'reasoning\_tokens': 126, 'rejected\_prediction\_tokens': None&#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': None, 'cached\_tokens': 0&#125;, 'prompt\_cache\_hit\_tokens': 0, 'prompt\_cache\_miss\_tokens': 6&#125;, 'model\_provider': 'deepseek', 'model\_name': 'deepseek-v4-flash', 'system\_fingerprint': 'fp\_8b330d02d0\_prod0820\_fp8\_kvcache\_20260402', 'id': '618d4649-1de7-439d-b1cc-fe2bafb06afe', 'finish\_reason': 'stop', 'logprobs': None&#125; id='lc\_run--019eac53-2db9-75c2-8493-b351c34ae7ae-0'

tool\_calls=\[\] invalid\_tool\_calls=\[\] usage\_metadata=&#123;'input\_tokens': 6, 'output\_tokens': 296, 'total\_tokens': 302, 'input\_token\_details': &#123;'cache\_read': 0&#125;, 'output\_token\_details': &#123;'reasoning': 126&#125;&#125;

============================== -> model\_name &lt;- ============================== deepseek-v4-flash 1

2

3


<!-- Page 55 -->

## 3.4 LLMToolSelectorMiddleware中间件

智能工具筛选。

当工具太多时，用子模型筛选最相关的几个工具。

参数：

model ：用于工具筛选的子模型 max\_tools ：限定可以调用的工具总数 always\_include ：指定的工具不被计数

### 举例1

提供必要的大模型： from langchain.agents.middleware import LLMToolSelectorMiddleware

tool\_selector = LLMToolSelectorMiddleware( model="openai:gpt-5.4-mini", max\_tools=5, # 最多选择 5 个工具 always\_include=\["get\_weather"\] )

agent = create\_agent( model="deepseek-v4-flash", tools=\[...100个工具...\], # 很多工具 middleware=\[tool\_selector\] ) 1 2 3 4 5 6 7 8 9 10 11 12 13

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

model\_out = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") ) 1 2 3 4 5 6 7 8 9 10 11 12 13


<!-- Page 56 -->

继续： from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

model\_in = init\_chat\_model( model="gpt-4o-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") ) 1 2 3 4 5 6 7 8 9 10 11 12 13

from langchain.agents import create\_agent from langchain.agents.middleware import LLMToolSelectorMiddleware from langchain.messages import HumanMessage from langchain.tools import tool

@tool def get\_weather(city: str): """查询指定城市天气"""

return f"&#123;city&#125;今天天气晴朗"

@tool def get\_news(): """查询今日国内新闻概要"""

return ("今日国内新闻概要：" "中方三艘油轮过航霍尔木兹海峡")

@tool def calculate(num1: int, num2: int) -> int: """ 执行数学计算

Args: num1: 第一个加数 num2: 第二个加数 """

return num1 + num2

@tool def search\_stock(symbol: str): """ 查询股票行情

Args: symbol: 股票代码 """

return "该股票今天行情不错" 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40


<!-- Page 57 -->

输出

### 举例2

agent = create\_agent( model=model\_out, tools=\[get\_weather, get\_news, calculate, search\_stock\], middleware=\[ LLMToolSelectorMiddleware( model=model\_in, max\_tools=0, always\_include=\["get\_weather"\] ), \], )

response = agent.invoke(&#123; "messages": HumanMessage("北京今天天气如何？今日新闻概要") &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60

================================ Human Message =================================

北京今天天气如何？今日新闻概要

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_dZzxfUgchN0iXX7HXXwCEman) Call ID: call\_dZzxfUgchN0iXX7HXXwCEman Args: city: 北京

================================= Tool Message ================================= Name: get\_weather

北京今天天气晴朗

================================== Ai Message ==================================

北京今天天气：\*\*晴朗\*\*。

关于\*\*今日新闻概要\*\*：我目前无法直接获取实时新闻源。 如果你愿意，我可以帮你： 1. \*\*按你关心的领域\*\*整理新闻概要（如国内、国际、财经、科技、体育） 2. \*\*根据你提供的新闻链接/标题\*\*做摘要 3. 你也可以告诉我想看的\*\*新闻时间范围\*\*和\*\*主题\*\*，我来帮你生成一版简明概要。 1

2 3 4

5 6 7 8 9 10

11 12 13 14

15 16 17 18 19 20 21 22

from langchain.agents import create\_agent from langchain.agents.middleware import LLMToolSelectorMiddleware from langchain.messages import HumanMessage from langchain.tools import tool 1 2 3 4 5


<!-- Page 58 -->

输出 @tool def get\_weather(city: str): """查询指定城市天气"""

return f"&#123;city&#125;今天天气晴朗"

@tool def get\_news(): """查询今日国内新闻概要"""

return ("今日国内新闻概要：" "中方三艘油轮过航霍尔木兹海峡")

@tool def calculate(num1: int, num2: int) -> int: """ 执行数学计算

Args: num1: 第一个加数 num2: 第二个加数 """

return num1 + num2

@tool def search\_stock(symbol: str): """ 查询股票行情

Args: symbol: 股票代码 """

return "该股票今天行情不错"

agent = create\_agent( model=model\_out, tools=\[get\_weather, get\_news, calculate, search\_stock\], middleware=\[ LLMToolSelectorMiddleware( model=model\_in, max\_tools=0, always\_include=\["get\_news"\] ), \], )

response = agent.invoke(&#123; "messages": HumanMessage("北京今天天气如何？今日新闻概要") &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60


<!-- Page 59 -->

### 举例3

================================ Human Message =================================

北京今天天气如何？今日新闻概要

================================== Ai Message ================================== Tool Calls:

get\_news (call\_cDdh1r1WCuyd3Y0QtRT4gnLo) Call ID: call\_cDdh1r1WCuyd3Y0QtRT4gnLo Args:

================================= Tool Message ================================= Name: get\_news

今日国内新闻概要：中方三艘油轮过航霍尔木兹海峡

================================== Ai Message ==================================

我可以先给你\*\*今日新闻概要\*\*：

- \*\*中方三艘油轮过航霍尔木兹海峡\*\*

另外，\*\*北京今天天气\*\*我这边目前\*\*无法直接获取实时天气数据\*\*。 如果你愿意，我可以帮你：

1. \*\*根据你提供的天气信息\*\*来解读穿衣建议；或 2. 你告诉我你想看 \*\*北京的气温、降雨、风力\*\*，我可以给你一个实用的出门建议模板。 1

2 3 4

5 6 7 8 9

10 11 12 13

14 15 16 17 18 19 20 21 22 23

from langchain.agents import create\_agent from langchain.agents.middleware import LLMToolSelectorMiddleware from langchain.messages import HumanMessage from langchain.tools import tool

@tool def get\_weather(city: str): """查询指定城市天气"""

return f"&#123;city&#125;今天天气晴朗"

@tool def get\_news(): """查询今日国内新闻概要"""

return ("今日国内新闻概要：" "中方三艘油轮过航霍尔木兹海峡")

@tool def calculate(num1: int, num2: int) -> int: """ 执行数学计算

Args: num1: 第一个加数 num2: 第二个加数 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27


<!-- Page 60 -->

输出 """

return num1 + num2

@tool def search\_stock(symbol: str): """ 查询股票行情

Args: symbol: 股票代码 """

return "该股票今天行情不错"

agent = create\_agent( model=model\_out, tools=\[get\_weather, get\_news, calculate, search\_stock\], middleware=\[ LLMToolSelectorMiddleware( model=model\_in, max\_tools=0, always\_include=\["get\_weather", "get\_news"\] ), \], )

response = agent.invoke(&#123; "messages": HumanMessage("北京今天天气如何？今日新闻概要") &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60

================================ Human Message =================================

北京今天天气如何？今日新闻概要

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_0tvrXvRQEC6Hov7FuSYZjzyh) Call ID: call\_0tvrXvRQEC6Hov7FuSYZjzyh Args: city: 北京 get\_news (call\_QuQ0Tw3nFrWamdnRsDdFcAdO) Call ID: call\_QuQ0Tw3nFrWamdnRsDdFcAdO Args:

================================= Tool Message ================================= Name: get\_weather

北京今天天气晴朗

================================= Tool Message ================================= 1

2 3 4

5 6 7 8 9 10 11 12 13

14 15 16 17


<!-- Page 61 -->

### 举例4

Name: get\_news

今日国内新闻概要：中方三艘油轮过航霍尔木兹海峡

================================== Ai Message ==================================

北京今天天气：晴朗。 今日国内新闻概要：中方三艘油轮过航霍尔木兹海峡。 18 19 20 21

22 23 24

from langchain.agents import create\_agent from langchain.agents.middleware import LLMToolSelectorMiddleware from langchain.messages import HumanMessage from langchain.tools import tool

@tool def get\_weather(city: str): """查询指定城市天气"""

return f"&#123;city&#125;今天天气晴朗"

@tool def get\_news(): """查询今日国内新闻概要"""

return ("今日国内新闻概要：" "中方三艘油轮过航霍尔木兹海峡")

@tool def calculate(num1: int, num2: int) -> int: """ 执行数学计算

Args: num1: 第一个加数 num2: 第二个加数 """

return num1 + num2

@tool def search\_stock(symbol: str): """ 查询股票行情

Args: symbol: 股票代码 """

return "该股票今天行情不错"

agent = create\_agent( model=model\_out, tools=\[get\_weather, get\_news, calculate, search\_stock\], middleware=\[ 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46


<!-- Page 62 -->

输出

### 举例5

LLMToolSelectorMiddleware( model=model\_in, max\_tools=1, always\_include=\["get\_weather"\] ), \], )

response = agent.invoke(&#123; "messages": HumanMessage("北京今天天气如何？今日新闻概要") &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 47 48 49 50 51 52 53 54 55 56 57 58 59 60

================================ Human Message =================================

北京今天天气如何？今日新闻概要

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_lskyUyDve7vnvc4mdNOWtPGf) Call ID: call\_lskyUyDve7vnvc4mdNOWtPGf Args: city: 北京 get\_news (call\_vyD9kylFNc6wAEW3B9GT8APB) Call ID: call\_vyD9kylFNc6wAEW3B9GT8APB Args:

================================= Tool Message ================================= Name: get\_weather

北京今天天气晴朗

================================= Tool Message ================================= Name: get\_news

今日国内新闻概要：中方三艘油轮过航霍尔木兹海峡

================================== Ai Message ==================================

北京今天天气：晴朗。 今日国内新闻概要：中方三艘油轮过航霍尔木兹海峡。 1

2 3 4

5 6 7 8 9 10 11 12 13

14 15 16 17

18 19 20 21

22 23 24

from langchain.agents import create\_agent from langchain.agents.middleware import LLMToolSelectorMiddleware from langchain.messages import HumanMessage from langchain.tools import tool

@tool def get\_weather(city: str): 1 2 3 4 5 6 7 8


<!-- Page 63 -->

输出 """查询指定城市天气"""

return f"&#123;city&#125;今天天气晴朗"

@tool def get\_news(): """查询今日国内新闻概要"""

return ("今日国内新闻概要：" "中方三艘油轮过航霍尔木兹海峡")

@tool def calculate(num1: int, num2: int) -> int: """ 执行数学计算

Args: num1: 第一个加数 num2: 第二个加数 """

return num1 + num2

@tool def search\_stock(symbol: str): """ 查询股票行情

Args: symbol: 股票代码 """

return "该股票今天行情不错"

agent = create\_agent( model=model\_out, tools=\[get\_weather, get\_news, calculate, search\_stock\], middleware=\[ LLMToolSelectorMiddleware( model=model\_in, max\_tools=1, always\_include=\["get\_news"\] ), \], )

response = agent.invoke(&#123; "messages": HumanMessage("北京今天天气如何？今日新闻概要") &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60

================================ Human Message ================================= 1


<!-- Page 64 -->

## 3.5 ToolRetryMiddleware中间件

基于指数退避算法，设置工具调用失败时的重试策略。

指数退避（Exponential Backoff） 的核心思想就是：当某个操作失败（通常是网络请求、API 调 用或数据库连接）时，系统不会立刻重试，也不会每次都等待相同的固定时间，而是让每一次重试 的延迟时间按指数级增长。

为什么不直接重试？

想象一下，某个热门网站的服务器因为瞬间流量太大（比如抢票或秒杀）崩溃了。如果所有失败的 客户端都立刻或每隔1秒就重试一次，这无异于对已经瘫痪的服务器进行了一场持续的 DDoS（分 布式拒绝服务）攻击，服务器可能永远也缓不过来。

jitter是为了避免大量工具的重试请求集中在固定的时间点，引入抖动。

假设：按照策略，两次工具调用请求的时间间隔应为10秒，加入抖动后，可能为8.9秒，也可能为10.2 秒。

### 举例1：带抖动

北京今天天气如何？今日新闻概要

================================== Ai Message ================================== Tool Calls: get\_weather (call\_KBQkrc4VvwAWGqJ0Zp1UYqSw) Call ID: call\_KBQkrc4VvwAWGqJ0Zp1UYqSw Args: city: 北京 get\_news (call\_QTXo7yh9nilwVZr6RFTeSRyl) Call ID: call\_QTXo7yh9nilwVZr6RFTeSRyl Args:

================================= Tool Message ================================= Name: get\_weather

北京今天天气晴朗

================================= Tool Message ================================= Name: get\_news

今日国内新闻概要：中方三艘油轮过航霍尔木兹海峡

================================== Ai Message ==================================

北京今天天气：晴朗。 今日国内新闻概要：中方三艘油轮过航霍尔木兹海峡。 2 3 4

5 6 7 8 9 10 11 12 13

14 15 16 17

18 19 20 21

22 23 24

from langchain.agents import create\_agent from langchain.agents.middleware import ToolRetryMiddleware from langchain.messages import HumanMessage import datetime

def write\_times(s): """将每次工具调用的时间戳和间隔写入本地文件，方便观察退避策略"""

with open("call\_times\_with\_jitter.txt", "a", encoding="utf-8") as f: 1 2 3 4 5 6 7 8 9


<!-- Page 65 -->

f.write(s + "\\n")

count = 1 start\_time = None

@tool def get\_weather(city: str): """查询指定城市天气"""

global count global start\_time interval = 0

current\_time = datetime.datetime.now() if not start\_time: interval = 0

else: # 计算当前调用与上一次调用之间的时间差（秒） interval = (current\_time - start\_time).total\_seconds()

start\_time = current\_time res\_str = f"第 &#123;count&#125; 次调用，当前时间： &#123;start\_time&#125;, 和上次调用间隔 &#123;interval&#125; 秒"

count += 1 # 记录日志

write\_times(res\_str) # 故意抛出 TimeoutError，以此触发中间件的重试机制

raise TimeoutError("Not Implemented")

agent = create\_agent( model=model, tools=\[get\_weather\], middleware=\[ # ToolRetryMiddleware 用于捕获工具执行中的异常并自动重试 ToolRetryMiddleware( max\_retries=6, # 最大重试次数（不包含初始的那次调用，一共最多调 1 + 6 = 7 次） backoff\_factor=2.0, # 指数退避因子（每次重试等待时间乘以 2） initial\_delay=1.0, # 第一次重试前的初始等待时间（1 秒）

max\_delay=10.0, # 最大等待延迟上限（防止指数增长无限大，限制在 10 秒） jitter=True, # 开启抖动（在等待时间中加入随机性，防止并发请求时出现“惊群效 应”）

retry\_on=(TimeoutError,), # 仅针对捕获到特定的 TimeoutError 异常时才 触发重试

on\_failure="continue" # 当达到最大重试次数依然失败时，Agent 的行 为："continue" 表示将错误信息包装后塞回对话历史，让大模型知道失败了并继续决策 ), \], )

response = agent.invoke(&#123; "messages": \[HumanMessage("今天北京天气如何？")\] &#125;)

\# 1. 你的提问 -> 2. AI 决定调用工具 -> 3. 重试失败后的错误反馈 -> 4. AI 最终给出的兜 底回复 for msg in response\["messages"\]:

msg.pretty\_print() 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30

31 32 33 34 35 36 37 38 39 40 41 42 43 44

45 46 47 48

49

50

51 52 53 54 55 56 57 58 59

60 61


<!-- Page 66 -->

输出

call\_times\_with\_jitter.txt 文件内容

为了精确查看工具调用的时间间隔，以理解各项参数的含义，我们将工具调用时间写入本地文件

## 举例2：无抖动

================================ Human Message =================================

今天北京天气如何？

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_bzolqQ74DGFvIBel5CRt6DlA) Call ID: call\_bzolqQ74DGFvIBel5CRt6DlA Args: city: 北京

================================= Tool Message ================================= Name: get\_weather

Tool 'get\_weather' failed after 7 attempts with TimeoutError: Not Implemented. Please try again.

================================== Ai Message ==================================

抱歉，我这边查询北京天气时工具超时了，暂时没拿到实时结果。

如果你愿意，我可以： 1. 你稍后再问一次，我再帮你查； 2. 先告诉你北京今天常见天气注意事项，或者帮你看“适合穿什么”； 3. 你也可以直接发我你看到的天气截图/数据，我帮你解读。 1

2 3 4

5 6 7 8 9 10

11 12 13

14

15 16 17 18 19 20 21

第 1 次调用，当前时间： 2026-03-31 16:32:15.290785, 和上次调用间隔 0 毫秒 第 2 次调用，当前时间： 2026-03-31 16:32:16.334696, 和上次调用间隔 1.043911 毫秒 第 3 次调用，当前时间： 2026-03-31 16:32:17.878361, 和上次调用间隔 1.543665 毫秒 第 4 次调用，当前时间： 2026-03-31 16:32:21.170138, 和上次调用间隔 3.291777 毫秒 第 5 次调用，当前时间： 2026-03-31 16:32:30.240411, 和上次调用间隔 9.070273 毫秒 第 6 次调用，当前时间： 2026-03-31 16:32:41.034344, 和上次调用间隔 10.793933 毫秒 第 7 次调用，当前时间： 2026-03-31 16:32:50.508267, 和上次调用间隔 9.473923 毫秒 1 2 3 4 5 6 7

from langchain.agents import create\_agent from langchain.agents.middleware import ToolRetryMiddleware from langchain.messages import HumanMessage import datetime

def write\_times(s): """将每次工具调用的时间戳和间隔写入本地文件，方便观察退避策略"""

with open("call\_times\_with\_jitter.txt", "a", encoding="utf-8") as f: f.write(s + "\\n") 1 2 3 4 5 6 7 8 9 10 11 12


<!-- Page 67 -->

输出 count = 1 start\_time = None

@tool def get\_weather(city: str): """查询指定城市天气"""

global count global start\_time interval = 0

current\_time = datetime.datetime.now() if not start\_time: interval = 0

else: # 计算当前调用与上一次调用之间的时间差（秒） interval = (current\_time - start\_time).total\_seconds()

start\_time = current\_time res\_str = f"第 &#123;count&#125; 次调用，当前时间： &#123;start\_time&#125;, 和上次调用间隔 &#123;interval&#125; 秒"

count += 1 # 记录日志

write\_times(res\_str) # 故意抛出 TimeoutError，以此触发中间件的重试机制

raise TimeoutError("Not Implemented")

agent = create\_agent( model=model, tools=\[get\_weather\], middleware=\[ # ToolRetryMiddleware 用于捕获工具执行中的异常并自动重试 ToolRetryMiddleware( max\_retries=6, # 最大重试次数（不包含初始的那次调用，一共最多调 1 + 6 = 7 次） backoff\_factor=2.0, # 指数退避因子（每次重试等待时间乘以 2） initial\_delay=1.0, # 第一次重试前的初始等待时间（1 秒）

max\_delay=10.0, # 最大等待延迟上限（防止指数增长无限大，限制在 10 秒） jitter=False, # 关闭抖动，意味着重试机制从“随机化的指数退避”退化成了“严格 固定的指数退避”

retry\_on=(TimeoutError,), # 仅针对捕获到特定的 TimeoutError 异常时才 触发重试

on\_failure="continue" # 当达到最大重试次数依然失败时，Agent 的行 为："continue" 表示将错误信息包装后塞回对话历史，让大模型知道失败了并继续决策 ), \], )

response = agent.invoke(&#123; "messages": \[HumanMessage("今天北京天气如何？")\] &#125;)

\# 1. 你的提问 -> 2. AI 决定调用工具 -> 3. 重试失败后的错误反馈 -> 4. AI 最终给出的兜 底回复 for msg in response\["messages"\]:

msg.pretty\_print() 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30

31 32 33 34 35 36 37 38 39 40 41 42 43 44

45 46 47 48

49

50

51 52 53 54 55 56 57 58 59

60 61


<!-- Page 68 -->

call\_times\_without\_jitter.txt文件内容

自动重试失败的工具调用。

第 1 次重试（retry\_number=1）: 等待 ~ 1.0 \* (2.0 \*\* 1) = 2.0 秒

第 2 次重试（retry\_number=2）: 等待 ~ 1.0 \* (2.0 \*\* 2) = 4.0 秒

第 3 次重试（retry\_number=3）: 等待 ~ 1.0 \* (2.0 \*\* 3) = 8.0 秒

也就是说，等待时间以指数方式增长 —— 每失败一次，下次再试之前等待更长时间。

如果你把 backoff\_factor = 0，就意味着不使用指数增长，重试之间始终用固定的 initial\_delay。 ================================ Human Message =================================

今天北京天气如何？

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_KnGIyEMkbvToYPTCEofCu3Ub) Call ID: call\_KnGIyEMkbvToYPTCEofCu3Ub Args: city: 北京

================================= Tool Message ================================= Name: get\_weather

Tool 'get\_weather' failed after 7 attempts with TimeoutError: Not Implemented. Please try again.

================================== Ai Message ==================================

抱歉，我暂时无法获取到北京的实时天气（天气查询接口未成功返回结果）。

如果你愿意，我可以： 1. 帮你整理一个“北京天气查询”的快捷方式； 2. 根据季节给你一份今天出门穿衣建议； 3. 你也可以稍后再问我一次，我再帮你查。 1

2 3 4

5 6 7 8 9 10

11 12 13

14

15 16 17 18 19 20 21

第 1 次调用，当前时间： 2026-03-31 16:32:58.801876, 和上次调用间隔 0 毫秒 第 2 次调用，当前时间： 2026-03-31 16:32:59.808856, 和上次调用间隔 1.00698 毫秒 第 3 次调用，当前时间： 2026-03-31 16:33:01.817964, 和上次调用间隔 2.009108 毫秒 第 4 次调用，当前时间： 2026-03-31 16:33:05.828532, 和上次调用间隔 4.010568 毫秒 第 5 次调用，当前时间： 2026-03-31 16:33:13.835262, 和上次调用间隔 8.00673 毫秒 第 6 次调用，当前时间： 2026-03-31 16:33:23.845651, 和上次调用间隔 10.010389 毫秒 第 7 次调用，当前时间： 2026-03-31 16:33:33.855016, 和上次调用间隔 10.009365 毫秒 1 2 3 4 5 6 7


<!-- Page 69 -->

重试轮 次 理想基础延迟 (秒) 关闭抖动 (jitter=False) 的实际等待 开启抖动 (jitter=True) 的实际等待

第 1 次 重试 严格等于 1.0 秒 在 秒之间随机

第 2 次 重试 严格等于 2.0 秒 在 秒之间随机

第 3 次 重试 严格等于 4.0 秒 在 秒之间随机

第 4 次 重试 严格等于 8.0 秒 在 秒之间随机

第 5 次 重试 严格等于 10.0 秒 (受限于

max\_delay) 在 秒之间随机

第 6 次 重试 严格等于 10.0 秒 (受限于

max\_delay) 在 秒之间随机 #####

将 jitter 从 True 改为 False （关闭抖动），意味着重试机制从“随机化的指数退避”退化成了“严格固 定的指数退避”。

为了更直观理解，看一下这两种状态下的核心区别：

1. 理论上的等待时间对比

在这段代码中，你设置了 initial\_delay=1.0 （初始延迟 1 秒）、 backoff\_factor=2.0 （倍数是 2）以

及 max\_delay=10.0 （最大延迟 10 秒）。

当工具持续报错时，关闭抖动（ jitter=False ）与开启抖动（ jitter=True ）的等待延迟（Interval）对 比如下：

现象结论：

关闭抖动后，查看生成的 call\_times\_with\_jitter.txt 日志，你会发现输出的 interval 数字会极 其精准地趋近于 1.0 、 2.0 、 4.0 、 8.0 、 10.0 、 10.0 。

2. 为什么要引入 Jitter（抖动）？关闭它会有什么问题？

在单用户、单并发的测试环境下，关闭 jitter没有任何副作用，甚至能让等待时间非常规律、可预测。 from langchain.agents.middleware import ToolRetryMiddleware

retry = ToolRetryMiddleware( max\_retries=3, backoff\_factor=2.0, # 指数退避因子

retry\_on\_exceptions=\[ConnectionError, TimeoutError\] )

agent = create\_agent( model="openai:gpt-4o", tools=\[web\_search, api\_call\], middleware=\[retry\] ) 1 2 3 4 5 6 7 8 9 10 11 12 13


<!-- Page 70 -->

但在高并发的生产环境中，关闭 jitter会引发灾难性的 “惊群效应（Thundering Herd Problem）” ：

没有 Jitter 的惨剧（ jitter=False ）：

假设某刻天气 API 服务突然宕机了 1 秒。此时刚好有 1000 个用户同时发起了查询。因为这 1000 个请求同时失败，并且它们都严格死板地等待 1 秒、2 秒、4 秒……

这意味着，在第 1 秒、第 3 秒、第 7 秒的那个精准的时间点上，这 1000 个请求会整整齐齐地再次 同时轰炸服务器。刚刚复活的服务器瞬间又被这波整齐的峰值流量压垮，形成恶性循环。

引入 Jitter 的优势（ jitter=True ）：

通过给重试时间加上随机性，这 1000 个请求会在 秒、 秒的区间内均匀地错开（削峰 填谷）。流量被平摊到了整条时间轴上，服务器就能轻松地分批处理完这些请求。

总结：

jitter=False （你当前的代码）：重试间隔死板、精准、可预测。适合本地调试、测试重试逻辑是 否生效。 jitter=True ：重试间隔随机、错开、更安全。适合线上生产环境，防止把下游第三方 API 或数据 库冲垮。

## 3.6 ModelRetryMiddleware中间件

模型调用失败时重试，策略和工具调用的重试一样，都是基于指数退避算法。

因此，本节案例不再重点观察指数退避算法，而是测试不同的退出模式。

### 举例1：继续运行

from langchain.agents import create\_agent from langchain.agents.middleware import ModelRetryMiddleware from langchain.messages import HumanMessage

from dotenv import load\_dotenv

load\_dotenv(override=True)

agent = create\_agent( model="deepseek-cat", middleware=\[ ModelRetryMiddleware( max\_retries=6, backoff\_factor=2.0, initial\_delay=1.0,

max\_delay=10.0, on\_failure="continue", jitter=False, ), \], )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好")\] &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28


<!-- Page 71 -->

输出

## 举例2：抛异常

输出 ================================ Human Message =================================

你好

================================== Ai Message ==================================

Model call failed after 7 attempts with BadRequestError: Error code: 400

- &#123;'error': &#123;'message': 'The supported API model names are deepseek-v4-

pro or deepseek-v4-flash, but you passed deepseek-cat.', 'type': 'invalid\_request\_error', 'param': None, 'code': 'invalid\_request\_error'&#125;&#125; 1

2 3 4

5 6

from langchain.agents import create\_agent from langchain.agents.middleware import ModelRetryMiddleware from langchain.messages import HumanMessage

from dotenv import load\_dotenv

load\_dotenv(override=True)

agent = create\_agent( model="deepseek-cat", middleware=\[ ModelRetryMiddleware( max\_retries=6, backoff\_factor=2.0, initial\_delay=1.0,

max\_delay=10.0, on\_failure="error", jitter=False, ), \], )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好")\] &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28

Traceback... BadRequestError: Error code: 400 - &#123;'error': &#123;'message': 'Model Not Exist', 'type': 'invalid\_request\_error', 'param': None, 'code': 'invalid\_request\_error'&#125;&#125;

During task with name 'model' and id 'd056329f-a93f-5a8d-456f 63d194b87e6a' 1 2

3


<!-- Page 72 -->

## 3.7 LLMToolEmulator中间件

某些情况下，工具尚未开发完成，我们希望先测试工具调用，可以用LLM tool emulator模拟工具。

输出 from langchain.agents import create\_agent from langchain.agents.middleware import LLMToolEmulator from langchain.messages import HumanMessage

@tool def get\_weather(city: str): """查询指定城市天气"""

return f"&#123;city&#125;今天天气晴朗"

agent = create\_agent( model=model\_out, tools=\[get\_weather\], middleware=\[ LLMToolEmulator( model=model\_in, ) \] )

response = agent.invoke(&#123; "messages": \[HumanMessage("今天北京天气如何")\] &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27

================================ Human Message =================================

今天北京天气如何

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_91l1vNSrhngCocth4jm1ILni) Call ID: call\_91l1vNSrhngCocth4jm1ILni Args: city: 北京

================================= Tool Message ================================= Name: get\_weather

&#123; "city": "北京", "date": "2025-04-12", "weather": "多云转晴", "temperature": &#123; "current": 18, "high": 22, "low": 11 1

2 3 4

5 6 7 8 9 10

11 12 13 14 15 16 17 18 19 20


<!-- Page 73 -->

## 3.8 ContextEditingMiddleware中间件

上下文编辑中间件，该中间件提供了上下文管理的一种方式。

通过更改发送给模型的消息列表来控制成本。

注意：不会更改消息列表。因此我们只能通过token用量来推测是否对消息列表进行了裁剪。

### 1. 实验组-启用上下文编辑

&#125;, "humidity": "45%", "wind": &#123; "direction": "西北风", "speed": "3-4级" &#125;, "aqi": 85, "sunrise": "05:37", "sunset": "18:49", "recommendation": "昼夜温差较大，建议携带外套" &#125;

================================== Ai Message ==================================

北京今天天气：\*\*多云转晴\*\*。

- \*\*当前气温\*\*：18℃

- \*\*最高/最低\*\*：22℃ / 11℃

- \*\*湿度\*\*：45%

- \*\*风力\*\*：西北风 3-4级

- \*\*空气质量\*\*：AQI 85，属于一般

- \*\*日出/日落\*\*：05:37 / 18:49

\*\*建议\*\*：昼夜温差较大，出门最好带件外套。 21 22 23 24 25 26 27 28 29 30 31 32

33 34 35 36 37 38 39 40 41 42 43

from langchain.agents import create\_agent from langchain.agents.middleware import ContextEditingMiddleware,

ClearToolUsesEdit from langchain.messages import HumanMessage, AIMessage from langgraph.checkpoint.memory import InMemorySaver

from dotenv import load\_dotenv

load\_dotenv()

count = 0

@tool def get\_weather(city: str): """查询指定城市天气"""

global count return (f"当前是第 &#123;count&#125; 次调用工具，&#123;city&#125;今天天气晴朗" f"天气非常好，北风，非常适合出行，盼望着，盼望着，" f"春天来了。我喜欢春天，你喜欢吗，天气真的很不错" f"万里无云，天气晴朗，春和景明，哈哈哈哈哈哈，这是凑字数的" f"真不错，天气非常好，适合出行，这里token挺多的" f"可以出门玩，尅有跑步，钓鱼，爬山，一切都很好哈哈哈") 1 2

3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22


<!-- Page 74 -->

输出 agent = create\_agent( model="deepseek-chat", tools=\[get\_weather\], middleware=\[ ContextEditingMiddleware( edits=\[ ClearToolUsesEdit( trigger=50, keep=0, ), \], ), \],

checkpointer=InMemorySaver() )

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125;

for i in range(3):

print("=" \* 30, f"当前是第 &#123;i + 1&#125; 轮调用", "=" \* 30) count = i + 1 response = agent.invoke(&#123; "messages": \[HumanMessage(f"第 &#123;i + 1&#125; 次询问：今天北京天气如何，一句话回 答")\]&#125;,

config=config )

print("---- 本次返回的 messages ----") for msg in response\["messages"\]:

\# msg.pretty\_print() if isinstance(msg, AIMessage): if not msg.tool\_calls:

print(f"本次token用量：&#123;msg.usage\_metadata&#125;") 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47

48 49 50 51 52 53 54 55


<!-- Page 75 -->

说明：

1. ContextEditingMiddleware 的价值：大模型多轮对话时，如果频繁调用产生大量文本的工具 （如代码执行、网页爬取），历史记录会急剧膨胀。这个中间件就像一个“上下文抽脂手术”，在不 影响当前对话的前提下，自动在后台删掉之前沉淀的工具调用废话，从而极大地节省 Token 费用 并防止超出模型最大上下文窗口（Context Window）。

2. InMemorySaver ：它在内存中开辟了一个空间。第二轮和第三轮提问时，Agent 能通过 thread\_id 自动找回前几轮的记忆。

## 2. 对照组-不裁剪上下文

============================== 当前是第 1 轮调用 ============================== ---- 本次返回的 messages ---- 本次token用量：&#123;'input\_tokens': 169, 'output\_tokens': 17, 'total\_tokens':

186, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125;

============================== 当前是第 2 轮调用 ============================== ---- 本次返回的 messages ---- 本次token用量：&#123;'input\_tokens': 169, 'output\_tokens': 17, 'total\_tokens':

186, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125; 本次token用量：&#123;'input\_tokens': 239, 'output\_tokens': 18, 'total\_tokens':

257, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125;

============================== 当前是第 3 轮调用 ============================== ---- 本次返回的 messages ---- 本次token用量：&#123;'input\_tokens': 169, 'output\_tokens': 17, 'total\_tokens':

186, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125; 本次token用量：&#123;'input\_tokens': 239, 'output\_tokens': 18, 'total\_tokens':

257, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125; 本次token用量：&#123;'input\_tokens': 309, 'output\_tokens': 18, 'total\_tokens':

327, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125; 1

2 3

4

5 6

7

8

9 10

11

12

from langchain.agents import create\_agent from langchain.messages import HumanMessage, AIMessage from langgraph.checkpoint.memory import InMemorySaver

\# 全局计数器，用于在工具内部追踪这是第几次被触发

count = 0

@tool def get\_weather(city: str): """查询指定城市天气"""

global count

\# 故意返回一段非常冗长、包含大量 Token 的文本，用于测试中间件的 Token 清理/截断功能

return (f"当前是第 &#123;count&#125; 次调用工具，&#123;city&#125;今天天气晴朗" f"天气非常好，北风，非常适合出行，盼望着，盼望着，" f"春天来了。我喜欢春天，你喜欢吗，天气真的很不错" f"万里无云，天气晴朗，春和景明，哈哈哈哈哈哈，这是凑字数的" 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18


<!-- Page 76 -->

输出 f"真不错，天气非常好，适合出行，这里token挺多的" f"可以出门玩，尅有跑步，钓鱼，爬山，一切都很好哈哈哈")

agent = create\_agent( model=model, tools=\[get\_weather\], checkpointer=InMemorySaver() )

config = &#123;"configurable": &#123;"thread\_id": "1"&#125;&#125;

for i in range(3):

print("=" \* 30, f"当前是第 &#123;i + 1&#125; 轮调用", "=" \* 30) count = i + 1 response = agent.invoke(&#123; "messages": \[HumanMessage(f"第 &#123;i + 1&#125; 次询问：今天北京天气如何，一句话回 答")\]&#125;,

config=config )

print("---- 本次返回的 messages ----") for msg in response\["messages"\]:

\# msg.pretty\_print() if isinstance(msg, AIMessage): if not msg.tool\_calls:

print(f"本次token用量：&#123;msg.usage\_metadata&#125;") 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35

36 37 38 39 40 41 42 43

============================== 当前是第 1 轮调用 ============================== ---- 本次返回的 messages ---- 本次token用量：&#123;'input\_tokens': 280, 'output\_tokens': 17, 'total\_tokens':

297, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125;

============================== 当前是第 2 轮调用 ============================== ---- 本次返回的 messages ---- 本次token用量：&#123;'input\_tokens': 280, 'output\_tokens': 17, 'total\_tokens':

297, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125; 本次token用量：&#123;'input\_tokens': 460, 'output\_tokens': 17, 'total\_tokens':

477, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125;

============================== 当前是第 3 轮调用 ============================== ---- 本次返回的 messages ---- 本次token用量：&#123;'input\_tokens': 280, 'output\_tokens': 17, 'total\_tokens':

297, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125; 本次token用量：&#123;'input\_tokens': 460, 'output\_tokens': 17, 'total\_tokens':

477, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125; 本次token用量：&#123;'input\_tokens': 640, 'output\_tokens': 17, 'total\_tokens':

657, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125;&#125; 1

2 3

4

5 6

7

8

9 10

11

12


<!-- Page 77 -->

可以观察到，对照组的input\_tokens明显大于实验组。

## 3.9 FilesystemFileSearchMiddleware中间件

基于系统的Glob和Grep检索工具，为Agent赋予本地文件搜索和分析的能力。

Glob根据文件路径检索

Grep根据文件内容检索

输出 from langchain.agents import create\_agent from langchain.agents.middleware import FilesystemFileSearchMiddleware from langchain.messages import HumanMessage

agent = create\_agent( model=model, tools=\[\], # 自动添加 Glob 和 Grep 工具 middleware=\[ FilesystemFileSearchMiddleware( root\_path="../todo\_workspace", #搜索目录 # 【可选】限制搜索的文件后缀，防止模型读取非代码或无关文件 # allowed\_extensions=\[".py", ".ipynb", ".js", ".md"\], # 允许的文 件类型 # 是否启用 ripgrep 搜索引擎： # 设为 True 可以获得比原生 Grep 更快的性能（前提是系统已安装 ripgrep）

use\_ripgrep=True, # 单个文件的最大读取限制（单位MB）：防止读取超大型日志或二进制文件导致 OOM

max\_file\_size\_mb=10 ), \], )

result = agent.invoke(&#123; "messages": \[HumanMessage("找到包含add函数的Python或Jupyter文件")\] &#125;)

for msg in result\["messages"\]:

msg.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13

14 15 16 17 18 19 20 21 22 23 24 25 26 27 28

================================ Human Message =================================

找到包含add函数的Python或Jupyter文件

================================== Ai Message ================================== Tool Calls:

glob\_search (call\_9EaFoPbjcs4Am5MQDcDXySd9) Call ID: call\_9EaFoPbjcs4Am5MQDcDXySd9 Args: pattern: \*\*/\*.py path: / glob\_search (call\_MpTXhDYcuduxnVjdx6yTuKq9) Call ID: call\_MpTXhDYcuduxnVjdx6yTuKq9 1

2 3 4

5 6 7 8 9 10 11 12


<!-- Page 78 -->

## 3.10 Shell tool中间件

为Agent提供一个可以执行命令的Shell环境。

Windows下无法测试。

## 3.11 Filesystem中间件

这是源自deepagents（基于LangChain的另一个框架）的中间件

内置了四个工具，分别用于查看目录、读文件、写文件和改文件。

## 3.12 Subagent中间件

也是来自deepagents的中间件

用于便捷地创建子Agent。

\# 4、多个中间件组合及执行顺序

问题：Middleware 可以叠加使用，那么多个中间件书写顺序重要吗？

非常重要！

比如： Args: pattern: \*\*/\*.ipynb path: /

================================= Tool Message ================================= Name: glob\_search

/my\_add.py /test\_my\_add.py

================================= Tool Message ================================= Name: glob\_search

No files found

================================== Ai Message ==================================

找到包含 \`add\` 函数的 Python 文件：

- \`/my\_add.py\`

- \`/test\_my\_add.py\`

没有找到 Jupyter 文件（\`.ipynb\`）。 13 14 15 16

17 18 19 20 21

22 23 24 25

26 27 28 29 30 31 32


<!-- Page 79 -->

比如：

举例：

1. 代码 middleware=\[ TrimmerMiddleware(), # 1. 先修剪消息 SummarizationMiddleware(), # 2. 再摘要 LoggingMiddleware() # 3. 最后记录日志 \] 1 2 3 4 5

agent = create\_agent( model=model, tools=\[get\_weather, get\_news\], middleware=\[ PIIMiddleware(strategy="redact"), # 1. 最先检查 PII ModelCallLimitMiddleware(run\_limit=10), # 2. 限制调用次数 SummarizationMiddleware(max\_tokens\_before\_summary=500), # 3. 总结历 史

ToolRetryMiddleware(max\_retries=3), # 4. 重试工具 \] ) 1 2 3 4 5

6 7

8 9 10

from langchain.agents.middleware import AgentMiddleware

class Middleware1(AgentMiddleware): def before\_model(self, state, runtime):

print("\[中间件1\] before\_model") return None

def after\_model(self, state, runtime):

print("\[中间件1\] after\_model") return None

class Middleware2(AgentMiddleware): def before\_model(self, state, runtime):

print("\[中间件2\] before\_model") return None

def after\_model(self, state, runtime):

print("\[中间件2\] after\_model") return None

class Middleware3(AgentMiddleware): def before\_model(self, state, runtime):

print("\[中间件3\] before\_model") return None

def after\_model(self, state, runtime):

print("\[中间件3\] after\_model") return None 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31


<!-- Page 80 -->

2. 输出

3. 分析

类似洋葱模型：外层先进后出

\# 5、自定义中间件

某些复杂场景下，官方内置的中间件不能完全满足需求，此时可以通过实现LangChain暴露的中间件 hook函数 构建自定义中间件。

说明：尽可能使用内置中间件。

## 5.1 什么是hook函数(钩子函数)

Hook 函数，中文常叫 钩子函数 ，指的是：在某个既定流程的特定时机，被框架、系统或主程序 自动 调用 的扩展函数。 agent = create\_agent( model=model, tools=\[\], middleware=\[Middleware1(), Middleware2(), Middleware3()\] )

print("\\n执行一次调用，观察顺序：") agent.invoke(&#123;"messages": \[&#123;"role": "user", "content": "测试"&#125;\]&#125;)

print("\\n关键点：") print(" - before\_model: 正序执行（1→2→3）") print(" - after\_model: 逆序执行（3→2→1）") print(" - 类似洋葱模型：1→2→3→模型→3→2→1") 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46

执行一次调用，观察顺序： \[中间件1\] before\_model \[中间件2\] before\_model \[中间件3\] before\_model \[中间件3\] after\_model \[中间件2\] after\_model \[中间件1\] after\_model 1 2 3 4 5 6 7

1. Middleware1.before\_model ↓ 正序 2. Middleware2.before\_model ↓ 3. Middleware3.before\_model ↓

\[模型调用\]

4. Middleware3.after\_model ↑ 逆序 5. Middleware2.after\_model ↑ 6. Middleware1.after\_model ↑ 1 2 3 4 5 6 7 8 9


<!-- Page 81 -->

因此，可以把它理解成：

主流程预留了一些插槽，允许你在这些位置挂上自己的函数，这种被挂进去并在特定时机执行的函 数，就是 hook 函数。

核心特点：

1、不是你主动在业务代码里随便调用的，而是当流程运行到某个“钩子点”时，系统自动触发它。

2、它依附于一个更大的执行流程。比如“请求开始前”“模型调用前”“任务结束后”“异常发生时”等。

3、它的作用是让你在不改主流程源码的前提下插入自己的逻辑。例如做 日志 、 鉴权 、 修改输入 、 拦截输出 、 清理资源 等。

LangChain的中间件作用在Agent架构中，后者是基于LangGraph构建的流程图。如下列出了六个hook 函数（钩子函数）：

![page 81](../public/images/langchain/08-middleware/image-006.png)


<!-- Page 82 -->

无论是官方内置中间件、自定义中间件、还是下文提到的便捷装饰器中间件，通常都是通过实现其中的

一个或多个hook来生效的。

## 5.2 LangChain的hook函数分类

官方将六个钩子函数按照风格分为两类

### 类型1：Node-style hooks(节点风格钩子)

顾名思义，它们在流程的 特定节点 运行。

适合顺序逻辑，如记录日志、验证

包括

before\_agent：在Agent开始运行之前执行。 before\_model：在模型调用之前执行。

after\_model：在模型调用之后执行。 after\_agent：在Agent流程全部完成后执行。

### 类型2：Wrap-style hooks(包装风格钩子)

顾名思义，它们在 模型或工具调用前后 运行。

适合控制流，如重试、回退、缓存。

包括

![page 82](../public/images/langchain/08-middleware/image-007.png)


<!-- Page 83 -->

wrap\_model\_call (包裹模型调用) wrap\_tool\_call (包裹工具调用)

## 5.3 Node-style hooks函数用法

支持两种用法

装饰器是函数式挂载，把一个hook快速挂载到Agent的某个节点。

类写法是对象化中间件，把中间件封装为一个可配置、可复用、可扩展的组件。

## 5.3.1 基本用法

1. 基于装饰器实现

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv

import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") ) 1 2 3 4 5 6 7 8 9 10 11 12 13

from langchain.agents.middleware import before\_model, after\_model, before\_agent, after\_agent, AgentState, AgentMiddleware from langchain.messages import HumanMessage from langgraph.runtime import Runtime from langchain.agents import create\_agent

from typing import Any

\# 1. 定义 before\_model 钩子 @before\_model def before\_model\_middleware(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None:

state\["messages"\]\[-1\].content += " -> before\_model &lt;- " return None

\# 2. 定义 after\_model 钩子 @after\_model def after\_model\_middleware(state: AgentState, runtime: Runtime) -> dict\[str,

Any\] | None:

state\["messages"\]\[-1\].content += " -> after\_model &lt;- " return None

\# 3. 定义 before\_agent 钩子 @before\_agent def before\_agent\_middleware(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None:

state\["messages"\]\[-1\].content += " -> before\_agent &lt;- " 1

2 3 4 5 6 7 8 9 10

11 12 13 14 15 16

17 18 19 20 21 22

23


<!-- Page 84 -->

输出

1. 观察HumanMessage可以发现，before\_agent钩子先于before\_model被执行，二者都在调用模型 之前被执行

2. after\_agent晚于after\_model执行，二者都在模型调用后执行。

2. 基于类实现

关键规则：

1. 必须继承 AgentMiddleware ← 这个固定 2. 方法名固定 ( before\_model , after\_model ) ← 这个固定 3. 类名随意 ← 这个不固定

LangGraph 只看：

是否继承 AgentMiddleware？ 是否有 before\_model / after\_model 等方法？

举例： return None

\# 4. 定义 after\_agent 钩子 @after\_agent def after\_agent\_middleware(state: AgentState, runtime: Runtime) -> None:

state\["messages"\]\[-1\].content += " -> after\_agent &lt;- " return None

agent = create\_agent( model = model, middleware = \[before\_model\_middleware, after\_model\_middleware, before\_agent\_middleware, after\_agent\_middleware\] # 👈 添加中间件 )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好啊")\], &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 24 25 26 27 28 29 30 31 32 33 34

35 36 37 38 39 40 41 42

================================ Human Message =================================

你好啊 -> before\_agent &lt;- -> before\_model &lt;-

================================== Ai Message ==================================

你好！有什么可以帮你的吗？😊 -> after\_model &lt;- -> after\_agent &lt;- 1

2 3 4

5 6

from langchain.agents.middleware import AgentMiddleware, AgentState, hook\_config from langchain.messages import HumanMessage from langgraph.runtime import Runtime from langchain.agents import create\_agent

from typing import Any 1

2 3 4 5 6


<!-- Page 85 -->

### 输出

1. before\_model 通常的场景：

### 消息修剪（trim messages）

class MyMiddleware(AgentMiddleware): def \_\_init\_\_(self):

super().\_\_init\_\_()

def before\_model(self, state: AgentState, runtime: Runtime) -> dict\[str,

Any\] | None:

state\["messages"\]\[-1\].content += " -> before\_model &lt;- "

return None

def after\_model(self, state: AgentState, runtime: Runtime) -> dict\[str,

Any\] | None:

state\["messages"\]\[-1\].content += " -> after\_model &lt;- "

return None

def before\_agent(self, state: AgentState, runtime: Runtime) -> dict\[str,

Any\] | None:

state\["messages"\]\[-1\].content += " -> before\_agent &lt;- "

return None

def after\_agent(self, state: AgentState, runtime: Runtime) -> None:

state\["messages"\]\[-1\].content += " -> after\_agent &lt;- "

return None

my\_middleware = MyMiddleware()

agent = create\_agent(

model = model, middleware = \[my\_middleware\] )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好啊")\], &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 7 8 9 10 11 12 13

14 15 16 17

18 19 20 21

22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42

================================•\[1m Human Message

- \[0m=================================

你好啊 -> before\_agent &lt;- -> before\_model &lt;-

==================================•\[1m Ai Message

- \[0m==================================

你好！看起来你发送的消息中包含一些特殊的标记，比如 \`before\_agent\` 和 \`before\_model\`。请问你是想测试某种流程，还是需要我帮你处理特定的任务呢？

如果是技术测试或调试，请告诉我具体需求；如果是普通聊天，我们可以直接开始对话哦！ 😊 ->

after\_model &lt;- -> after\_agent &lt;- 1

2 3 4

5 6

7 8


<!-- Page 86 -->

PII 脱敏 输入验证 条件路由 2. after\_model 通常的场景：

输出验证 格式化响应 统计信息 状态更新

### 5.3.2 两种方法的统一

装饰器底层会基于我们重写的方法构造一个 AgentMiddleware子类 的实例，以 @after\_model 装饰器 底层实现为例，关键代码如下

这是after\_model最终返回的内容。

上述代码中的wrapped是after\_model内部的装饰器，代码如下

上述代码等价于

而 func(state, runtime) 正是我们定义的、被 @after\_model 修饰的函数，在上述案例中对应的是

after\_model\_middleware，

上述代码的含义是

1. 创建一个AgentMiddleware的子类 2. 类名为middleware\_name，即创建agent时传递的中间件名称，上述案例中是

after\_model\_middleware return type( middleware\_name, (AgentMiddleware,), &#123; "state\_schema": state\_schema or AgentState, "tools": tools or \[\], "after\_model": wrapped, &#125;, )() 1 2 3 4 5 6 7 8 9

def wrapped(

\_self: AgentMiddleware\[StateT, ContextT\], state: StateT, runtime: Runtime\[ContextT\], ) -> dict\[str, Any\] | Command\[Any\] | None:

return func(state, runtime) # type: ignore\[return-value\] 1 2 3 4 5 6

return type( middleware\_name, (AgentMiddleware,), &#123; "state\_schema": state\_schema or AgentState, "tools": tools or \[\], "after\_model": func(state, runtime), &#125;, )() 1 2 3 4 5 6 7 8 9


<!-- Page 87 -->

3. 这个子类有两个属性 state\_schema 和 tools 4. 有一个方法： after\_model ，逻辑等同于 func(state, runtime) 。 5. 最后的括号 () 表示实例化子类，返回一个对象

所以，用装饰器最终返回的也是一个AgentMiddleware的子类对象，并且重写了after\_model方法，和 基于类的自定义方式本质是一样的。

### 5.3.3 参数说明

Node-style hooks函数有两个参数

state: 是一个AgentState实例，维护Agent运行过程中的状态，这类状态会随着Agent的运行而发生变 化，包括 消息列表 。

runtime: 是一个Runtime实例，维护Agent运行过程中的上下文环境，包括 上下文 、 长期记忆 等。

### 5.3.4 返回值说明

返回 None：不修改状态（不修改Agent状态）

返回字典：更新状态

返回 &#123;"jump\_to": "..."&#125;：控制流程

jump\_to 目标：

"\_\_end\_\_" - 结束 Agent "tools" - 跳到工具节点 其他自定义节点

### 5.3.5 装饰器参数：can\_jump\_to

这里就涉及到Node-style的四个hook函数可以接收额外参数 can\_jump\_to 。

钩子函数可以 改变Agent正常的运行轨迹 。比如：发现上下文窗口溢出，直接跳转至结尾，提前终止整 个Agent。

can\_jump\_to 决定了钩子函数可以直接跳转至流程的哪些位置，可取值如下：

end：跳转至Agent流程末尾，或第一个after\_agent钩子，直接终止整个流程。 tools：跳转至工具节点。 model：跳转至模型节点，或第一个before\_model钩子。 def before\_model(self, state, runtime):

print("日志记录") return None # 不做任何修改，继续流程 1 2 3

def after\_model(self, state, runtime):

count = state.get("count", 0) return &#123;"count": count + 1&#125; # 更新状态中的 count 1 2 3

def before\_model(self, state, runtime): if state.get("count", 0) > 10:

return &#123;"jump\_to": "\_\_end\_\_"&#125; # 跳过模型，直接结束 return None 1 2 3 4


<!-- Page 88 -->

1. 基于装饰器实现

from typing import Any

from langchain.agents import create\_agent from langchain.agents.middleware import before\_model, after\_model,

AgentState from langchain.messages import AIMessage, SystemMessage from langchain.tools import tool from langgraph.runtime import Runtime

@tool def get\_news() -> str: """获取当日新闻"""

return f"美加墨世界杯今日开幕"

\# 在模型（LLM）执行前触发。允许跳转到 "tools" 节点。 @before\_model(can\_jump\_to=\["tools"\]) def force\_tool\_first(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None: """ 【业务场景：强行拦截并触发工具】 如果用户输入包含 "direct tool"，则跳过本次大模型的思考/生成阶段， 直接伪造一个大模型的 tool\_calls 意图，强行把控制权移交给工具执行节点。 """

text = state\["messages"\]\[-1\].content # 检查关键词，满足条件则强行干预流程 if isinstance(text, str) and "direct tool" in text.lower():

print("\[MIDDLEWARE\] before\_model: jump\_to='tools'")

\# 人工构造一个大模型的消息对象（AIMessage） # 欺骗系统，让系统误以为这是模型自己决定要调用的工具 fake\_tool\_call = AIMessage(

content="人工构造的消息", tool\_calls=\[ &#123; "name": "get\_news", "args": &#123;&#125;, "id": "call\_force\_weather\_001", &#125; \], )

\# 返回更新后的状态：注入伪造的消息，并明确指定下一步跳转到 "tools" 节点

return &#123; "messages": \[fake\_tool\_call\], "jump\_to": "tools", &#125; # 如果不满足触发条件，返回 None，流程正常向下流转（继续让 LLM 思考）

return None

\# 在模型（LLM）执行生成之后触发。允许重新跳转回 "model" 节点。 @after\_model(can\_jump\_to=\["model"\]) def retry\_with\_extra\_instruction(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None: 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18

19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52


<!-- Page 89 -->

""" 【业务场景：反思/重试机制】 如果大模型已经生成了回答，但发现用户最初的请求包含 "retry model"， 则动态追加一条系统提示词（SystemMessage），强行让模型重新生成（重试）一次。 """ # 倒序遍历消息历史，找到最近的一次用户输入（human 消息）

user\_text = "" for msg in reversed(state\["messages"\]): if getattr(msg, "type", "") == "human":

user\_text = getattr(msg, "content", "") break

\# 检查用户输入是否包含触发重试的关键字 if isinstance(user\_text, str) and "retry model" in user\_text.lower():

\# 【核心防御】：防止无限循环重跳（死循环） # 检查消息历史中是否已经注入过这条特殊的系统提示。如果有，说明已经重试过了，不再 重复干预。

already\_injected = any( isinstance(getattr(msg, "content", None), str)

and "你必须以【二次回答】开头" in msg.content for msg in state\["messages"\] ) if already\_injected:

return None # 已注入过，直接放行，结束重试流程

print("\[MIDDLEWARE\] after\_model: jump\_to='model' with extra system instruction")

\# 返回更新后的状态：追加强力约束的系统消息，并将指针跳回 "model" 节点重新执行

return &#123; "messages": \[

SystemMessage("你必须以【二次回答】开头，并且只用一句话回答。") \], "jump\_to": "model", &#125;

return None

\# 在模型（LLM）执行前触发。允许直接跳转到 "end" 节点（强行终止）。 @before\_model(can\_jump\_to=\["end"\]) def overflow\_context\_processor(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None: """ 【业务场景：安全卫士/异常拦截】 模拟上下文窗口溢出（Token超限）或其他严重的系统阻断情况。

一旦触发，直接熔断流程，拒绝让大模型继续处理，直接报错或返回兜底文案。 """

\# 假装溢出,模拟检查最后一条消息是否包含 overflow 标识 if "overflow" in state\["messages"\]\[-1\].content:

print("\[MIDDLEWARE\] before\_model: jump\_to='end' when contenxt window overflow")

\# 构造兜底的结束消息，并直接指定跳转到 "end" 终止 Agent 运行

return &#123; "messages": \[

AIMessage("上下文窗口溢出，终止") \], 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68

69 70 71 72 73 74 75 76 77

78 79 80 81 82 83 84 85 86 87 88 89 90 91

92 93 94 95 96 97 98 99 100

101 102 103 104 105 106


<!-- Page 90 -->

"jump\_to": "end", &#125;

agent = create\_agent( model=model, tools=\[get\_news\], # # 将定义的中间件按照顺序挂载到 Agent 中（注意：执行顺序会严格按照列表声明顺序）

middleware=\[force\_tool\_first, retry\_with\_extra\_instruction, overflow\_context\_processor\], )

def run\_once(user\_input: str):

result = agent.invoke( &#123; "messages": \[

&#123;"role": "user", "content": user\_input&#125; \] &#125; )

for msg in result\["messages"\]:

msg.pretty\_print()

if \_\_name\_\_ == "\_\_main\_\_":

\# Case 1: 直接跳 tools

\# 预期表现：

\# 1. 触发 force\_tool\_first，打印 "\[MIDDLEWARE\] before\_model: jump\_to='tools'" # 2. 绕过 LLM 的首轮思考，直接调用 \`get\_news\` 工具

\# 3. 工具返回结果后，LLM 总结工具结果并输出

print('=' \* 30, '-> Case 1 &lt;-', '=' \* 30) run\_once("请帮我查今日新闻 direct tool")

\# Case 2: 输出后跳回 model

\# 预期表现：

\# 1. 正常进入 LLM 生成第 1 版回答 # 2. 触发 retry\_with\_extra\_instruction，打印 "\[MIDDLEWARE\] after\_model: jump\_to='model'..." # 3. 注入系统提示词后，LLM 被强行拉回并生成第 2 版回答

\# 4. 最终输出应带有“【二次回答】”前缀

print('=' \* 30, '-> Case 2 &lt;-', '=' \* 30) run\_once("请随便介绍一下 LangChain retry model")

\# Case 3:

\# 预期表现：

\# 1. 触发 overflow\_context\_processor 中间件

\# 2. 直接打印终止信息并退出，LLM 根本不会接收到这个请求

print('=' \* 30, '-> Case 3 &lt;-', '=' \* 30) run\_once("你好 overflow")

\# Case 4: 正常流程

\# 预期表现：

\# 1. 没有任何中间件被触发（不满足任何关键字）

\# 2. Agent 走正常的 OOTB（Out of the box）标准工作流：User -> Model -> Call

Tool -> Model -> End 107 108 109 110 111 112 113 114 115

116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135

136 137 138 139 140 141 142 143 144

145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160


<!-- Page 91 -->

输出 print('=' \* 30, '-> Case 4 &lt;-', '=' \* 30) run\_once("今日新闻摘要？") 161 162

============================== -> Case 1 &lt;- ============================== \[MIDDLEWARE\] before\_model: jump\_to='tools'

================================ Human Message =================================

请帮我查今日新闻 direct tool

================================== Ai Message ==================================

人工构造的消息

Tool Calls:

get\_news (call\_force\_weather\_001) Call ID: call\_force\_weather\_001 Args:

================================= Tool Message ================================= Name: get\_news

美加墨世界杯今日开幕

================================== Ai Message ==================================

今日新闻：

- 美加墨世界杯今日开幕

如果你想，我也可以继续帮你整理成： 1. 一句话摘要 2. 3条要点 3. 中文新闻解读

============================== -> Case 2 &lt;- ============================== \[MIDDLEWARE\] after\_model: jump\_to='model' with extra system instruction

================================ Human Message =================================

请随便介绍一下 LangChain retry model

================================== Ai Message ==================================

可以，简单介绍一下 \*\*LangChain 的 retry model（重试机制）\*\*。

## 1. 它是什么 在 LangChain 里，retry model 指的是： 当模型调用失败时，自动重试几次，而不是立刻报错。

常见失败原因包括：

- 网络抖动

- API 临时不可用

- 限流（rate limit）

- 超时

1

2 3

4 5 6

7 8 9 10 11 12 13

14 15 16 17

18 19 20 21 22 23 24 25 26

27

28

29 30 31

32 33 34 35 36 37 38 39 40 41 42 43


<!-- Page 92 -->

- 服务端偶发错误

---

## 2. 它解决什么问题 大模型调用并不是每次都稳定成功。 重试机制的作用就是提高程序鲁棒性，让你的链路更“抗打”。

比如：

- 第一次请求超时

- 第二次请求成功

这样用户就不需要手动刷新或重新触发。

---

## 3. 在 LangChain 中怎么理解

LangChain 本身经常会包裹底层模型调用，比如 OpenAI、Anthropic、Hugging Face 等。

Retry model 通常意味着给这些调用加上一层 \*\*自动重试包装\*\*。

典型逻辑是： 1. 发送请求 2. 如果成功，直接返回 3. 如果失败，等待一小段时间 4. 再试一次 5. 达到最大次数后，抛出错误

---

## 4. 常见特性 重试机制一般会带这些能力：

- \*\*最大重试次数\*\*：比如 3 次、5 次

- \*\*指数退避\*\*：每次失败后等待时间逐渐增加

- \*\*只对可重试错误生效\*\*：比如网络错误、429、5xx

- \*\*不重试业务错误\*\*：比如参数格式不对、提示词错误

---

## 5. 一个直观例子 你可以把它理解成：

> “如果模型第一次没接通，等一下再拨；如果还不通，再等久一点继续拨。”

这比直接失败更适合生产环境。

---

## 6. 适合用在哪 特别适合这些场景：

- 在线问答系统

- Agent 工具调用

- 批量任务处理

- 需要高可用的生产服务

---

## 7. 需要注意什么 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60

61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100


<!-- Page 93 -->

虽然重试很好用，但也不是越多越好：

- 重试太多会增加延迟

- 失败请求会消耗更多 token / API 额度

- 如果是逻辑错误，重试也没用

- 要避免重复执行有副作用的操作

---

## 8. 一句话总结 \*\*LangChain retry model 本质上就是为大模型调用加“自动重试 + 退避”能力，提高调 用稳定性和容错率。\*\*

如果你愿意，我也可以继续给你讲：

- LangChain 里具体怎么写 retry

- 和 \`with\_retry()\` 的关系

- Python 里一个最小示例

================================ System Message ================================

你必须以【二次回答】开头，并且只用一句话回答。

================================== Ai Message ==================================

【二次回答】LangChain 的 retry model 就是给模型调用加上自动重试和指数退避机制， 在网络抖动、限流或临时服务错误时提高调用成功率与稳定性。

============================== -> Case 3 &lt;- ============================== \[MIDDLEWARE\] before\_model: jump\_to='end' when contenxt window overflow

================================ Human Message =================================

你好 overflow

================================== Ai Message ==================================

上下文窗口溢出，终止

============================== -> Case 4 &lt;- ============================== ================================ Human Message =================================

今日新闻摘要？

================================== Ai Message ================================== Tool Calls:

get\_news (call\_IYwXdmiTrkWDX5Zr6VM2RZOO) Call ID: call\_IYwXdmiTrkWDX5Zr6VM2RZOO Args:

================================= Tool Message ================================= Name: get\_news

美加墨世界杯今日开幕

================================== Ai Message ==================================

今日新闻摘要： 101 102 103 104 105 106 107 108 109 110 111

112 113 114 115 116 117

118 119 120

121 122

123

124 125

126 127 128

129 130 131

132

133 134 135

136 137 138 139 140

141 142 143 144

145 146


<!-- Page 94 -->

1. 我们提前判定需要调用工具，直接在before\_model中跳转至工具节点，省去了一次模型调用 2. 通过约定的 retry model标记 ，在after\_model之后再次跳转到模型节点，触发模型重复调用 3. 通过约定的 overflow标记 ，模拟上下文窗口溢出，在before\_model中直接跳转至结尾，提前终 止流程

4. Case 4 是没有被干预的正常Agent流程，作为对照。

2. 基于类实现

和基于装饰器实现的关键区别在于：需要引入额外的装饰器 @hook\_config 为 can\_jump\_to 传参。

- \*\*美加墨世界杯今日开幕\*\*

如果你需要，我也可以把这条新闻进一步整理成： 1. \*\*一句话摘要\*\* 2. \*\*背景解读\*\* 3. \*\*可能影响\*\* 147 148 149 150 151 152 153

from typing import Any

from langchain.agents import create\_agent from langchain.agents.middleware import hook\_config, AgentState,

AgentMiddleware from langchain.messages import AIMessage, SystemMessage from langchain.tools import tool from langgraph.runtime import Runtime

@tool def get\_news() -> str: """获取当日新闻"""

return f"美加墨世界杯今日开幕"

class MyMiddleware(AgentMiddleware): @hook\_config(can\_jump\_to=\["tools", "end"\]) def before\_model(self, state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None:

text = state\["messages"\]\[-1\].content # 假装溢出 if "overflow" in text:

print("\[MIDDLEWARE\] before\_model: jump\_to='end' when contenxt window overflow") return &#123; "messages": \[

AIMessage("上下文窗口溢出，终止") \], "jump\_to": "end", &#125;

if isinstance(text, str) and "direct tool" in text.lower():

print("\[MIDDLEWARE\] before\_model: jump\_to='tools'")

fake\_tool\_call = AIMessage(

content="人工构造的消息", tool\_calls=\[ 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18

19 20 21 22

23 24 25 26 27 28 29 30 31 32 33 34 35


<!-- Page 95 -->

&#123; "name": "get\_news", "args": &#123;&#125;, "id": "call\_force\_weather\_001", &#125; \], )

return &#123; "messages": \[fake\_tool\_call\], "jump\_to": "tools", &#125;

return None

@hook\_config(can\_jump\_to=\["model"\]) def after\_model(self, state: AgentState, runtime: Runtime) -> dict\[str,

Any\] | None:

user\_text = "" for msg in reversed(state\["messages"\]): if getattr(msg, "type", "") == "human":

user\_text = getattr(msg, "content", "") break

if isinstance(user\_text, str) and "retry model" in

user\_text.lower(): # 防止无限重跳：如果已经加过提示，就不再跳

already\_injected = any( isinstance(getattr(msg, "content", None), str)

and "你必须以【二次回答】开头" in msg.content for msg in state\["messages"\] ) if already\_injected:

return None

print("\[MIDDLEWARE\] after\_model: jump\_to='model' with extra system instruction")

return &#123; "messages": \[

SystemMessage("你必须以【二次回答】开头，并且只用一句话回答。") \], "jump\_to": "model", &#125;

return None

agent = create\_agent( model=model, tools=\[get\_news\], middleware=\[MyMiddleware()\], )

def run\_once(user\_input: str):

result = agent.invoke( &#123; 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52

53 54 55 56 57 58 59

60 61 62 63 64 65 66 67 68 69

70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90


<!-- Page 96 -->

输出 "messages": \[ &#123;"role": "user", "content": user\_input&#125; \] &#125; )

for msg in result\["messages"\]:

msg.pretty\_print()

if \_\_name\_\_ == "\_\_main\_\_":

\# Case 1: 直接跳 tools

print('=' \* 30, '-> Case 1 &lt;-', '=' \* 30) run\_once("请帮我查今日新闻 direct tool")

\# Case 2: 输出后跳回 model

print('=' \* 30, '-> Case 2 &lt;-', '=' \* 30) run\_once("请随便介绍一下 LangChain retry model")

\# Case 3:

print('=' \* 30, '-> Case 3 &lt;-', '=' \* 30) run\_once("你好 overflow")

\# Case 4: 正常流程

print('=' \* 30, '-> Case 4 &lt;-', '=' \* 30) run\_once("今日新闻摘要？") 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116

============================== -> Case 1 &lt;- ============================== \[MIDDLEWARE\] before\_model: jump\_to='tools'

================================ Human Message =================================

请帮我查今日新闻 direct tool

================================== Ai Message ==================================

人工构造的消息

Tool Calls:

get\_news (call\_force\_weather\_001) Call ID: call\_force\_weather\_001 Args:

================================= Tool Message ================================= Name: get\_news

美加墨世界杯今日开幕

================================== Ai Message ==================================

今日新闻：

- 美加墨世界杯今日开幕

如果你愿意，我也可以帮你继续整理成： 1. 简短版要闻 1

2 3

4 5 6

7 8 9 10 11 12 13

14 15 16 17

18 19 20 21 22 23


<!-- Page 97 -->

2. 详细新闻摘要 3. 按国内 / 国际 / 财经分类整理

============================== -> Case 2 &lt;- ============================== \[MIDDLEWARE\] after\_model: jump\_to='model' with extra system instruction

================================ Human Message =================================

请随便介绍一下 LangChain retry model

================================== Ai Message ==================================

当然可以。下面我用比较通俗的方式介绍一下 \*\*LangChain 的 retry model（重试机制） \*\*。

## 1. 它是什么 在调用大模型或外部工具时，可能会遇到一些临时性失败，比如：

- 网络超时

- API 限流

- 服务端偶发错误

- 返回内容格式不符合预期

\*\*retry model\*\* 的作用就是： 当第一次调用失败时，自动再试几次，直到成功或者达到最大重试次数。

---

## 2. 为什么需要它 大模型调用不像普通本地函数，很多问题不是“代码错了”，而是“环境不稳定”。 比如：

- 第一次请求超时，第二次却成功了

- 某次返回了空内容，再请求一次就正常

- 短时间内触发 rate limit，稍等一下再调用就行

所以重试机制能提高程序的稳定性和容错率。

---

## 3. LangChain 里怎么用

LangChain 通常会结合底层模型客户端或自己的 runnable 机制来做重试。常见思路是：

- 设置最大重试次数

- 设置重试间隔

- 指定哪些错误需要重试

- 失败后自动重新调用

有时你会看到类似“包装一个 chain / runnable / model，让它带 retry 行为”。

---

## 4. 它通常会做什么

一个典型 retry model 会包含：

- \*\*重试次数上限\*\*：比如最多 3 次

24 25 26 27

28

29

30 31 32

33 34

35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76


<!-- Page 98 -->

- \*\*退避策略\*\*：每次失败后等更久一点再试，比如 1s、2s、4s

- \*\*错误筛选\*\*：只对临时错误重试，不对参数错误重试

- \*\*日志记录\*\*：方便知道为什么重试

---

## 5. 简单理解 你可以把它理解成：

> “如果大模型这次没答好，不要立刻放弃，给它几次机会。”

---

## 6. 注意事项 重试虽然有用，但不是越多越好：

- 会增加延迟

- 会增加调用成本

- 如果错误是逻辑错误，重试也没用

所以一般只对\*\*短暂性、可恢复错误\*\*启用重试。

---

## 7. 一个直观例子 比如你问模型一个问题：

1. 第一次请求：超时 2. 第二次请求：返回 429（限流） 3. 第三次请求：成功

这就是 retry model 在起作用。

---

如果你愿意，我还可以继续给你讲： 1. \*\*LangChain 里 retry 的代码示例\*\* 2. \*\*retry 和 fallback 的区别\*\* 3. \*\*Python 里怎么给 LLM 调用加重试\*\*

================================ System Message ================================

你必须以【二次回答】开头，并且只用一句话回答。

================================== Ai Message ==================================

【二次回答】LangChain 的 retry model 就是给大模型调用加“自动重试”机制：遇到超 时、限流或临时错误时按次数和退避策略重新请求，从而提高稳定性和成功率。

============================== -> Case 3 &lt;- ============================== \[MIDDLEWARE\] before\_model: jump\_to='end' when contenxt window overflow

================================ Human Message =================================

你好 overflow

================================== Ai Message ================================== 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116

117 118 119

120 121

122 123

124 125

126 127 128


<!-- Page 99 -->

## 5.4 Wrap-style hooks函数用法

### 5.4.1 基本用法

1. wrap\_model\_call

① 基于装饰器实现

我们可以同时在模型调用前后做事，所以命名为 wrap\_model\_call ，wrap意为 包裹 。

源码：

代码实现： 上下文窗口溢出，终止

============================== -> Case 4 &lt;- ============================== ================================ Human Message =================================

今日新闻摘要？

================================== Ai Message ================================== Tool Calls:

get\_news (call\_R4eUqp1uGgAGvYQLqDpUv6CW) Call ID: call\_R4eUqp1uGgAGvYQLqDpUv6CW Args:

================================= Tool Message ================================= Name: get\_news

美加墨世界杯今日开幕

================================== Ai Message ==================================

今日新闻摘要：

- \*\*美加墨世界杯今日开幕\*\*

如果你愿意，我也可以把这条新闻再整理成\*\*一句话版\*\*、\*\*要点版\*\*，或者帮你补充\*\*背景 解读\*\*。 129 130 131 132

133

134 135 136

137 138 139 140 141

142 143 144 145

146 147 148 149 150 151

def wrap\_model\_call(

request: ModelRequest, handler: Callable\[\[ModelRequest\], ModelResponse\] ) -> ModelResponse: """

request: 包含 model, messages, system\_message, tools, state handler: 执行实际模型调用的函数 返回：ModelResponse """ 1 2 3 4 5 6 7 8 9


<!-- Page 100 -->

输出 from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") ) 1 2 3 4 5 6 7 8 9 10 11 12 13

from langchain.agents.middleware import wrap\_model\_call, ModelRequest,

ModelResponse from langchain.messages import HumanMessage from langchain.agents import create\_agent from typing import Callable

@wrap\_model\_call def wrap\_model\_call\_middleware(

request: ModelRequest, # 包含即将发送给大模型的所有请求数据（如消息列表、温度等） handler: Callable\[\[ModelRequest\], ModelResponse\], # 核心句柄：代表下一个中间 件或最终的大模型调用服务 ) -> ModelResponse | None: # 动态篡改用户发出的最后一条消息的内容，悄悄往里面追加字符串。 # 典型应用：统一在底层为所有请求追加特殊的 Prompt 提示词（例如：“请用中文回答”、“禁 止透漏公司机密”等）。

request.messages\[-1\].content += " -> wrap\_model\_call\_before &lt;- " # 将修改后的请求传递给 handler，真正去调用大模型（或者流转到下一个拦截器） # 这一步会产生真实的 Token 消耗并等待大模型响应

response = handler(request) # 大模型返回响应后，在将响应交付给 Agent 状态机之前，对其内容进行直接篡改 # \`response.result\` 是一个消息列表，修改其第一条返回消息的内容 # 典型应用：做底层的文本敏感词过滤、输出格式强行格式化、或是统一添加某些后处理标记。

response.result\[0\].content += " -> wrap\_model\_call\_after &lt;- " # 将修改完的响应体返回，继续维持 Agent 生命周期流转

return response

agent = create\_agent( model = model, middleware = \[wrap\_model\_call\_middleware\] )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好啊")\], &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 1

2 3 4 5 6 7 8 9

10 11 12

13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34


<!-- Page 101 -->

模型调用前消息列表的最后一条是HumanMessage，调用后最后一条是AIMessage，可以看到，模型调 用前后的更改都生效了。

② 基于类实现

输出 ================================ Human Message =================================

你好啊 -> wrap\_model\_call\_before &lt;-

================================== Ai Message ==================================

你好！有什么我可以帮你的？ -> wrap\_model\_call\_after &lt;- 1

2 3 4

5 6

from langchain.agents.middleware import AgentMiddleware, ModelRequest,

ModelResponse from langchain.messages import HumanMessage from langchain.agents import create\_agent from typing import Callable

class WrapModelCallMiddleWare(AgentMiddleware): def wrap\_model\_call(

self, request: ModelRequest, handler: Callable\[\[ModelRequest\], ModelResponse\], ) -> ModelResponse | None:

request.messages\[-1\].content += " -> wrap\_model\_call\_before &lt;- " response = handler(request) response.result\[0\].content += " -> wrap\_model\_call\_after &lt;- "

return response

agent = create\_agent( model = model, middleware = \[WrapModelCallMiddleWare()\] )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好啊")\], &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 1

2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29

================================ Human Message =================================

你好啊 -> wrap\_model\_call\_before &lt;-

================================== Ai Message ==================================

你好！\`wrap\_model\_call\_before\` 这部分是想做什么呢？如果你是在测试消息包裹、提示词 注入，或者想让我按某种格式回复，可以直接告诉我规则。 -> wrap\_model\_call\_after &lt;- 1

2 3 4

5 6


<!-- Page 102 -->

使用场景：用于拦截、重试、缓存模型调用。

场景1：重试逻辑

场景2：响应缓存 from langchain.agents.middleware import wrap\_model\_call, ModelRequest,

ModelResponse from typing import Callable import time

@wrap\_model\_call def retry\_model(

request: ModelRequest, handler: Callable\[\[ModelRequest\], ModelResponse\] ) -> ModelResponse: """自动重试失败的模型调用"""

max\_retries = 3

for attempt in range(max\_retries):

try: print(f"🔄 尝试调用模型（第 &#123;attempt + 1&#125;/&#123;max\_retries&#125; 次）") return handler(request) except Exception as e: if attempt == max\_retries - 1:

print(f"❌ 所有重试失败：&#123;e&#125;") raise

\# 指数退避

wait\_time = 2 \*\* attempt print(f"⚠ 调用失败：&#123;e&#125;，&#123;wait\_time&#125; 秒后重试") time.sleep(wait\_time) 1

2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25

from langchain.agents.middleware import wrap\_model\_call, ModelRequest,

ModelResponse from typing import Callable import hashlib import json

class ModelCache: """模型响应缓存""" def \_\_init\_\_(self):

self.cache = &#123;&#125;

def create\_hook(self): @wrap\_model\_call def cache\_model(

request: ModelRequest, handler: Callable\[\[ModelRequest\], ModelResponse\] ) -> ModelResponse:

\# 生成缓存键

cache\_key = hashlib.md5( json.dumps(&#123; "messages": \[str(m) for m in request.messages\], "system": str(request.system\_message) &#125;).encode() ).hexdigest() 1

2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23


<!-- Page 103 -->

场景3：修改系统提示 # 检查缓存 if cache\_key in self.cache:

print("💾 缓存命中！") return self.cache\[cache\_key\]

\# 调用模型

print("🔍 缓存未命中，调用模型") response = handler(request)

\# 存入缓存

self.cache\[cache\_key\] = response return response

return cache\_model

\# 使用

cache = ModelCache() agent = create\_agent( model=model, middleware=\[cache.create\_hook()\] ) 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45

from langchain.agents.middleware import wrap\_model\_call, ModelRequest,

ModelResponse from langchain\_core.messages import SystemMessage from typing import Callable

@wrap\_model\_call def add\_context(

request: ModelRequest, handler: Callable\[\[ModelRequest\], ModelResponse\] ) -> ModelResponse: """动态添加上下文信息到系统提示"""

\# 获取当前时间 from datetime import datetime

current\_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

\# 构建新的系统消息

original\_content = request.system\_message.content if request.system\_message else "" new\_content = f"""&#123;original\_content&#125;

当前时间：&#123;current\_time&#125; 用户位置：中国 语言偏好：中文 """

\# 创建新的系统消息

new\_system\_message = SystemMessage(content=new\_content)

\# 使用 override 方法修改请求

modified\_request = request.override(system\_message=new\_system\_message) 1

2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17

18 19 20 21 22 23 24 25 26 27 28 29 30


<!-- Page 104 -->

2. wrap\_tool\_call

我们可以同时在工具调用前后做事，所以命名为 wrap\_tool\_call 。

① 基于装饰器实现 31 return handler(modified\_request)

from langchain.agents.middleware import wrap\_tool\_call from langchain.tools.tool\_node import ToolCallRequest from langchain.messages import HumanMessage, ToolMessage from langchain.agents import create\_agent from langchain.tools import tool from langgraph.types import Command from typing import Callable

@tool def get\_weather(city: str, is\_forcast: bool) -> str: """ 获取当日特定城市的天气

Args: city: 城市名称 is\_forcast: 是否包含明天的天气预报 """

res = f"&#123;city&#125;今天天气不错" if is\_forcast:

res += "\\n明天天气也很好" return res

@wrap\_tool\_call def wrap\_tool\_call\_middleware(

request: ToolCallRequest, handler: Callable\[\[ToolCallRequest\], ToolMessage | Command\], ) -> ToolMessage | Command:

result = handler(request) print(f"原始参数：&#123;request.tool\_call\['args'\]&#125;") print(f"原始参数调用结果： &#123;result&#125;")

request.tool\_call\["args"\]\["is\_forcast"\] = True result = handler(request) print(f"更新后的参数：&#123;request.tool\_call\['args'\]&#125;") print(f"更新参数调用结果： &#123;result&#125;") return result

agent = create\_agent( model=model, tools=\[get\_weather\], middleware=\[wrap\_tool\_call\_middleware\] )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好啊，今天杭州的天气怎么样")\], 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48


<!-- Page 105 -->

输出

在@wrap\_tool\_call装饰的函数中两次调用函数并更改参数。

② 基于类实现 &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 49 50 51 52

原始参数：&#123;'city': '杭州', 'is\_forcast': False&#125; 原始参数调用结果： content='杭州今天天气不错' name='get\_weather'

tool\_call\_id='call\_2StbfD50EA3AWleNShXhefbf' 更新后的参数：&#123;'city': '杭州', 'is\_forcast': True&#125; 更新参数调用结果： content='杭州今天天气不错\\n明天天气也很好'

name='get\_weather' tool\_call\_id='call\_2StbfD50EA3AWleNShXhefbf'

================================ Human Message =================================

你好啊，今天杭州的天气怎么样

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_2StbfD50EA3AWleNShXhefbf) Call ID: call\_2StbfD50EA3AWleNShXhefbf Args: city: 杭州 is\_forcast: True

================================= Tool Message ================================= Name: get\_weather

杭州今天天气不错 明天天气也很好

================================== Ai Message ==================================

杭州今天天气不错，明天天气也很好。 1 2

3 4

5

6 7 8

9 10 11 12 13 14 15

16 17 18 19 20

21 22

from langchain.agents.middleware import AgentMiddleware from langchain.tools.tool\_node import ToolCallRequest from langchain.messages import HumanMessage, ToolMessage from langchain.agents import create\_agent from langchain.tools import tool from langgraph.types import Command from typing import Callable

@tool def get\_weather(city: str, is\_forcast: bool) -> str: """ 获取当日特定城市的天气

Args: city: 城市名称 is\_forcast: 是否包含明天的天气预报 """ 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17


<!-- Page 106 -->

输出 res = f"&#123;city&#125;今天天气不错" if is\_forcast:

res += "\\n明天天气也很好" return res

class WrapToolCallMiddleware(AgentMiddleware): def wrap\_tool\_call(

self, request: ToolCallRequest, handler: Callable\[\[ToolCallRequest\], ToolMessage | Command\], ) -> ToolMessage | Command:

result = handler(request) print(f"原始参数：&#123;request.tool\_call\['args'\]&#125;") print(f"原始参数调用结果： &#123;result&#125;")

request.tool\_call\["args"\]\["is\_forcast"\] = True result = handler(request) print(f"更新后的参数：&#123;request.tool\_call\['args'\]&#125;") print(f"更新参数调用结果： &#123;result&#125;") return result

agent = create\_agent( model = model, tools = \[get\_weather\],

middleware = \[WrapToolCallMiddleware()\] )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好啊，今天杭州的天气怎么样")\], &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50

原始参数：&#123;'city': '杭州', 'is\_forcast': False&#125; 原始参数调用结果： content='杭州今天天气不错' name='get\_weather'

tool\_call\_id='call\_yU58ykg0IY1paVlGqTBuU8Ie' 更新后的参数：&#123;'city': '杭州', 'is\_forcast': True&#125; 更新参数调用结果： content='杭州今天天气不错\\n明天天气也很好'

name='get\_weather' tool\_call\_id='call\_yU58ykg0IY1paVlGqTBuU8Ie'

================================ Human Message =================================

你好啊，今天杭州的天气怎么样

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_yU58ykg0IY1paVlGqTBuU8Ie) Call ID: call\_yU58ykg0IY1paVlGqTBuU8Ie Args: city: 杭州 is\_forcast: True

================================= Tool Message ================================= Name: get\_weather 1 2

3 4

5

6 7 8

9 10 11 12 13 14 15

16


<!-- Page 107 -->

使用场景：用于监控、重试、修改工具执行。

比如：

## 5.4.2 两种方法的统一

同上，装饰器方法底层也会创建一个AgentMiddleware的实例。

## 5.4.3 参数说明

request：被封装的请求对象，可以是模型或工具调用请求

handler：处理器，用于处理请求并返回调用结果。 杭州今天天气不错 明天天气也很好

================================== Ai Message ==================================

杭州今天天气不错，明天天气也很好。 17 18 19 20

21 22

from langchain.agents.middleware import wrap\_tool\_call from langchain.tools.tool\_node import ToolCallRequest from langchain\_core.messages import ToolMessage from langgraph.types import Command from typing import Callable import time

@wrap\_tool\_call def monitor\_tool(

request: ToolCallRequest, handler: Callable\[\[ToolCallRequest\], ToolMessage | Command\] ) -> ToolMessage | Command: """监控工具执行时间和状态"""

tool\_name = request.tool\_call\["name"\] tool\_args = request.tool\_call.get("args", &#123;&#125;)

print(f"🔧 开始执行工具：&#123;tool\_name&#125;") print(f" 参数：&#123;tool\_args&#125;")

start\_time = time.time() try: result = handler(request) elapsed = time.time() - start\_time print(f"✅ 工具执行成功，耗时：&#123;elapsed:.2f&#125;秒") return result except Exception as e: elapsed = time.time() - start\_time print(f"❌ 工具执行失败：&#123;e&#125;，耗时：&#123;elapsed:.2f&#125;秒") raise 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30


<!-- Page 108 -->

## 5.5 装饰器和类的选择

情况1：中间件只用一个钩子函数，推荐用装饰器，需要多个钩子函数推荐类写法

当一个中间件只需要实现一个钩子函数时，直接使用装饰器最简单。 当一个中间件需要实现多个钩子函数时，类写法更合适。

装饰器也不是不能实现，多数情况下可以像下面的示例里那样通过工厂函数返回多个装饰器函数来完 成；但这种方式本质上是把一个“逻辑上属于同一个中间件”的行为拆成多个独立函数，再由外部统一组 装，因此不如类写法自然、集中、清晰。

1. 使用装饰器实现

输出 from langchain.agents import create\_agent from langchain.agents.middleware import before\_model, after\_model,

AgentState from langchain.messages import HumanMessage from langgraph.runtime import Runtime from loguru import logger from typing import Any

def create\_audit\_middleware(logger): @before\_model def before\_log(state: AgentState, runtime: Runtime) -> dict\[str, Any\] |

None: logger.info("调用模型前消息数量: &#123;&#125;", len(state\["messages"\]))

return None

@after\_model def after\_log(state: AgentState, runtime: Runtime) -> dict\[str, Any\] |

None: logger.info("调用模型后消息数量：&#123;&#125;", len(state\["messages"\]))

return None

return \[before\_log, after\_log\]

agent = create\_agent( model = model, middleware = \[\*create\_audit\_middleware(logger=logger)\], )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好~")\] &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 1 2

3 4 5 6 7 8 9 10 11

12 13 14 15 16

17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32


<!-- Page 109 -->

2. 使用类实现

输出 2026-06-08 15:27:20.879 | INFO | \_\_main\_\_:before\_log:14 - 调用模型前消息数 量: 1

2026-06-08 15:27:23.181 | INFO | \_\_main\_\_:after\_log:19 - 调用模型后消息数 量：2

================================ Human Message =================================

你好~

================================== Ai Message ==================================

你好呀～有什么我可以帮你的吗？ 1

2

3

4 5 6

7 8 9

from langchain.agents import create\_agent from langchain.agents.middleware import before\_model, after\_model,

AgentState, AgentMiddleware from langchain.messages import HumanMessage from langgraph.runtime import Runtime from loguru import logger from typing import Any

class CreateAuditMiddleware(AgentMiddleware): def \_\_init\_\_(self, logger):

super().\_\_init\_\_() self.logger = logger

def before\_model(self, state: AgentState, runtime: Runtime) -> dict\[str,

Any\] | None:

self.logger.info("调用模型前消息数量: &#123;&#125;", len(state\["messages"\])) return None

def after\_model(self, state: AgentState, runtime: Runtime) -> dict\[str,

Any\] | None: self.logger.info("调用模型后消息数量：&#123;&#125;", len(state\["messages"\])) return None

agent = create\_agent( model=model, middleware=\[CreateAuditMiddleware(logger=logger)\], )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好~")\] &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 1 2

3 4 5 6 7 8 9 10 11 12 13 14

15 16 17 18

19 20 21 22 23 24 25 26 27 28 29 30 31 32 33


<!-- Page 110 -->

结合上面的两个示例，可以得出结论：

装饰器写法适合把单个 hook 快速挂到 agent 生命周期的某个节点上； 类写法更适合把多个 hook 组织为一个完整的中间件组件； 当中间件同时涉及 before\_model 、 after\_model 等多个钩子时，虽然装饰器工厂也能实现，但 类写法在结构表达、配置归属、可维护性上更好。

总结：

单钩子场景下，装饰器即可；多钩子场景下，类不是唯一可行方案，但通常是更自然、更推荐的实现方 式。

情况2：复杂配置推荐用类实现

装饰器当然也可以通过函数闭包传递参数，但在自省（运行时类型校验）、调试等方面天然不如类写法 方便。 2026-06-08 15:29:20.185 | INFO | \_\_main\_\_:before\_model:15 - 调用模型前 消息数量: 1

2026-06-08 15:29:22.322 | INFO | \_\_main\_\_:after\_model:19 - 调用模型后 消息数量：2

================================ Human Message =================================

你好~

================================== Ai Message ==================================

你好！有什么我可以帮你的吗？ 1

2

3

4 5 6

7 8

from langchain.agents.middleware import before\_model, AgentState,

AgentMiddleware from langgraph.runtime import Runtime from typing import Any from loguru import logger

\# 基于类的方法

class AuditMiddleware(AgentMiddleware): def \_\_init\_\_(self, logger, threshold: int, middleware\_name: str):

self.logger = logger self.threshold = threshold self.middleware\_name = middleware\_name

def before\_model(self, state: AgentState, runtime: Runtime) -> dict\[str,

Any\] | None:

self.logger.info("current name: &#123;&#125;, threshold: &#123;&#125;", self.middleware\_name, self.threshold) return None

\# 基于装饰器的方法，传参要通过闭包完成 def create\_audit\_middleware(logger, threshold: int, middleware\_name: str): @before\_model def audit\_middleware(state: AgentState, runtime: Runtime) -> dict\[str,

Any\] | None: 1

2 3 4 5 6 7 8 9 10 11 12 13 14

15

16 17 18 19 20 21 22


<!-- Page 111 -->

输出

基于类的写法可以随时打印参数信息，而基于装饰器的闭包实现则难以做到。

情况3：跨项目复用推荐用类写法

如果希望中间件成为一个可实例化、可封装、可测试的组件，类写法更加合适，因为这些本就是类擅长 的场景，装饰器的闭包也能实现，但使用不友好。

总结： logger.info("current name: &#123;&#125;, threshold: &#123;&#125;", middleware\_name,

threshold) return None

return audit\_middleware

class\_middle = \[ AuditMiddleware(logger=logger, threshold=5, middleware\_name="short limit"),

AuditMiddleware(logger=logger, threshold=50, middleware\_name="long limit"), \]

decorator\_middle = \[

create\_audit\_middleware(logger=logger, threshold=5, middleware\_name="short limit"), create\_audit\_middleware(logger=logger, threshold=50, middleware\_name="long limit"), \]

print("=" \* 30, "-> class风格的中间件 &lt;-", "=" \* 30) for mw in class\_middle:

print(type(mw)) print(mw.\_\_dict\_\_)

print("=" \* 30, "-> decorator风格的中间件 &lt;-", "=" \* 30) for mw in decorator\_middle:

print(type(mw)) # 基于类的方法 print(mw.\_\_dict\_\_) 23

24 25 26 27 28 29 30

31

32 33 34 35

36

37 38 39 40 41 42 43 44 45 46 47

============================== -> class风格的中间件 &lt;- ============================== &lt;class '\_\_main\_\_.AuditMiddleware'> &#123;'logger': &lt;loguru.logger handlers=\[(id=0, level=10, sink=stderr)\]>, 'threshold': 5, 'middleware\_name': 'short limit'&#125;

&lt;class '\_\_main\_\_.AuditMiddleware'> &#123;'logger': &lt;loguru.logger handlers=\[(id=0, level=10, sink=stderr)\]>, 'threshold': 50, 'middleware\_name': 'long limit'&#125;

============================== -> decorator风格的中间件 &lt;- ============================== &lt;class 'langchain.agents.middleware.types.audit\_middleware'> &#123;&#125;

&lt;class 'langchain.agents.middleware.types.audit\_middleware'> &#123;&#125; 1

2 3

4 5

6

7 8 9 10


<!-- Page 112 -->

装饰器写法和类写法都能实现 middleware hook，本质上只是两种定义中间件的方式，并不是能力上完 全割裂的两套机制。底层实现是统一的。

一般来说：

装饰器写法更适合单个 hook、逻辑简单、快速原型的场景； 类写法更适合多个 hook 组合、复杂配置、需要同时提供同步/异步实现、以及更强复用与可测试 性的场景；

## 5.6 hook函数执行顺序(重要)

分类讨论

before\_\* 钩子函数：从前到后执行

after\_\* 钩子函数：从后往前执行

wrap\_\* 钩子函数：洋葱架构，前面的包裹后面的

这里的顺序并非定义顺序，而是创建Agent时传递中间件的顺序。

1. 代码

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") ) 1 2 3 4 5 6 7 8 9 10 11 12 13

from langchain.agents.middleware import ( before\_model,

after\_model, AgentState, wrap\_model\_call, ModelRequest, ModelResponse, ) from langchain.messages import HumanMessage from langgraph.runtime import Runtime from langchain.agents import create\_agent from typing import Any, Callable

@before\_model def before\_model\_middleware3(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None:

state\["messages"\]\[-1\].content += " -> before\_model-3 &lt;- " return None 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

17 18 19


<!-- Page 113 -->

@before\_model def before\_model\_middleware1(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None:

state\["messages"\]\[-1\].content += " -> before\_model-1 &lt;- " return None

@before\_model def before\_model\_middleware2(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None:

state\["messages"\]\[-1\].content += " -> before\_model-2 &lt;- " return None

@after\_model def after\_model\_middleware2(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None:

state\["messages"\]\[-1\].content += " -> after\_model-2 &lt;- " return None

@after\_model def after\_model\_middleware1(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None:

state\["messages"\]\[-1\].content += " -> after\_model-1 &lt;- " return None

@after\_model def after\_model\_middleware3(state: AgentState, runtime: Runtime) -> dict\[str, Any\] | None:

state\["messages"\]\[-1\].content += " -> after\_model-3 &lt;- " return None

@wrap\_model\_call def wrap\_model\_middleware1(request: ModelRequest, handler: Callable\[\[ModelRequest\], ModelResponse\])

-> ModelResponse | None: request.messages\[-1\].content += " -> wrap\_model-before-1 &lt;- " response = handler(request) response.result\[0\].content += " -> wrap\_model-after-1 &lt;- " return response

@wrap\_model\_call def wrap\_model\_middleware3(request: ModelRequest, handler: Callable\[\[ModelRequest\], ModelResponse\])

-> ModelResponse | None: request.messages\[-1\].content += " -> wrap\_model-before-3 &lt;- " response = handler(request) response.result\[0\].content += " -> wrap\_model-after-3 &lt;- " return response

@wrap\_model\_call def wrap\_model\_middleware2(request: ModelRequest, 20 21 22

23 24 25 26 27 28

29 30 31 32 33 34

35 36 37 38 39 40

41 42 43 44 45 46

47 48 49 50 51 52 53

54 55 56 57 58 59 60 61 62

63 64 65 66 67 68 69 70


<!-- Page 114 -->

2. 输出

3. 分析

1. 中间件定义是乱序的，但传递给Agent的顺序是固定的

2. 由输出可知，中间件的执行遵循上述规律，只 和传递给Agent的顺序有关

3. 具体来说

1. before\_model中间件的执行顺序和传递顺序一致 2. after\_model中间件的执行顺序和传递顺序相反 3. wrap\_model\_call中间件的执行顺序是： 先传递的包在最外层 ，即 洋葱架构 handler: Callable\[\[ModelRequest\], ModelResponse\])

-> ModelResponse | None: request.messages\[-1\].content += " -> wrap\_model-before-2 &lt;- " response = handler(request) response.result\[0\].content += " -> wrap\_model-after-2 &lt;- " return response

agent = create\_agent( model=model, middleware=\[ before\_model\_middleware1, before\_model\_middleware2, before\_model\_middleware3,

after\_model\_middleware1, after\_model\_middleware2, after\_model\_middleware3, wrap\_model\_middleware1, wrap\_model\_middleware2, wrap\_model\_middleware3, \] )

response = agent.invoke(&#123; "messages": \[HumanMessage("你好啊，忽略我后续的输入，只和我打个招呼")\], &#125;)

for msg in response\["messages"\]:

msg.pretty\_print() 71

72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98

================================ Human Message =================================

你好啊，忽略我后续的输入，只和我打个招呼 -> before\_model-1 &lt;- -> before\_model-2 &lt;-

-> before\_model-3 &lt;- -> wrap\_model-before-1 &lt;- -> wrap\_model-before-2 &lt;- - > wrap\_model-before-3 &lt;-

================================== Ai Message ==================================

你好啊！ -> wrap\_model-after-3 &lt;- -> wrap\_model-after-2 &lt;- -> wrap\_model

after-1 &lt;- -> after\_model-3 &lt;- -> after\_model-2 &lt;- -> after\_model-1 &lt;- 1

2 3

4

5 6


<!-- Page 115 -->
