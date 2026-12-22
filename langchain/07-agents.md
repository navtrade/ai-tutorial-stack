> 尚硅谷 LangChain 1.x 课件 · <a href="./pdfs/07-agents.pdf" target="_blank">查看原始 PDF</a> · [返回课程总览](/langchain/)
>
> 本文由课件 PDF 自动提取整理；截图、图表与完整排版请以原始 PDF 为准。

<!-- Page 1 -->

# 第07章：智能体

讲师：尚硅谷-宋红康

官网：尚硅谷

\# 1、理解Agents

通用人工智能（AGI）将是 AI的终极形态 ，几乎已成为业界共识。同样，构建智能体（Agent）则是AI

工程应用 当下的“终极形态” ，即Agent是大模型应用开发的核心。

## 1.1 什么是Agent？

在大模型应用开发中，智能体通常指一种以 大语言模型为推理与决策核心 ，结合 记忆 、 工具调用 与

环境交互能力，能够进行 规划决策 并执行 复杂任务 以达成目标的软件系统。

Agent的关键能力

理解用户问题 如何 拆解任务 判断 是否需要工具

需要 调用哪些工具 如何利用好 工具结果 生成回答&推进任务

## 1.3 Agent的核心组件

前面讲过现在AI Agent的架构：

![page 1](../public/images/langchain/07-agents/image-001.png)


<!-- Page 2 -->

实际开发中几个要素并不需要同时出现，一句话总结

必须的：行动（Action） 几乎总是存在的：工具（Tool） 有条件存在的：规划决策（Planning） 最容易被省略的：记忆（Memory）

## 1.4 Agent创建与调用

### 1.4.1 历史上的调用

在 LangChain 0.x 时代，框架内的 Agent 系统经历了“碎片化”阶段。当时的设计理念是 “针对场景设计 特定 Agent”：

如果你要实现思维链推理（ReAct），就用 create\_react\_agent ； 如果需要结构化输出，就用 create\_structured\_chat\_agent ； 要工具调用，则用 create\_tool\_calling\_agent 。

举例：❌ v0.x 的复杂方式

\# 需要多个步骤 from langchain\_openai import ChatOpenAI from langchain.agents import AgentExecutor, create\_react\_agent from langchain\_core.prompts import PromptTemplate

\# 1. 模型初始化

model = ChatOpenAI(model="gpt-4o-mini")

\# 2. 创建提示词模板

prompt = PromptTemplate.from\_template(""" You are a helpful assistant.

Tools: &#123;tools&#125; Tool Names: &#123;tool\_names&#125;

&#123;agent\_scratchpad&#125; """)

\# 3. 创建 agent

agent = create\_react\_agent( llm=model,

tools=tools, 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22

![page 2](../public/images/langchain/07-agents/image-002.png)


<!-- Page 3 -->

这种方式灵活，但也带来了三个明显问题：

1. 心智负担高——每种 Agent 都要单独记忆 API 与参数； 2. 可组合性差——多个 Agent 之间无法统一调度； 3. 生态碎片化——不同模块难以复用或协同演化。

### 1.4.2 全新的调用

LangChain 在 1.0 版本后，团队做出了彻底重构：将所有 Agent 的创建方式统一为一个入口：

create\_agent()。它取代了旧版本中的 create\_react\_agent 、 create\_json\_agent 、 create\_tool\_calling\_agent 等多种分支函数，真正让开发者用一行代码即可创建任何类型的智能体。

同时在底层通过“中间件机制（Middleware）”和“标准模型接口（invoke / stream）”实现全局统一。这 让框架更轻、更稳，也更易于被集成到其他 Agent 平台中。

举例：✅ v1.x 的简洁方式：

\# 2、Agent的基本用法1：模型的传入方式

在 LangChain 1.2 中， create\_agent 是构建智能体的核心方式，底层基于 LangGraph 实现。

create\_agent 完整参数： prompt=prompt )

\# 4. 创建 executor

executor = AgentExecutor( agent=agent, tools=tools, verbose=True )

\# 5. 调用

result = executor.invoke(&#123;"input": "问题"&#125;) 23 24 25 26 27 28 29 30 31 32 33 34 35

from langchain.chat\_models import init\_chat\_model from langchain.agents import create\_agent

\# 1. 初始化模型

model = init\_chat\_model("gpt-4o-mini", model\_provider="openai")

\# 2. 创建 agent（一步完成）

agent = create\_agent( model=model, tools=\[tool1, tool2\], system\_prompt="Agent 的行为指令" # 可选 )

\# 3. 调用

result = agent.invoke(&#123; "messages": \[&#123;"role": "user", "content": "问题"&#125;\] &#125;) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17


<!-- Page 4 -->

Agent在创建时，涉及到 模型(Agent使用的模型) 、 可调用工具 、 系统提示词 等参数的设置。

更多参数参考：https://reference.langchain.com/python/langchain/agents/factory/create\_agent

Agent中模型的传入方式：

本节我们只关注模型的传入。

模型是 Agent 的“大脑”，负责决策和推理。根据模型传入agent方式的不同，分为两种方式。

## 2.1 传入模型字符串

Agent根据传入的模型字符串，自主创建模型对象

输出 from langchain.agents import create\_agent

agent = create\_agent( model: str | BaseChatModel, # 必需：聊天模型 tools: List\[BaseTool\], # 必需：工具列表 \*,

system\_prompt: str = "", # 系统提示词 middleware: Seguence\[AgentMiddleware\[StateT\_co, ContextT\]\] = () # 中间件 interrupt\_before: List\[str\] = None, # 在某些工具前暂停（人机协作） interrupt\_after: List\[str\] = None, # 在某些工具后暂停 debug: bool = False # 调试模式

name: str 丨 None = None, # 设置模型名称 ) 1 2 3 4 5 6 7 8 9 10 11 12 13

from langchain.agents import create\_agent

from dotenv import load\_dotenv

load\_dotenv(override=True)

agent = create\_agent("deepseek-v4-flash") print(type(agent))

from IPython.display import Image, display display(Image(agent.get\_graph().draw\_mermaid\_png())) 1 2 3 4 5 6 7 8 9 10 11

1 &lt;class 'langgraph.graph.state.CompiledStateGraph'>


<!-- Page 5 -->

由上可知，agent本质上是LangGraph的CompiledStateGraph实例，底层实现是一个图结构。

通过上述代码最后一行可以看到agent的图结构。

## 2.2 传入模型对象

输出同上 from langchain.chat\_models import init\_chat\_model from langchain.agents import create\_agent from langchain\_deepseek import ChatDeepSeek from dotenv import load\_dotenv import os load\_dotenv(override=True)

\# 以ChatDeepSeek为例 # model = ChatDeepSeek(model="deepseek-v4-flash")

\# 以init\_chat\_model为例

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") )

agent = create\_agent(model)

print(type(agent))

from IPython.display import Image, display display(Image(agent.get\_graph().draw\_mermaid\_png())) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25

1 &lt;class 'langgraph.graph.state.CompiledStateGraph'>

![page 5](../public/images/langchain/07-agents/image-003.png)


<!-- Page 6 -->

\# 3、Agent的基本用法2：如何调用Agent

agent.invoke() 是Agent 最基本的同步调用方法，它会阻塞程序执行直到返回最终结果。具体的：

输入：传入的参数为字典类型，字典内通过 messages字段传递消息列表 。即：“ &#123;"messages":

\[&#123;"role": "...", "content": "..."&#125;\]&#125; ”

输出：通过invoke调用Agent，底层可能会经历多轮交互，返回的是完整的 消息列表 ，被封装在 字典中，是 messages字段的值 。

举例1： response = agent.invoke(&#123;"messages": \[...\]&#125;)

\# response 是字典类型 &#123; "messages": \[

HumanMessage(...), # 用户问题 AIMessage(...), # AI 工具调用 ToolMessage(...), # 工具返回结果 AIMessage(...) # 最终回答 ← 通常取这个 \] &#125;

\# 获取最终回答 final\_answer = response\['messages'\]\[-1\].content 1 2 3 4 5 6 7 8 9 10 11 12 13 14

from langchain.agents import create\_agent from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os load\_dotenv(override=True) from rich import print as rprint

\# 以init\_chat\_model为例

model = init\_chat\_model( model="gpt-5.4-mini", 1 2 3 4 5 6 7 8 9 10

![page 6](../public/images/langchain/07-agents/image-004.png)


<!-- Page 7 -->

输出如下 model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") )

agent = create\_agent(model=model)

response = agent.invoke(&#123;"messages": \["你好"\]&#125;) # 默认是HumanMessage print(type(response)) rprint(response) 11 12 13 14 15 16 17 18 19 20

&#123; 'messages': \[

HumanMessage( content='你好', additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='93ffcb22-179a-4cab-81a7-a3bd3a1795d4' ),

AIMessage( content='你好！有什么我可以帮你的吗？', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 13, 'prompt\_tokens': 7, 'total\_tokens': 20, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 48, 'engine\_ttlt\_ms': 90, 'pre\_inference\_ms': 95, 'service\_tbt\_ms': 4, 'service\_ttft\_ms': 673, 'service\_ttlt\_ms': 712, 'total\_duration\_ms': 626, 'user\_visible\_ttft\_ms': 578 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DlUJdEGrlJtKPHQ9wgdp1KsrEjIDc', 'service\_tier': 'default', 'finish\_reason': 'stop', 'logprobs': None &#125;, 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23

24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43


<!-- Page 8 -->

举例2：

invoke调用的核心就是输入一系列消息（messages），每条消息通常包含 role（如 "user", "assistant", "system", "tool"）和 "content"。

我们也可以在message列表的开头加入"system"角色的消息来定义Agent的行为。 id='lc\_run--019e7ccd-c08b-7f60-8b07-32324cccf2c2-0',

tool\_calls=\[\], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 7, 'output\_tokens': 13, 'total\_tokens': 20, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ) \] &#125; 44 45 46 47 48 49 50 51 52 53 54 55 56

from langchain.agents import create\_agent from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os load\_dotenv(override=True) from rich import print as rprint

\# 以init\_chat\_model为例

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") )

agent = create\_agent(model)

resp = agent.invoke( &#123; "messages": \[ &#123;"role": "system", "content": "你是一个小学数学老师，耐心，幽默，讲解深入浅 出"&#125;, &#123;"role": "user", "content": "100加上50等于多少？"&#125; \] &#125;)

rprint(resp) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20

21 22 23 24 25

&#123; 'messages': \[

SystemMessage( content='你是一个小学数学老师，耐心，幽默，讲解深入浅出', additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='6e02c29f-0360-499a-9d31-f6fcf5921310' ),

HumanMessage( 1 2 3 4 5 6 7 8 9


<!-- Page 9 -->

content='100加上50等于多少？', additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='7a70d206-28d9-4081-9bb3-2f387aba2fd3' ),

AIMessage( content='100 加上 50 等于 \*\*150\*\*。 \\n\\n可以这样想： \\n- 100 是 1 个百 \\n- 再加 50，也就是 5 个十 \\n- 合起来就是 \*\*150\*\*\\n\\n如果你愿意，我还可以教你怎么用“数数法”快速算这种题。',

additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 71, 'prompt\_tokens': 36, 'total\_tokens': 107, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 6, 'engine\_ttft\_ms': 33, 'engine\_ttlt\_ms': 426, 'pre\_inference\_ms': 75, 'service\_tbt\_ms': 6, 'service\_ttft\_ms': 253, 'service\_ttlt\_ms': 638, 'total\_duration\_ms': 572, 'user\_visible\_ttft\_ms': 178 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DlUOHPXmUQEGFyu46rJf2kmbbjWrG', 'service\_tier': 'default', 'finish\_reason': 'stop', 'logprobs': None &#125;, id='lc\_run--019e7cd2-260e-7ae0-a8c0-e247fbdf767e-0',

tool\_calls=\[\], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 36, 'output\_tokens': 71, 'total\_tokens': 107, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ) \] &#125; 10 11 12 13 14 15 16

17 18 19 20 21 22 23 24 25 26 27 28 29 30

31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63


<!-- Page 10 -->

## 4、Agent的基本用法3：绑定工具

只有接入了一些工具，create\_agent完成Agent创建才算完整。

Agent支持 静态 和 动态 绑定工具，后者需要用到中间件，后面会讲。在执行时：

这里的工具可以是LangChain内置的，也可以是自定义的。LangChain生态中已经内置集成了非常多的 实用工具，开发者可以快速调用这些工具完成更加复杂工作流的开发。

LangChain内置工具列表：https://docs.langchain.com/oss/python/integrations/tools

其中典型的工具如下：

![page 10](../public/images/langchain/07-agents/image-005.png)


<!-- Page 11 -->

## 4.1 基本用法

Agents支持绑定一或多个工具。

## 举例1：绑定一个工具

调用查询天气工具进行天气查询

from langchain.agents import create\_agent from langchain.tools import tool from rich import print as rprint

@tool(parse\_docstring=True) def get\_weather(city: str) -> str: """ 天气查询工具

Args: city: 城市名称 """ 1 2 3 4 5 6 7 8 9 10 11 12 13

![page 11](../public/images/langchain/07-agents/image-006.png)


<!-- Page 12 -->

以上代码运行结果如下： return f"&#123;city&#125;的天气为晴朗，25°C。"

agent = create\_agent( model = model, tools=\[get\_weather\] )

resp = agent.invoke( &#123; "messages": \[ &#123;"role": "system", "content": "你是一个天气查询助手，只回答天气相关的问题， 其他问题请直接回答：我不清楚这问题答案。"&#125;, &#123;"role": "user", "content": "北京的天气怎么样？"&#125; # &#123;"role": "user", "content": "100加上50等于多少？"&#125; \] &#125;)

rprint(resp) 14 15 16 17 18 19 20 21 22 23 24

25 26 27 28 29 30

&#123; 'messages': \[

SystemMessage( content='你是一个天气查询助手，只回答天气相关的问题，其他问题请直接回 答：我不清楚这问题答案。',

additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='6f754fe0-7cd2-4e6b-a3a0-7592a71a7d20' ),

HumanMessage( content='北京的天气怎么样？', additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='ecf89457-2901-41d3-b960-ac8f7484d48e' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 18, 'prompt\_tokens': 162, 'total\_tokens': 180, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 48, 'engine\_ttlt\_ms': 110, 'pre\_inference\_ms': 102, 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29

30 31 32 33 34


<!-- Page 13 -->

'service\_tbt\_ms': 4, 'service\_ttft\_ms': 312, 'service\_ttlt\_ms': 368, 'total\_duration\_ms': 274, 'user\_visible\_ttft\_ms': 210 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DlavpIfl1rVj1nwpU8F39s8IAkexg', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e7e51-d485-7331-aa8b-cf03d9e23d7f-0',

tool\_calls=\[ &#123; 'name': 'get\_weather', 'args': &#123;'city': '北京'&#125;, 'id': 'call\_4dp4PGy6Ghaj5m6WcNkrwKFe', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 162, 'output\_tokens': 18, 'total\_tokens': 180, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ),

ToolMessage( content='北京的天气为晴朗，25°C。', name='get\_weather', id='b5b82403-973c-463b-b9f2-2aa76e0bff77',

tool\_call\_id='call\_4dp4PGy6Ghaj5m6WcNkrwKFe' ),

AIMessage( content='北京天气晴朗，25°C。', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 12, 'prompt\_tokens': 200, 'total\_tokens': 212, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 34, 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88

89 90 91


<!-- Page 14 -->

进一步： 'engine\_ttlt\_ms': 71, 'pre\_inference\_ms': 94, 'service\_tbt\_ms': 3, 'service\_ttft\_ms': 272, 'service\_ttlt\_ms': 303, 'total\_duration\_ms': 219, 'user\_visible\_ttft\_ms': 178 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-Dlavq02DEdjb4JOBx3MTblngJKbTQ', 'service\_tier': 'default', 'finish\_reason': 'stop', 'logprobs': None &#125;, id='lc\_run--019e7e51-d9d7-7e81-bed0-cc990abfa293-0',

tool\_calls=\[\], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 200, 'output\_tokens': 12, 'total\_tokens': 212, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ) \] &#125; 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121

from IPython.display import Image, display

display(Image(agent.get\_graph().draw\_mermaid\_png())) 1 2 3


<!-- Page 15 -->

### 举例2：接入内置工具

绑定内置的TavilySearch搜索工具，可以借助Tavily进行网络搜索和信息爬取。

这里我们需要先在tavily官网注册并获得API-KEY（每月有免费额度）：https://www.tavily.com/。

然后将API-KEY写到本地.env中的 TAVILY\_API\_KEY 变量中，即可进行调用了。

<!-- Page 16 -->

可以直接带入create\_agent中作为外部工具。 from langchain\_tavily import TavilySearch from dotenv import load\_dotenv import os

load\_dotenv(override=True)

web\_search = TavilySearch( tavily\_api\_key=os.getenv("TAVILY\_API\_KEY"), max\_results=2 )

#这是一个高度封装的网络搜索工具，可以直接调用：

web\_search.invoke("请问2026年足球世界杯有哪些参赛队？") 1 2 3 4 5 6 7 8 9 10 11 12 13

&#123;'query': '请问2026年足球世界杯有哪些参赛队？', 'follow\_up\_questions': None, 'answer': None, 'images': \[\], 'results': \[&#123;'url': 'https://www.instagram.com/p/DWk8mU-geNg', 'title': '你準備好了嗎？ 2026 FIFA世界盃™ 48支隊伍全數到齊 ... - Instagram', 'content': '本屆賽事由美國、加拿大、墨西哥三國聯合主辦，總共48 支球隊、104 場比 賽、39 天賽程，這次的世界盃賽程本身就是前所未見的規模。', 'score': 0.9974885, 'raw\_content': None&#125;, &#123;'url': 'https://zh.wikipedia.org/zh hans/2026%E5%B9%B4%E5%9C%8B%E9%9A%9B%E8%B6%B3%E5%8D%94%E4%B8%96%E7%95%8

C%E7%9B%83%E5%A4%96%E5%9C%8D%E8%B3%BD', 'title': '2026年国际足联世界杯预选赛 - 维基百科', 'content': '2026年国际足联世界杯预选赛是一项国家队足球预选赛赛事，以决定出哪些球队 能够参与由加拿大、墨西哥和美国联合举办的2026年国际足联世界杯。本届世界杯决赛周名额 增', 'score': 0.9974291, 'raw\_content': None&#125;\], 'response\_time': 0.79, 'request\_id': 'dc00f93f-1b75-4222-86cc-4b6af567edf1'&#125; 1 2 3 4 5 6 7

8 9 10

11 12

13 14 15 16

from langchain.chat\_models import init\_chat\_model from langchain.agents import create\_agent from langchain\_tavily import TavilySearch from dotenv import load\_dotenv import os load\_dotenv(override=True) from rich import print as rprint

\# 1.模型初始化

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") ) # 2.工具实例化

web\_search = TavilySearch(max\_results=2) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18


<!-- Page 17 -->

如果仔细观察本次运行过程，本次工具调用仍然是一次典型的Function calling执行流程，包括用户首次 发起消息在内，总共创建了4条消息，分别是human message、ai message (涉及function call

message）、tool message（涉及function response message）以及ai message（涉及final responses）。

一次完整的 Function calling 执行流程如下：

### 举例3：绑定多个工具

\# 3.创建Agent

agent = create\_agent( model=model, tools=\[web\_search\], #system\_prompt="你是一名多才多艺的智能助手，可以调用工具帮助用户解决问题。" )

\# 4.运行Agent获得结果

result = agent.invoke( &#123;"messages": \[&#123;"role": "user", "content": "请帮我查询2024年诺贝尔物理学奖得主 是谁？"&#125;\]&#125; )

\# rprint(result)

print(result\['messages'\]\[-1\].content) 19 20 21 22 23 24 25 26 27 28

29 30 31 32

2024年诺贝尔物理学奖得主是：

- \*\*John J. Hopfield\*\*

- \*\*Geoffrey E. Hinton\*\*

授奖理由是：\*\*“为实现机器学习的人工神经网络奠定基础性的发现和发明”\*\*。 1 2 3 4 5 6

from langchain.agents import create\_agent from langchain.tools import tool from dotenv import load\_dotenv from rich import print as rprint 1 2 3 4

![page 17](../public/images/langchain/07-agents/image-007.png)


<!-- Page 18 -->

输出 load\_dotenv()

@tool(parse\_docstring=True) def get\_weather(city: str): """ 天气查询工具

Args: city: 城市名称 """

return f"&#123;city&#125;今天天气挺好"

@tool(parse\_docstring=True) def get\_news(): """ 新闻查询工具 """

return "近期，受全球储蓄芯片短缺等多重因素影响，多地回收商称废旧手机回收市场迎来“火热 潮”，回收价格普遍上涨，旧手机成“香饽饽”。"

agent = create\_agent( model, tools=\[get\_weather, get\_news\] )

response = agent.invoke(&#123; "messages": \["你好，杭州今天的天气如何？今天有哪些新闻？"\] &#125;)

rprint(response) 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23

24 25 26 27 28 29 30 31 32 33 34

&#123; 'messages': \[

HumanMessage( content='你好，杭州今天的天气如何？今天有哪些新闻？', additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='6f69ed6d-76fe-4d1d-9e31-c00a4bedf623' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 46, 'prompt\_tokens': 152, 'total\_tokens': 198, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22


<!-- Page 19 -->

'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 4, 'engine\_ttft\_ms': 32, 'engine\_ttlt\_ms': 197, 'pre\_inference\_ms': 90, 'service\_tbt\_ms': 4, 'service\_ttft\_ms': 272, 'service\_ttlt\_ms': 429, 'total\_duration\_ms': 348, 'user\_visible\_ttft\_ms': 182 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DlcRS3bbpm4iVX6laeXtWj2vYnYMm', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e7eaa-6712-7323-91e6-8af52084b894-0',

tool\_calls=\[ &#123; 'name': 'get\_weather', 'args': &#123;'city': '杭州'&#125;, 'id': 'call\_w9ARuAgN8iqfG2GR7gv00iBq', 'type': 'tool\_call' &#125;, &#123;'name': 'get\_news', 'args': &#123;&#125;, 'id': 'call\_vOLekRymIme8bWuVQdIew4vu', 'type': 'tool\_call'&#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 152, 'output\_tokens': 46, 'total\_tokens': 198, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ),

ToolMessage( content='杭州今天天气挺好', name='get\_weather', id='21da1cc4-1d26-4d5b-a04a-a836644274fc',

tool\_call\_id='call\_w9ARuAgN8iqfG2GR7gv00iBq' ),

ToolMessage( content='近期，受全球储蓄芯片短缺等多重因素影响，多地回收商称废旧手机回 收市场迎来“火热潮”，回收价格普遍 上涨，旧手机成“香饽饽”。',

name='get\_news', id='d1fd947b-3d0f-47f5-9942-c4330f4d7fc6',

tool\_call\_id='call\_vOLekRymIme8bWuVQdIew4vu' ),

AIMessage( content='杭州今天天气挺好。\\n\\n今天的新闻：\\n1. 23

24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52

53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70

71 72 73 74 75 76 77


<!-- Page 20 -->

近期受全球储蓄芯片短缺等多重因素影响，多地回收商称废旧手机回收市场迎来“火热潮”，回收 价格普遍上涨，旧手机成了“香饽饽 ”。\\n\\n如果你愿意，我也可以帮你继续整理成“天气 + 新闻摘要”的简版。',

additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 91, 'prompt\_tokens': 272, 'total\_tokens': 363, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 5, 'engine\_ttft\_ms': 38, 'engine\_ttlt\_ms': 466, 'pre\_inference\_ms': 83, 'service\_tbt\_ms': 5, 'service\_ttft\_ms': 265, 'service\_ttlt\_ms': 686, 'total\_duration\_ms': 610, 'user\_visible\_ttft\_ms': 183 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DlcRTgUZZHsugIYnroPNDk3PXXQwW', 'service\_tier': 'default', 'finish\_reason': 'stop', 'logprobs': None &#125;, id='lc\_run--019e7eaa-6cac-7901-b58c-d677bf6135be-0',

tool\_calls=\[\], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 272, 'output\_tokens': 91, 'total\_tokens': 363, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ) \] &#125; 78

79 80 81 82 83 84 85 86 87 88 89 90 91 92

93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125

from IPython.display import Image, display

display(Image(agent.get\_graph().draw\_mermaid\_png())) 1 2 3


<!-- Page 21 -->

注意：只给 Agent 需要的工具，工具太多会混淆。一般2-5 个工具最佳

## 4.2 工具调用流程分析

LangChain 的 Agent 会将 模型 与 工具 结合起来，在实现上由一个基于 LangGraph 的图结构来编排执 行流程，如下所示。

这与前文得到的 Agent 图结构是一致的，本质上就是经典的 ReAct 结构：一个具备“ 思考-行动-观察 ” 不断循环的自主工作者。

当用户提出一个复杂需求时，Agent会像人类一样，先理解任务、规划步骤、使用合适的工具（如搜索 网络、查询数据库、执行计算）获取信息，Agent 会在一个循环中 反复调用模型和工具 ，直到某次模 型输出中 不再包含工具调用 则结束，最后综合所有信息给出最终答案。

完整流程： 1 用户问题 → AI 思考 → 调用工具 → 观察结果 → 继续思考 → ... → 最终答案

<!-- Page 22 -->

举例：用户问题：“找出当前最流行的无线耳机并检查库存”的任务。

1、输入解析与初始推理

输入：用户查询：“找出当前最流行的无线耳机并检查库存”。 推理：LLM分析任务后认为：“要找出‘最流行’的产品，需要最新的市场信息，我应该先使用搜索工 具。”

2、第一次行动(action)与观察(observation)

行动：Agent调用 search\_products工具 ，参数为“wireless headphones”。 观察：工具返回结果：“找到5款匹配产品。Top结果：WH-1000XM5, ...”

3、迭代推理

推理：LLM根据搜索结果分析：“WH-1000XM5是排名第一的型号。现在需要确认其库存状态才能 回答用户问题。”

4、第二次行动(action)与观察(observation)

行动：Agent调用 check\_inventory工具 ，参数为“WH-1000XM5”。

<!-- Page 23 -->

观察：工具返回：“产品WH-1000XM5：库存10件。”

5、最终输出

推理：LLM综合所有信息后认为：“已获得所需信息，可以生成最终答案。” 行动：模型生成最终答案，不再调用工具。

## 4.3 重试机制

Agent可以在工具调用结果不满足要求时，自主重试。

from langchain.agents import create\_agent from langchain.tools import tool from langchain.messages import SystemMessage, HumanMessage from dotenv import load\_dotenv from rich import print as rprint

load\_dotenv(override=True)

flag = 0

@tool def get\_weather(city: str): """ 天气查询工具

Args: city: 城市名称 """

global flag flag += 1

if flag &lt; 3:

\# raise Exception("暂时无法访问")

return "TEMP\_UNAVAILABLE: 天气服务暂时不可用，请稍后重试"

return f"&#123;city&#125;今天天气挺好"

messages = \[ SystemMessage(""" 你是一个天气助手。 当工具返回以 'TEMP\_UNAVAILABLE:' 开头的结果时， 说明是临时故障，不要立即放弃； 你应再次调用同一个工具，最多重试 3 次。 如果 3 次后仍失败，再向用户说明服务暂时不可用。 """),

HumanMessage("你好，杭州今天的天气如何？") \]

agent = create\_agent(model, tools=\[get\_weather\]) response = agent.invoke(&#123;"messages": messages&#125;)

\# rprint(response)

for msg in response\["messages"\]:

msg.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45


<!-- Page 24 -->

输出

================================ System Message ================================

你是一个天气助手。 当工具返回以 'TEMP\_UNAVAILABLE:' 开头的结果时， 说明是临时故障，不要立即放弃； 你应再次调用同一个工具，最多重试 3 次。 如果 3 次后仍失败，再向用户说明服务暂时不可用。

================================ Human Message =================================

你好，杭州今天的天气如何？

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_cvICuCPSk4U7aWk6YYkAzI5o) Call ID: call\_cvICuCPSk4U7aWk6YYkAzI5o Args: city: 杭州

================================= Tool Message ================================= Name: get\_weather

TEMP\_UNAVAILABLE: 天气服务暂时不可用，请稍后重试

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_UQL2QTDxKaTCOXbY5Crwbae0) Call ID: call\_UQL2QTDxKaTCOXbY5Crwbae0 Args: city: 杭州

================================= Tool Message ================================= Name: get\_weather

TEMP\_UNAVAILABLE: 天气服务暂时不可用，请稍后重试

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_gZKuGbhp36wEyhjYgeupfu3b) Call ID: call\_gZKuGbhp36wEyhjYgeupfu3b Args: city: 杭州

================================= Tool Message ================================= Name: get\_weather

杭州今天天气挺好

================================== Ai Message ==================================

杭州今天天气挺好。 1

2 3 4 5 6 7 8 9 10

11 12 13

14 15 16 17 18 19

20 21 22 23

24 25 26 27 28 29

30 31 32 33

34 35 36 37 38 39

40 41 42 43

44 45


<!-- Page 25 -->

模型三次调用 get\_weather ，最终获得了满意的结果。

## 4.4 常见问题

问题1：Agent 如何选择工具？

依据 ：工具的 docstring

AI 会根据：

1. 问题内容 2. 每个工具的描述 3. 自动选择最匹配的工具

问题2：Agent 为什么没有调用工具？

原因：

工具的 docstring 不清晰 问题表述不明确 模型认为不需要工具

解决：

问题3：Agent 选错工具？

原因：

多个工具的功能描述相似 @tool def get\_weather(city: str) -> str: """获取指定城市的天气信息""" # ← AI Agent读这个！

...

@tool def calculator(operation: str, a: float, b: float) -> str: """执行基本的数学计算""" # ← AI Agent也读这个！

... 1 2 3 4 5 6 7 8 9

\# ❌ 不好 @tool def tool1(x: str) -> str: """做一些事情""" # 太模糊

\# ✅ 好 @tool def get\_weather(city: str) -> str: """ 获取指定城市的实时天气信息

Args: city: 城市名称，如"北京"、"上海" """ 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15


<!-- Page 26 -->

工具太多导致混淆

解决：

只给必要的工具 工具描述要有明确区分 在 system\_prompt 中说明工具使用场景

问题4：如何知道 Agent 何时完成？

当 AIMessage 不包含 tool\_calls 时：

问题5：Agent 可以调用多少次工具？

默认没有限制，直到得到最终答案。但可能会：

超时 达到 token 限制 模型决定停止

问题6：如何限制工具调用次数？

LangChain 1.0 的 create\_agent 默认使用 LangGraph，可以通过配置限制：

\# 5、Agent的高级用法1：设置Agent名称

\# ✅ 好：只给需要的工具

agent = create\_agent( model=model, tools=\[get\_weather, calculator\] # 2-5 个工具最佳 )

\# ❌ 不好：工具太多

agent = create\_agent( model=model, tools=\[tool1, tool2, ..., tool20\] # 会混淆 ) 1 2 3 4 5 6 7 8 9 10 11

for msg in response\['messages'\]: if isinstance(msg, AIMessage): if hasattr(msg, 'tool\_calls') and msg.tool\_calls:

print("还在调用工具...") else: print("完成！最终答案：", msg.content) 1 2 3 4 5 6

\# 注意：这是高级用法，后续会详细学习

config = &#123; "recursion\_limit": 5 # 最多 5 步 &#125;

response = agent.invoke(input, config=config) 1 2 3 4 5 6


<!-- Page 27 -->

创建Agent时，LangChain允许用户指定其名称

## 5.1 用法

输出

输出的AI Message带有Name信息。

## 5.2 经典使用场景

name 在 Multi-Agent 场景中最常被提及，用于区分不同的 Agent。但它的作用并不局限于多 Agent 编排。在实际工程中，出现如下场景，通常都建议为 Agent 设置一个清晰且稳定的 name 。

1. 流式输出归因

在启用流式输出时，name 可用于 标识当前输出内容来自哪个 Agent 。 from langchain.agents import create\_agent from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os from rich import print as rprint

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") )

agent = create\_agent( model=model, name = "chat\_assistant" )

response = agent.invoke(&#123;"messages": \["你好"\]&#125;)

\# rprint(response)

for msg in response\["messages"\]:

msg.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28

================================ Human Message =================================

你好

================================== Ai Message ================================== Name: chat\_assistant

你好！有什么我可以帮你的吗？ 1

2 3 4

5 6 7


<!-- Page 28 -->

这在多 Agent 协作、Agent 嵌套调用，或前端需要实时展示不同执行主体输出时尤其有用，便于准确区 分 token 或事件的来源。

2. 消息身份标记

设置 name 后，Agent 产生的 AIMessage 会携带对应的name信息 。

这使得系统在 保存会话记录 、 回放执行过程 、 构建审计日志 或 前端展示消息角色 时，能够明确识 别消息的生成者。

3. 调试与trace可读性

在调试、日志分析和链路追踪过程中，name 可以作为 Agent 的稳定标识，帮助开发者 快速判断当前执 行的是哪个 Agent 。

当系统中存在多个能力相近的 Agent，或一个 Agent 被嵌套在更复杂的工作流中时，名称能够显著提升

trace 的可读性 和 问题定位 效率。

4. 组件化封装

在工程实践中，Agent 常被封装为可复用的能力模块，例如检索助手、SQL 助手、报告生成助手等。

为 Agent 设置 name ，有助于在模块注册、运行监控、日志归档和能力复用时保持一致的身份标识。

如果后续需要将该 Agent 进一步作为子图节点、工具能力或子模块接入更复杂系统，也能降低维护和迁 移成本。

5. 前端展示与运行态可观测性

在带有可视化界面的应用中，name 还可以直接作为运行时 展示标识 使用。

例如，在执行面板中显示“当前活跃 Agent”“本轮输出来源”或“调用链路中的执行节点”时，name 能帮助 开发者和用户更直观地理解系统当前的执行状态。

6. 作为稳定的运行时身份标识

从更通用的角度看，name 可以理解为 Agent 在系统中的“ 运行时身份 ID ”。

相比临时性的展示名称，一个稳定、规范的 name 更适合用于 日志检索 、 监控统计 、 链路分析 和 跨模块协作 ，因此在生产环境中通常建议显式设置，而不是依赖默认行为。

## 6、Agent的高级用法2：系统提示词

使用 create\_agent 创建 Agent 时，需传入 模型 和 工具 、可选地传入 系统提示词 。提示词为Agent 提供了任务背景、行为准则和操作指南。

系统指令，即SystemMessage，通过 system\_prompt 设置，定义 Agent 行为。这个参数可以是 str 或者 SystemMessage类型 。

使用建议：

明确说明 Agent 的角色 定义输出格式 说明何时使用工具

比如：

agent = create\_agent( model=model, tools=\[get\_weather\], system\_prompt="""你是天气助手。 1 2 3 4 5


<!-- Page 29 -->

提示词设置有两种方式： 静态设置 和 动态设置 。动态设置需要借助中间件，后续讲解。

举例1：

举例2： 工作流程： 1. 理解用户的城市查询 2. 使用 get\_weather 工具获取数据 3. 简洁清晰地回答

输出格式：

- 天气状况

- 温度

- 注意事项（如有）

""" ) 6 7 8 9 10 11 12 13 14 15 16

from langchain\_tavily import TavilySearch from langchain.agents import create\_agent from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os load\_dotenv(override=True)

\# 1.导入模型

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") )

\# 2.导入工具

web\_search = TavilySearch(max\_results=2)

\# 3.创建Agent

agent = create\_agent( model=model, tools=\[web\_search\], system\_prompt="你是一名多才多艺的智能助手，可以调用工具帮助用户解决问题。" )

\# 4.运行Agent获得结果

result = agent.invoke( &#123;"messages": \[ &#123;"role": "user", "content": "请帮我查询2026年足球世界杯是哪个国家举办的？"&#125; \]&#125; )

print(result\['messages'\]\[-1\].content) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34

1 2026年足球世界杯由\*\*三个国家联合举办\*\*：\*\*加拿大、墨西哥和美国\*\*。

1 from langchain.agents import create\_agent


<!-- Page 30 -->

结果如下： from langchain\_core.messages import SystemMessage from langchain\_core.tools import tool from rich import print as rprint

\# 工具：实现两数相加 @tool def add\_numbers(a: int, b: int) -> str: """计算并返回两个数的和。"""

return f"和为：&#123;a + b&#125;"

\# 创建客服助手Agent

agent = create\_agent( model=model, tools=\[add\_numbers\], # 工具列表 # system\_prompt="你是一个数学助手，解决日常的算术问题"

system\_prompt=SystemMessage(content="你是一个数学助手，解决日常的算术问题") )

response = agent.invoke( &#123;"messages": \[ &#123;"role": "user", "content": "10加上20再加上30是多少？"&#125; \]&#125;, )

rprint(response) # print(response\["messages"\]\[-1\].content) 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28

&#123; 'messages': \[

HumanMessage( content='10加上20再加上30是多少？', additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='bd84f000-da12-450c-aeef-0719afcfecfd' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 22, 'prompt\_tokens': 158, 'total\_tokens': 180, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 31, 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23

24 25 26


<!-- Page 31 -->

'engine\_ttlt\_ms': 106, 'pre\_inference\_ms': 94, 'service\_tbt\_ms': 4, 'service\_ttft\_ms': 282, 'service\_ttlt\_ms': 352, 'total\_duration\_ms': 267, 'user\_visible\_ttft\_ms': 188 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DmKgu0QquKeWrXBncvxCak9zkIkEf', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e88cd-d248-76b0-836c-71c63856787a-0',

tool\_calls=\[ &#123; 'name': 'add\_numbers', 'args': &#123;'a': 10, 'b': 20&#125;, 'id': 'call\_PWuscHI7NFdVbAV9wsMzOWKy', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 158, 'output\_tokens': 22, 'total\_tokens': 180, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ),

ToolMessage( content='和为：30', name='add\_numbers', id='12635dff-6bd8-4325-b64b-bf203d4cacbb',

tool\_call\_id='call\_PWuscHI7NFdVbAV9wsMzOWKy' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 22, 'prompt\_tokens': 194, 'total\_tokens': 216, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82

83


<!-- Page 32 -->

'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 31, 'engine\_ttlt\_ms': 105, 'pre\_inference\_ms': 82, 'service\_tbt\_ms': 4, 'service\_ttft\_ms': 257, 'service\_ttlt\_ms': 336, 'total\_duration\_ms': 269, 'user\_visible\_ttft\_ms': 176 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DmKgvO5dZRkveTKDtLdPF4BObFmdZ', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e88cd-d880-7601-a250-d4ddea91669d-0',

tool\_calls=\[ &#123; 'name': 'add\_numbers', 'args': &#123;'a': 30, 'b': 30&#125;, 'id': 'call\_dZDyMZS1BYRJHdW32uj4z8R8', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 194, 'output\_tokens': 22, 'total\_tokens': 216, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ),

ToolMessage( content='和为：60', name='add\_numbers', id='ffa8b21a-d3fe-4970-bddf-57d3e121f3bf',

tool\_call\_id='call\_dZDyMZS1BYRJHdW32uj4z8R8' ),

AIMessage( content='10加上20再加上30等于 \*\*60\*\*。', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 18, 'prompt\_tokens': 230, 'total\_tokens': 248, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140


<!-- Page 33 -->

举例3： 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 4, 'engine\_ttft\_ms': 41, 'engine\_ttlt\_ms': 115, 'pre\_inference\_ms': 91, 'service\_tbt\_ms': 4, 'service\_ttft\_ms': 294, 'service\_ttlt\_ms': 360, 'total\_duration\_ms': 278, 'user\_visible\_ttft\_ms': 203 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DmKgwNFV9EzDelG0YCsReEfggh4Gg', 'service\_tier': 'default', 'finish\_reason': 'stop', 'logprobs': None &#125;, id='lc\_run--019e88cd-dd3b-7271-80ec-76a8b980a858-0',

tool\_calls=\[\], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 230, 'output\_tokens': 18, 'total\_tokens': 248, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ) \] &#125; 141

142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 164 165 166 167 168 169 170 171 172 173 174

from langchain.agents import create\_agent from langchain.tools import tool from langchain.messages import SystemMessage, HumanMessage

flag = 0

@tool def get\_weather(city: str): """ 天气查询工具

Args: city: 城市名称 """

global flag flag += 1

if flag &lt; 3:

\# raise Exception("暂时无法访问") 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19


<!-- Page 34 -->

输出如下 return "TEMP\_UNAVAILABLE: 天气服务暂时不可用，请稍后重试"

return f"&#123;city&#125;今天天气挺好"

messages = \[ HumanMessage("你好，杭州今天的天气如何？") \]

agent = create\_agent( model=model, tools=\[get\_weather\], system\_prompt=SystemMessage( "你是一个天气助手。" "当工具返回以 'TEMP\_UNAVAILABLE:' 开头的结果时，" "说明是临时故障，不要立即放弃；" "你应再次调用同一个工具，最多重试 3 次。" "如果 3 次后仍失败，再向用户说明服务暂时不可用。" ) )

response = agent.invoke(&#123;"messages": messages&#125;) # print(response) for msg in response\["messages"\]:

msg.pretty\_print() 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43

================================ Human Message =================================

你好，杭州今天的天气如何？

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_1NZMHHj1xByT0Zx7WhiK6AO1) Call ID: call\_1NZMHHj1xByT0Zx7WhiK6AO1 Args: city: 杭州

================================= Tool Message ================================= Name: get\_weather

TEMP\_UNAVAILABLE: 天气服务暂时不可用，请稍后重试

================================== Ai Message ================================== Tool Calls:

get\_weather (call\_Lgfn3Ll8WTJqQRVVwLIzRQnX) Call ID: call\_Lgfn3Ll8WTJqQRVVwLIzRQnX Args: city: 杭州

================================= Tool Message ================================= Name: get\_weather

TEMP\_UNAVAILABLE: 天气服务暂时不可用，请稍后重试

================================== Ai Message ================================== 1

2 3 4

5 6 7 8 9 10

11 12 13 14

15 16 17 18 19 20

21 22 23 24


<!-- Page 35 -->

维度 模型的结构化输出 Agent 结构化输出

操作 对象 作用于 大模型对象 作用于 Agent

解析 时机 每次模型调用 生成 AIMessage 时，进 行解析 仅在 Agent 决定 "任务结束" 并输出最终 答案时解析

数据 流转 模型 结构化对象 模型 工具 反思 ... 结构化对象

绑定 方式 使用 with\_structured\_output 使用 response\_format 参数

适用 场景 单次、确定性 的任务（如提取字段、翻 译、分类） 多步、复杂推理 的任务（如查文档后汇 总报表）

\# 7、Agent的高级用法3：结构化输出

结构化输出是Agent的核心功能之一，它允许Agent以特定、可预测的格式返回数据，而不是传统的自然 语言响应。通过结构化输出，开发者可以直接获得 Pydantic模型 、 JSON对象 或 数据类 等结构化数 据，这些数据能够被应用程序直接使用，无需复杂的解析过程。

## 7.1 模型 vs Agent的结构化输出对比

第06章已经介绍过结构化输出，当时的重点是与 模型对象 的绑定，这里与Agent的结构化输出做对 比：

## 7.2 结构化输出的4种策略

LangChain的create\_agent()函数自动处理结构化输出的全过程。用户只需通过 “response\_format”参 数 设置期望的输出模式（Schema）。

当模型生成结构化数据时，系统会自动捕获、验证并将结果存储在Agent状态的 structured\_response 键中。 Tool Calls: get\_weather (call\_PghYww2kjkigDZK8h6P5Lth0) Call ID: call\_PghYww2kjkigDZK8h6P5Lth0 Args: city: 杭州

================================= Tool Message ================================= Name: get\_weather

杭州今天天气挺好

================================== Ai Message ==================================

杭州今天天气挺好。 25 26 27 28 29 30

31 32 33 34

35 36


<!-- Page 36 -->

create\_agent函数中的response\_format参数支持四种不同的策略设置方式：

### ① ProviderStrategy

使用模型提供商的 原生结构化输出功能 实现结构化输出。

这里所说的“原生结构化输出”指的是大语言模型（LLM）提供商通过其API直接提供的、在模型响应 阶段就强制保证 输出格式符合预定规范 的能力，这种能力能够在模型生成内容的源头确保结构化 准确性。 适用于支持原生结构化输出的模型，比如OpenAI、Anthropic Claude或xAI Grok等。

举例： def create\_agent(

... response\_format: Union\[ ToolStrategy\[StructuredResponseT\], ProviderStrategy\[StructuredResponseT\], type\[StructuredResponseT\], None, \] 1 2 3 4 5 6 7 8

from pydantic import BaseModel, Field from langchain.agents import create\_agent from langchain.agents.structured\_output import ProviderStrategy from langchain.messages import HumanMessage from rich import print as rprint from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

load\_dotenv(override=True)

\# 1.模型初始化

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") ) # 2.Pydantic结构化方式定义

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

\# 3.agent初始化

agent = create\_agent( model=model, response\_format=ProviderStrategy(ContactInfo) )

\# 4.调用

response = agent.invoke(&#123; "messages": \[ 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34


<!-- Page 37 -->

输出

### ② ToolStrategy

对于不支持原生结构化输出的模型，LangChain采用“ToolStrategy”工具调用的方式实现结构化输出。

此策略兼容绝大多数 支持工具调用 的现代模型，其核心原理是动态创建一个" 虚拟工具 "，该工具的输 入参数对应着期望的数据结构。

当模型需要生成最终答案时，系统会引导模型 "调用"这个虚拟工具 ，从而间接产生符合要求的结构化数 据。

举例： HumanMessage("从这段话中抽取结构化信息：小明的邮箱地址为： shkstart@atguigu.com，手机号：12345678912") \] &#125; )

\# rprint(response)

for msg in response\["messages"\]:

msg.pretty\_print() 35

36 37 38 39 40 41 42 43 44

================================ Human Message =================================

从这段话中抽取结构化信息：小明的邮箱地址为：shkstart@atguigu.com，手机号： 12345678912

================================== Ai Message ==================================

&#123;"name":"小明","email":"shkstart@atguigu.com","phone":"12345678912"&#125; 1

2 3

4

5 6

from pydantic import BaseModel from langchain.agents import create\_agent from langchain.agents.structured\_output import ToolStrategy from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

load\_dotenv(override=True)

\# 1.模型初始化

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") )

\# 2.Pydantic结构化方式定义

class ContactInfo(BaseModel): name: str = Field(description="姓名") email: str = Field(description="邮箱") 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21


<!-- Page 38 -->

## ③ type / AutoStrategy

官方没有在参数列表或官方文档列出这种策略，但阅读源码可以看到。

当我们直接传入一个定义类型时，LangChain会自动包装为AutoStrategy，触发 自动选择策略 ：如果 模型支持原生结构化输出（如OpenAI、Anthropic Claude或xAI Grok），则优先使用

ProviderStrategy；否则使用ToolStrategy。

举例1： phone: str = Field(description="电话")

\# 3.工具的定义（根据需要定义） @tool def search\_tool(query: str) -> str: """这是一个搜索引擎。当大模型发现给定的上下文里缺少必要的联系人信息， 需要去互联网上查询时，才会调用这个工具。 """

return f"搜索结果: 未找到关于 '&#123;query&#125;' 的更多额外信息。"

\# 3.agent初始化

agent = create\_agent( model=model, tools=\[search\_tool\], response\_format=ToolStrategy(ContactInfo) )

result = agent.invoke(&#123; "messages": \[&#123;"role": "user", "content": "联系人信息: John Doe, john@atguigu.com, (010) 56253825"&#125;\] &#125;)

\# print(result)

print(result\["structured\_response"\]) 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40

41 42 43 44

1 name='John Doe' email='john@atguigu.com' phone='(010) 56253825'

ResponseFormat = ToolStrategy\[SchemaT\] | ProviderStrategy\[SchemaT\] | AutoStrategy\[SchemaT\] """Union type for all supported response format strategies.""" 1

2

from langchain.agents.structured\_output import AutoStrategy from pydantic import BaseModel, Field from langchain.agents import create\_agent

class ContactInfo(BaseModel): """联系人信息"""

name: str = Field(description="姓名") email: str = Field(description="邮箱") phone: str = Field(description="电话")

agent = create\_agent( model=model, response\_format=AutoStrategy(ContactInfo) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15


<!-- Page 39 -->

输出

特别注意：在LangChain 1.0及以上版本中，直接传递模式（如response\_format=ContactInfo）不再支 持，必须显式使用ToolStrategy或ProviderStrategy。（经过测试，目前LangChain 1.2版本还可使 用）。

举例2：

## ④ None

默认配置，表示不以结构化输出，以 自然语言 响应用户问题。

总结：

在实际大模型Agent开发场景中，如果使用到了结构化输出，推荐使用 “ToolStrategy”策略 ，所以后续 重点介绍这种策略方式结构化输出。 )

result = agent.invoke(&#123; "messages": \[&#123;"role": "user", "content": "联系人信息: John Doe, john@atguigu.com, (010) 56253825"&#125;\] &#125;)

\# print(result)

print(result\["structured\_response"\]) 16 17 18 19

20 21 22 23

1 name='John Doe' email='john@atguigu.com' phone='(010) 56253825'

from pydantic import BaseModel, Field from langchain.agents import create\_agent

class ContactInfo(BaseModel): """联系人信息"""

name: str = Field(description="姓名") email: str = Field(description="邮箱") phone: str = Field(description="电话")

agent = create\_agent( model=model, response\_format=ContactInfo # Auto-selects ProviderStrategy )

result = agent.invoke(&#123; "messages": \[&#123;"role": "user", "content": "联系人信息: John Doe, john@atguigu.com, (010) 56253825"&#125;\] &#125;)

\# print(result)

print(result\["structured\_response"\]) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17

18 19 20 21

1 name='John Doe' email='john@atguigu.com' phone='(010) 56253825'


<!-- Page 40 -->

## 7.3 ToolStrategy使用详解

ToolStrategy通过 工具调用 （Tool Calling/Function Calling）实现结构化输出，所以LangChain会在 消息列表末尾 追加一条ToolMessage ，让整个链路完整。但实际上没有实际的工具执行，这是一条伪 消息。

ToolStrategy适用于任何支持工具调用的现代模型。

ToolStrategy的配置包含三个主要参数：

schema（必需参数）：与提供商策略的schema参数功能一致，支持 Pydantic模型 、 TypedDict 、 JSON Schema 、 数据类(@dataclass) ，同时还支持联合类型 Union\[类型1, 类型 2\] （允许模型根据输入内容选择最匹配的数据结构）。 tool\_message\_content（可选参数）：用于自定义生成结构化输出时，会话历史中记录的提示信 息。默认使用展示输出数据的标准响应语句。 handle\_errors（可选参数）：用于指定数据校验失败时的重试策略， 默认值为True 。

### 7.3.1 结构化输出：schema参数

下面演示四种Schema进行结构化输出代码实现。

提前说明：因为涉及到不同的Schema在不同模型供应商下表现的支持力度不同（上一章有说明，这里 提供了两个模型供应商，大家自己选择）

使用CloseAI平台的模型：

使用OpenRouter平台的模型（使用梯子）： class ToolStrategy(Generic\[SchemaT\]): schema: type\[SchemaT\] tool\_message\_content: str | None handle\_errors: Union\[bool, str, type\[Exception\], tuple\[type\[Exception\],

...\], Callable\[\[Exception\], str\]\] 1 2 3 4

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

from langchain\_openrouter import ChatOpenRouter from dotenv import load\_dotenv import os 1 2 3


<!-- Page 41 -->

输出模式1：Pydantic类型

Pydantic类型的Schema支持数据验证，是优先推荐使用的方式。

举例1：

输出 load\_dotenv(override=True)

OPENROUTER\_API\_KEY = os.getenv("OPENROUTER\_API\_KEY") OPENROUTER\_API\_BASE = os.getenv("OPENROUTER\_API\_BASE")

model = ChatOpenRouter( model="openai/gpt-5.4-mini", api\_key=OPENROUTER\_API\_KEY, base\_url=OPENROUTER\_API\_BASE, ) 4 5 6 7 8 9 10 11 12 13 14

from pydantic import BaseModel, Field from langchain.agents.structured\_output import ToolStrategy from langchain.agents import create\_agent from langchain.messages import HumanMessage

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

agent = create\_agent( model=model, response\_format=ToolStrategy(ContactInfo) )

response = agent.invoke(&#123; "messages": \[

HumanMessage("从这段话中抽取结构化信息：小明的邮箱地址为： songhk@atguigu.com，手机号：12345678912") \] &#125; )

for msg in response\["messages"\]:

msg.pretty\_print()

\# print(response\["structured\_response"\]) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20

21 22 23 24 25 26 27 28

================================ Human Message =================================

从这段话中抽取结构化信息：小明的邮箱地址为：songhk@atguigu.com，手机号： 12345678912

================================== Ai Message ================================== 1

2 3

4


<!-- Page 42 -->

观察日志可知，这种方式将结构化信息作为 伪工具传递 ，显然使用了Function Calling方法。

举例2： Tool Calls: ContactInfo (call\_0ULr5y5MWny1wAgv2JXLDDyO) Call ID: call\_0ULr5y5MWny1wAgv2JXLDDyO Args: name: 小明 email: songhk@atguigu.com phone: 12345678912

================================= Tool Message ================================= Name: ContactInfo

Returning structured response: name='小明' email='songhk@atguigu.com' phone='12345678912' 5 6 7 8 9 10 11 12

13 14 15

from langchain\_core.messages import SystemMessage from pydantic import BaseModel, Field from typing import Literal from langchain.agents import create\_agent from langchain.agents.structured\_output import ToolStrategy from langchain.tools import tool from rich import print as rprint

\# 定义工具 @tool(parse\_docstring=True) def search\_customer\_database(query: str) -> str: """ 在客户数据库中搜索信息

Args: query (str): 客户查询字符串，例如 "张三" 或 "李四"

Returns: str: 客户记录字符串，包含客户姓名、等级、最近购买日期和累计消费 """ # 模拟数据库查询结果 if "张三" in query.lower():

return "客户记录：张三，VIP客户，最近购买日期：2026-01-15，累计消费： $15,000"

elif "李四" in query.lower(): return "客户记录：李四，普通客户，最近购买日期：2025-12-20，累计消费：$3,200" else: return f"关于客户&#123;query&#125;，无记录"

@tool(parse\_docstring=True) def send\_email(customer: str) -> str: """ 发送感谢邮件

Args: customer (str): 客户名称，例如 "张三" 或 "李四"

Returns: str: 确认消息，包含已发送的客户名称 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23

24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39


<!-- Page 43 -->

注意：

1. 如果是结构化输出，在系统提示词中最后提示结构化输出结果，如果提示词中先结构化输出结果 （Agent已经执行完成），可能会导致一些工具不会再被调用。 2. 系统提示词中最后加入“未找到用户”时的处理提示，避免程序一直调用工具尝试查找对应用户信 息。 """

return f"已向 &#123;customer&#125; 发送感谢邮件"

\# 定义Pydantic Schema

class CustomerAnalysis(BaseModel): """客户分析报告"""

customer\_name: str = Field(None, description="客户姓名") customer\_tier: Literal\["潜在客户", "普通客户", "VIP客户", "流失风险"\] = Field("潜在客户",description="客户等级,只能是潜在客户、普通客户、VIP客户或流失风险") recent\_activity: str = Field(None, description="最近活动") spending\_level: Literal\["低", "中", "高"\] = Field(None, description="消费 水平")

send\_email: bool = Field(False, description="是否已发送感谢邮件")

\# 创建智能体

agent = create\_agent( model=model, system\_prompt=SystemMessage(content="" "请分析指定客户的情况：" "1. 先搜索客户数据库了解最新情况 " "2. 如果是VIP客户，则发送感谢邮件 " "3. 基于搜索结果生成结构化分析报告 " "4. 如果用户提问与客户记录无关或找不到客户 信息，则返回空对象，不发送感谢邮件" ),

tools=\[search\_customer\_database, send\_email\], response\_format=ToolStrategy(CustomerAnalysis) )

\# 执行分析

result = agent.invoke(&#123; "messages": \[&#123;"role": "user", "content": "请分析客户张三"&#125;\]

\# "messages": \[&#123;"role": "user","content": "请分析客户李四"&#125;\] # "messages": \[&#123;"role": "user","content": "请分析客户王五"&#125;\] # "messages": \[&#123;"role": "user","content": "今天天气如何"&#125;\] &#125;)

\# 处理结果 # rprint(result)

if "structured\_response" in result:

analysis = result\["structured\_response"\] print(analysis) 40 41 42 43 44 45 46 47 48

49 50

51 52 53 54 55 56 57 58 59 60 61 62

63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81

customer\_name='张三' customer\_tier='VIP客户' recent\_activity='最近购买日期： 2026-01-15' spending\_level='高' send\_email=True 1


<!-- Page 44 -->

输出模式2：TypedDict类型

TypedDict 允许为字典对象定义固定的键名和对应的 值类型 ，是 带有类型提示的字典结构 。具体的：

1. TypedDict字段定义采用 Annotated\[类型, 默认值, "描述"\]格式 2. 可选字段使用 Optional包装，默认值在 Annotated 中指定 3. TypedDict 不支持运行时验证。

举例1：

from typing import TypedDict, Annotated from langchain.agents.structured\_output import ToolStrategy from langchain.agents import create\_agent from langchain.messages import HumanMessage

class ContactInfo(TypedDict): """用户的联系方式"""

name: Annotated\[str, ..., "用户姓名"\] email: Annotated\[str, ..., "用户邮箱地址"\] phone: Annotated\[str, ..., "用户的手机号"\]

agent = create\_agent( model=model, response\_format=ToolStrategy(ContactInfo) )

response = agent.invoke(&#123; "messages": \[

HumanMessage("从这段话中抽取结构化信息：小明的邮箱地址为： songhk@atguigu.com，手机号：12345678912") \] &#125; )

for msg in response\["messages"\]:

msg.pretty\_print()

\# print(response\["structured\_response"\]) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20

21 22 23 24 25 26 27 28

================================ Human Message =================================

从这段话中抽取结构化信息：小明的邮箱地址为：songhk@atguigu.com，手机号： 12345678912

================================== Ai Message ================================== Tool Calls: ContactInfo (call\_cyte01flJ8pJnPcsq7Gkb5V7) Call ID: call\_cyte01flJ8pJnPcsq7Gkb5V7 Args: name: 小明 email: songhk@atguigu.com phone: 12345678912

================================= Tool Message ================================= Name: ContactInfo 1

2 3

4

5 6 7 8 9 10 11 12

13


<!-- Page 45 -->

举例2： Returning structured response: &#123;'name': '小明', 'email': 'songhk@atguigu.com', 'phone': '12345678912'&#125; 14 15

from langchain\_core.messages import SystemMessage from typing import Literal, Optional from langchain.agents import create\_agent from langchain.agents.structured\_output import ToolStrategy from langchain.tools import tool

\# 定义工具 @tool(parse\_docstring=True) def search\_customer\_database(query: str) -> str: """ 在客户数据库中搜索信息

Args: query (str): 客户查询字符串，例如 "张三" 或 "李四"

Returns: str: 客户记录字符串，包含客户姓名、等级、最近购买日期和累计消费 """ # 模拟数据库查询结果 if "张三" in query.lower():

return "客户记录：张三，VIP客户，最近购买日期：2026-01-15，累计消费： $15,000"

elif "李四" in query.lower(): return "客户记录：李四，普通客户，最近购买日期：2025-12-20，累计消费：$3,200" else: return f"关于客户&#123;query&#125;，无记录"

@tool(parse\_docstring=True) def send\_email(customer: str) -> str: """ 发送感谢邮件

Args: customer (str): 客户名称，例如 "张三" 或 "李四"

Returns: str: 确认消息，包含已发送的客户名称 """

return f"已向 &#123;customer&#125; 发送感谢邮件"

\# 使用 TypedDict 定义客户分析报告 Schema

class CustomerAnalysis(TypedDict): """客户分析报告"""

customer\_name: Annotated\[Optional\[str\], None, "客户姓名"\] customer\_tier: Annotated\[Literal\["潜在客户", "普通客户", "VIP客户", "流失风 险"\], "潜在客户", "客户等级"\]

recent\_activity: Annotated\[Optional\[str\], None, "最近活动"\] 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22

23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47

48


<!-- Page 46 -->

输出模式3：JsonSchema类型

JSON Schema是提供一个标准的 JSON Schema 字典来定义结构。适合需要与多种编程语言交互或进行 复杂数据约束定义的场景。

举例1： spending\_level: Annotated\[Optional\[Literal\["低", "中", "高"\]\], None, "消费 水平"\]

send\_email: Annotated\[bool, False, "是否已发送感谢邮件"\]

\# 创建智能体

agent = create\_agent( model=model, system\_prompt=SystemMessage(content="" "请分析指定客户的情况：" "1. 先搜索客户数据库了解最新情况 " "2. 如果是VIP客户，则发送感谢邮件 " "3. 基于搜索结果生成结构化分析报告 " "4. 如果用户提问与客户记录无关或找不到客户 信息，则返回空对象，不发送感谢邮件" ),

tools=\[search\_customer\_database, send\_email\], response\_format=ToolStrategy(CustomerAnalysis) )

\# 执行分析

result = agent.invoke(&#123; "messages": \[&#123;"role": "user", "content": "请分析客户张三"&#125;\]

\# "messages": \[&#123;"role": "user","content": "请分析客户李四"&#125;\] # "messages": \[&#123;"role": "user","content": "请分析客户王五"&#125;\] # "messages": \[&#123;"role": "user","content": "今天天气如何"&#125;\] &#125;)

\# 处理结果 # print("result:", result) if "structured\_response" in result:

analysis = result\["structured\_response"\] print(analysis) 49

50 51 52 53 54 55 56 57 58 59 60 61

62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79

&#123;'customer\_name': '张三', 'customer\_tier': 'VIP客户', 'recent\_activity': '最近购买日期：2026-01-15，累计消费：$15,000', 'spending\_level': '高', 'send\_email': True&#125; 1

from langchain.agents import create\_agent from langchain.messages import HumanMessage

json\_schema = &#123; "title": "ContactInfo", "description": "用户的联系方式", "type": "object", "properties": &#123; "name": &#123; 1 2 3 4 5 6 7 8 9 10


<!-- Page 47 -->

输出 "description": "用户姓名", "type": "string" &#125;, "email": &#123; "description": "用户邮箱地址", "type": "string" &#125;, "phone": &#123; "description": "用户的手机号", "type": "string" &#125; &#125;, "required": \[ "name", "email", "phone" \] &#125;

agent = create\_agent( model=model, response\_format=ToolStrategy(json\_schema) )

response = agent.invoke( &#123; "messages": \[

HumanMessage("从这段话中抽取结构化信息：小明的邮箱地址为： songhk@atguigu.com，手机号：12345678912") \] &#125; )

for msg in response\["messages"\]:

msg.pretty\_print()

\# print(response\["structured\_response"\]) 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38

39 40 41 42 43 44 45 46

================================ Human Message =================================

从这段话中抽取结构化信息：小明的邮箱地址为：songhk@atguigu.com，手机号： 12345678912

================================== Ai Message ================================== Tool Calls: ContactInfo (call\_4Q8JPgCttdnV9AHZEpNgSyuM) Call ID: call\_4Q8JPgCttdnV9AHZEpNgSyuM Args: name: 小明 email: songhk@atguigu.com phone: 12345678912

================================= Tool Message ================================= Name: ContactInfo 1

2 3

4

5 6 7 8 9 10 11 12

13


<!-- Page 48 -->

举例2： Returning structured response: &#123;'name': '小明', 'email': 'songhk@atguigu.com', 'phone': '12345678912'&#125; 14 15

from langchain\_core.messages import SystemMessage from typing import Literal, Optional from langchain.agents import create\_agent from langchain.agents.structured\_output import ToolStrategy from langchain.tools import tool

\# 定义工具 @tool(parse\_docstring=True) def search\_customer\_database(query: str) -> str: """ 在客户数据库中搜索信息

Args: query (str): 客户查询字符串，例如 "张三" 或 "李四"

Returns: str: 客户记录字符串，包含客户姓名、等级、最近购买日期和累计消费 """ # 模拟数据库查询结果 if "张三" in query.lower():

return "客户记录：张三，VIP客户，最近购买日期：2026-01-15，累计消费： $15,000"

elif "李四" in query.lower(): return "客户记录：李四，普通客户，最近购买日期：2025-12-20，累计消费： $3,200"

else: return f"关于客户&#123;query&#125;，无记录"

@tool(parse\_docstring=True) def send\_email(customer: str) -> str: """ 发送感谢邮件

Args: customer (str): 客户名称，例如 "张三" 或 "李四"

Returns: str: 确认消息，包含已发送的客户名称 """

return f"已向 &#123;customer&#125; 发送感谢邮件"

\# 定义 JSON Schema 替代 Pydantic 模型

customer\_analysis\_schema = &#123; "title": "CustomerAnalysis", "type": "object", "description": "客户分析报告", "properties": &#123; "customer\_name": &#123; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22

23 24

25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49


<!-- Page 49 -->

"type": "string", "default": "", "description": "客户姓名" &#125;, "customer\_tier": &#123; "type": "string", "enum": \["潜在客户", "普通客户", "VIP客户", "流失风险"\], "default": "潜在客户", "description": "客户等级" &#125;, "recent\_activity": &#123; "type": "string", "default": "", "description": "最近活动" &#125;, "spending\_level": &#123; "type": "string", "enum": \["低", "中", "高"\], "default": "低", "description": "消费水平" &#125;, "send\_email": &#123; "type": "boolean", "default": False, "description": "是否已发送感谢邮件" &#125; &#125;, # 所有字段都是必须输出的 "required": \["customer\_name", "customer\_tier", "recent\_activity", "spending\_level"\] &#125;

\# 创建智能体

agent = create\_agent( model=model, system\_prompt=SystemMessage(content="" "请分析指定客户的情况：" "1. 先搜索客户数据库了解最新情况 " "2. 如果是VIP客户，则发送感谢邮件 " "3. 基于搜索结果生成结构化分析报告 " "4. 如果用户提问与客户记录无关或找不到客 户信息，则返回空对象，不发送感谢邮件" ),

tools=\[search\_customer\_database, send\_email\], response\_format=ToolStrategy(customer\_analysis\_schema) )

\# 执行分析

result = agent.invoke(&#123; "messages": \[&#123;"role": "user", "content": "请分析客户张三"&#125;\]

\# "messages": \[&#123;"role": "user","content": "请分析客户李四"&#125;\] # "messages": \[&#123;"role": "user","content": "请分析客户王五"&#125;\] # "messages": \[&#123;"role": "user","content": "今天天气如何"&#125;\] &#125;)

\# 处理结果 # print("result:", result) if "structured\_response" in result: 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78

79 80 81 82 83 84 85 86 87 88 89

90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105


<!-- Page 50 -->

注意以上代码中定义json\_schema的时候指定的title, description, type, properties, required是遵循

JSON Schema 规范的标准关键字，是固定写法。具体细节在第06章2.3节已经介绍过了。

输出模式4：@dataclass类型

@dataclass是Python 3.7引入的一个装饰器，用于简化数据存储类的定义。

举例1： analysis = result\["structured\_response"\] print(analysis) 106 107

&#123;'customer\_name': '张三', 'customer\_tier': 'VIP客户', 'recent\_activity': '最近购买日期：2026-01-15，累计消费：$15,000', 'spending\_level': '高', 'send\_email': True&#125; 1

from dataclasses import dataclass from langchain.agents import create\_agent from langchain.messages import HumanMessage

@dataclass

class ContactInfo: """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

agent = create\_agent( model=model, response\_format=ToolStrategy(ContactInfo) )

response = agent.invoke( &#123; "messages": \[

HumanMessage("从这段话中抽取结构化信息：小明的邮箱地址为： songhk@atguigu.com，手机号：12345678912") \] &#125; )

for msg in response\["messages"\]:

msg.pretty\_print()

\# print(response\["structured\_response"\]) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21

22 23 24 25 26 27 28 29

================================ Human Message =================================

从这段话中抽取结构化信息：小明的邮箱地址为：songhk@atguigu.com，手机号： 12345678912

================================== Ai Message ================================== Tool Calls: ContactInfo (call\_3MRoBpJHDaoYB6jK7plgW1YF) 1

2 3

4

5 6


<!-- Page 51 -->

举例2： Call ID: call\_3MRoBpJHDaoYB6jK7plgW1YF Args: name: 小明 email: songhk@atguigu.com phone: 12345678912

================================= Tool Message ================================= Name: ContactInfo

Returning structured response: ContactInfo(name='小明',

email='songhk@atguigu.com', phone='12345678912') 7 8 9 10 11 12

13 14 15

from langchain\_core.messages import SystemMessage from pydantic import BaseModel, Field from typing import Literal from langchain.agents import create\_agent from langchain.agents.structured\_output import ToolStrategy from langchain.tools import tool

\# 定义工具 @tool(parse\_docstring=True) def search\_customer\_database(query: str) -> str: """ 在客户数据库中搜索信息

Args: query (str): 客户查询字符串，例如 "张三" 或 "李四"

Returns: str: 客户记录字符串，包含客户姓名、等级、最近购买日期和累计消费 """ # 模拟数据库查询结果 if "张三" in query.lower():

return "客户记录：张三，VIP客户，最近购买日期：2026-01-15，累计消费： $15,000"

elif "李四" in query.lower(): return "客户记录：李四，普通客户，最近购买日期：2025-12-20，累计消费：$3,200" else: return f"关于客户&#123;query&#125;，无记录"

@tool(parse\_docstring=True) def send\_email(customer: str) -> str: """ 发送感谢邮件

Args: customer (str): 客户名称，例如 "张三" 或 "李四"

Returns: str: 确认消息，包含已发送的客户名称 """

return f"已向 &#123;customer&#125; 发送感谢邮件" 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23

24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42


<!-- Page 52 -->

多schema联合模式

ToolStrategy允许指定多个类型“ Union\[类型1, 类型2\] ”这种写法，LLM能够根据输入文本的内容，智能 地选择 最合适的一个 数据模型（Schema）来生成结构化输出，但是最终会只有一种类型输出。

适用于根据不同输入内容，生成不同的结构化输出的场景，但是底层工具转换结构化输出只会转换成一 种结构化类型输出。 # 使用Dataclass定义Schema @dataclass

class CustomerAnalysis: """客户分析报告"""

customer\_name: str = Field(None, description="客户姓名") customer\_tier: Literal\["潜在客户", "普通客户", "VIP客户", "流失风险"\] = Field("潜在客户",

description="客户等级,只能是潜在客户、普通客户、VIP客户或流失风险")

recent\_activity: str = Field(None, description="最近活动") spending\_level: Literal\["低", "中", "高"\] = Field(None, description="消费 水平")

send\_email: bool = Field(False, description="是否已发送感谢邮件")

\# 创建智能体

agent = create\_agent( model=model, system\_prompt=SystemMessage(content="" "请分析指定客户的情况：" "1. 先搜索客户数据库了解最新情况 " "2. 如果是VIP客户，则发送感谢邮件 " "3. 基于搜索结果生成结构化分析报告 " "4. 如果用户提问与客户记录无关或找不到客户 信息，则返回空对象，不发送感谢邮件" ),

tools=\[search\_customer\_database, send\_email\], response\_format=ToolStrategy(CustomerAnalysis) )

\# 执行分析

result = agent.invoke(&#123; "messages": \[&#123;"role": "user", "content": "请分析客户张三"&#125;\]

\# "messages": \[&#123;"role": "user","content": "请分析客户李四"&#125;\] # "messages": \[&#123;"role": "user","content": "请分析客户王五"&#125;\] # "messages": \[&#123;"role": "user","content": "今天天气如何"&#125;\] &#125;)

\# 处理结果 # print("result:", result) if "structured\_response" in result:

analysis = result\["structured\_response"\] print(analysis) 43 44 45 46 47 48 49

50

51 52

53 54 55 56 57 58 59 60 61 62 63 64

65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82

CustomerAnalysis(customer\_name='张三', customer\_tier='VIP客户',

recent\_activity='最近购买日期：2026-01-15', spending\_level='高', send\_email=True) 1


<!-- Page 53 -->

输出 from pydantic import BaseModel, Field from typing import Union from langchain.agents import create\_agent from langchain.agents.structured\_output import ToolStrategy from langchain.messages import HumanMessage

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

class EventInfo(BaseModel): """事件详情"""

event\_name: str = Field(description="事件名称") date: str = Field(description="事件发生日期")

agent = create\_agent( model=model, response\_format=ToolStrategy( Union\[ContactInfo, EventInfo\] ) )

response = agent.invoke( &#123; "messages": \[

HumanMessage("从这段话中抽取结构化信息：小明的邮箱地址为： shkstart@atguigu.com，手机号：12345678912") \] &#125; )

for msg in response\["messages"\]:

msg.pretty\_print()

print(response\["structured\_response"\]) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29

30 31 32 33 34 35 36 37

================================ Human Message =================================

从这段话中抽取结构化信息：小明的邮箱地址为：shkstart@atguigu.com，手机号： 12345678912

================================== Ai Message ================================== Tool Calls: ContactInfo (call\_teJAkORKANUHugePT4Flnrut) Call ID: call\_teJAkORKANUHugePT4Flnrut Args: name: 小明 email: shkstart@atguigu.com phone: 12345678912

================================= Tool Message ================================= 1

2 3

4

5 6 7 8 9 10 11 12


<!-- Page 54 -->

继续：

输出

### 7.3.2 自定义工具消息：tool\_message\_content参数

如果采用ToolStrategy策略处理结构化输出时，LangChain会在消息列表末尾追加一条

Tool\_message，让整个链路完整。但实际上没有实际的工具执行，这是一条伪消息。

我们可以通过ToolStrategy的 tool\_message\_content 参数定制其消息内容，将指定的内容写入对话历 史的提示信息，这样做的好处如下：

1. 在最终用户可见的对话流中，使用 更自然的消息 替代原始数据。 2. 用简短的确认信息替代可能很长的数据块， 减少token消耗 。

举例： Name: ContactInfo

Returning structured response: name='小明' email='shkstart@atguigu.com' phone='12345678912' name='小明' email='shkstart@atguigu.com' phone='12345678912' 13 14 15

16

response = agent.invoke( &#123; "messages": \[

HumanMessage("从这段话中抽取结构化信息：2026年高考报名人数突破1200万") \] &#125; )

for msg in response\["messages"\]:

msg.pretty\_print()

print(response\["structured\_response"\]) 1 2 3 4 5 6 7 8 9 10 11 12

================================ Human Message =================================

从这段话中抽取结构化信息：2026年高考报名人数突破1200万

================================== Ai Message ================================== Tool Calls: EventInfo (call\_BrkVCSmkMZqWthLaW3sDaOzr) Call ID: call\_BrkVCSmkMZqWthLaW3sDaOzr Args: event\_name: 高考报名人数突破1200万 date: 2026年

================================= Tool Message ================================= Name: EventInfo

Returning structured response: event\_name='高考报名人数突破1200万' date='2026年'

event\_name='高考报名人数突破1200万' date='2026年' 1

2 3 4

5 6 7 8 9 10 11

12 13 14

15


<!-- Page 55 -->

当不设置 tool\_message\_content时，模型收到的 ToolMessage里就包含了像 &#123;'name': '张三', 'email':

'zhangsan@email.com'... ...&#125; 这样的具体数据。当设置了tool\_message\_content时，模型收到的 ToolMessage只是一个预定义的确认信息，如“ 格式化输出成功！ ”。这种方式节省了上下文窗口的令牌 消耗，并且让对话流对最终用户更友好。

说明： 无论 tool\_message\_content如何设置，成功提取的结构化数据最终都会正确存入

result\["structured\_response"\] 返回，自定义消息仅影响对话历史中的一条记录。

举例：

默认情况

输出 from pydantic import BaseModel, Field from langchain.agents.structured\_output import ToolStrategy from langchain.agents import create\_agent from langchain.messages import HumanMessage from rich import print as rprint

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

agent = create\_agent( model=model, response\_format=ToolStrategy(ContactInfo) )

response = agent.invoke(&#123; "messages": \[

HumanMessage("从这段话中抽取结构化信息：小明的邮箱地址为： songhk@atguigu.com，手机号：12345678912") \] &#125; )

rprint(response) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21

22 23 24 25 26

&#123; 'messages': \[

HumanMessage( content='从这段话中抽取结构化信息：小明的邮箱地址为： songhk@atguigu.com，手机号：12345678912', additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='cee8f1fc-fb73-43b0-827f-3c7db875b21f' ),

AIMessage( content='', additional\_kwargs=&#123;&#125;, response\_metadata=&#123; 'model\_name': 'openai/gpt-5.4-mini-20260317', 'id': 'gen-1780468963-yh9c7lZAjqiNoxJJwr5f', 1 2 3 4

5 6 7 8 9 10 11 12 13 14


<!-- Page 56 -->

自定义tool\_message\_content 'created': 1780468963, 'object': 'chat.completion', 'finish\_reason': 'tool\_calls', 'logprobs': None, 'model\_provider': 'openrouter' &#125;, id='lc\_run--019e8c38-53c3-7801-9c2d-073587f3aea5-0',

tool\_calls=\[ &#123; 'name': 'ContactInfo', 'args': &#123;'name': '小明', 'email': 'songhk@atguigu.com', 'phone': '12345678912'&#125;, 'id': 'call\_qPF7AApZBYkhS8Lv5DuXWYtr', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 91, 'output\_tokens': 35, 'total\_tokens': 126, 'input\_token\_details': &#123;'cache\_read': 0, 'cache\_creation': 0&#125;, 'output\_token\_details': &#123;'reasoning': 0&#125; &#125; ),

ToolMessage( content="Returning structured response: name='小明' email='songhk@atguigu.com' phone='12345678912'", name='ContactInfo', id='3d644146-3292-4817-b3e0-fffced5b55f1',

tool\_call\_id='call\_qPF7AApZBYkhS8Lv5DuXWYtr' ) \], 'structured\_response': ContactInfo(name='小明',

email='songhk@atguigu.com', phone='12345678912') &#125; 15 16 17 18 19 20 21 22 23 24 25

26 27 28 29 30 31 32 33 34 35

36 37 38 39 40

41 42 43 44 45 46

47

from pydantic import BaseModel, Field from langchain.agents.structured\_output import ToolStrategy from langchain.agents import create\_agent from langchain.messages import HumanMessage from rich import print as rprint

class ContactInfo(BaseModel): """用户的联系方式"""

name: str = Field(description="用户姓名") email: str = Field(description="用户邮箱地址") phone: str = Field(description="用户的手机号")

agent = create\_agent( model=model, response\_format=ToolStrategy(ContactInfo,tool\_message\_content="已成功抽取 信息") 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16


<!-- Page 57 -->

输出 )

response = agent.invoke(&#123; "messages": \[

HumanMessage("从这段话中抽取结构化信息：小明的邮箱地址为： songhk@atguigu.com，手机号：12345678912") \] &#125; )

rprint(response) 17 18 19 20 21

22 23 24 25 26

&#123; 'messages': \[

HumanMessage( content='从这段话中抽取结构化信息：小明的邮箱地址为： songhk@atguigu.com，手机号：12345678912', additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='189ac7ea-a632-4391-ab01-dba014fe8e89' ),

AIMessage( content='', additional\_kwargs=&#123;&#125;, response\_metadata=&#123; 'model\_name': 'openai/gpt-5.4-mini-20260317', 'id': 'gen-1780469017-pHgxPoxhnVjrXf30SKgy', 'created': 1780469017, 'object': 'chat.completion', 'finish\_reason': 'tool\_calls', 'logprobs': None, 'model\_provider': 'openrouter' &#125;, id='lc\_run--019e8c39-26df-7bb3-afb1-19cda137f52a-0',

tool\_calls=\[ &#123; 'name': 'ContactInfo', 'args': &#123;'name': '小明', 'email': 'songhk@atguigu.com', 'phone': '12345678912'&#125;, 'id': 'call\_3WLGnyP5fjHRcBe5JjJX3eIa', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 91, 'output\_tokens': 35, 'total\_tokens': 126, 'input\_token\_details': &#123;'cache\_read': 0, 'cache\_creation': 0&#125;, 'output\_token\_details': &#123;'reasoning': 0&#125; &#125; ),

ToolMessage( content='已成功抽取信息', 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25

26 27 28 29 30 31 32 33 34 35

36 37 38 39 40


<!-- Page 58 -->

### 7.3.3 错误处理：handle\_errors参数

受限于模型能力，大模型输出的内容可能并 不符合格式要求 ，ToolStrategy通过其 handle\_errors参 数 提供了结构化过程错误处理策略，以下是主要的几种方式及其用途：

handle\_errors=True： LangChain默认方式 ， 捕获所有异常 ，并使用LangChain 内置的、信 息明确的 错误消息模板 提示模型重试，确保最终能得到符合预定格式的有效数据。适用于大多数 希望自动处理错误的通用场景。 handle\_errors=False：关闭自动重试机制，任何异常都会 直接抛出 ，会 中断程序 运行。 handle\_errors="自定义字符串"：捕获所有异常，但使用开发者 预设的固定字符串 作为错误消 息。适用于需要统一、友好的用户提示，或进行特定业务引导的场景。 handle\_errors=ExceptionType：仅 捕获指定类型(如ValueError) 或元组中的异常类型并进行重 试， 其他异常直接抛出 。适用于需要 精准控制 ，只对特定错误进行重试的场景。

handle\_errors=callable：灵活性最高的方式，使用开发者 自定义的函数来处理异常 ，可根据不 同的异常类型返回差异化的提示信息。适用于需要复杂、精细化错误处理的场景。

情况1：设置为True/False/固定字符串

设计思路：模型对于单条信息的格式化输出请求，输出了多个工具调用请求。也称为多结构化输出错 误。 name='ContactInfo', id='0db7198c-edc2-4401-a09f-13aca5a7d3ae',

tool\_call\_id='call\_3WLGnyP5fjHRcBe5JjJX3eIa' ) \], 'structured\_response': ContactInfo(name='小明',

email='songhk@atguigu.com', phone='12345678912') &#125; 41 42 43 44 45 46

47

from pydantic import BaseModel, Field from typing import Union from langchain.agents import create\_agent from langchain.agents.structured\_output import ToolStrategy from rich import print as rprint

class ContactInfo(BaseModel): """个人联系信息"""

name: str = Field(description="姓名") email: str = Field(description="电子邮箱")

class EventDetails(BaseModel): """活动详情"""

event\_name: str = Field(description="活动名称") date: str = Field(description="活动日期")

agent = create\_agent( model=model, response\_format=ToolStrategy( Union\[ContactInfo, EventDetails\], tool\_message\_content="提取完成！", handle\_errors=True #handle\_errors="请检查输入数据" 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25


<!-- Page 59 -->

1）handle\_errors设置为True

运行后结果如下：

模型接收到错误反馈后，再次生成新的调用请求，直至成功或达到内部的最大重试次数。

ToolStrategy中自定义的tool\_message\_content控制的是成功后的消息内容，不影响错误消息内容。

2）handle\_errors设置为False

运行后结果如下：

3）handle\_errors设置为“请检查输入数据”

运行后结果如下： ) )

result = agent.invoke(&#123; "messages": \[&#123; "role": "user", "content": f"请提取以下文本中内容：姓名：张三，电子邮箱：

zhang3@atguigu.com，活动名称：公司年会，活动日期：2026-07-15" &#125;\] &#125;)

rprint(result)

\# for msg in result\["messages"\]: # msg.pretty\_print() # # report\_data = result\["structured\_response"\] # print(report\_data) 26 27 28 29 30 31 32

33 34 35 36 37 38 39 40 41 42

MultipleStructuredOutputsError: Model incorrectly returned multiple

structured responses (ContactInfo, EventDetails) when only one is expected. During task with name 'model' and id 'db9a512a-d2a9-f6e4-0051- fc5703dcb9c0' 1

2

&#125; &#123; 'messages': \[

HumanMessage( 1 2 3 4

![page 59](../public/images/langchain/07-agents/image-008.png)


<!-- Page 60 -->

content='请提取以下文本中内容：姓名：张三，电子邮箱： zhang3@atguigu.com，活动名称：公司年会，活动日期： 2026-07-15',

additional\_kwargs=&#123;&#125;, response\_metadata=&#123;&#125;, id='fc016142-2bba-4d7d-ae9d-a049d89339bb' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 71, 'prompt\_tokens': 208, 'total\_tokens': 279, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 33, 'engine\_ttlt\_ms': 276, 'pre\_inference\_ms': 88, 'service\_tbt\_ms': 3, 'service\_ttft\_ms': 375, 'service\_ttlt\_ms': 609, 'total\_duration\_ms': 531, 'user\_visible\_ttft\_ms': 288 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DmaeBotSr05l6BGYZkf2AfZiXCW4j', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e8c75-b72e-7121-8492-c4850c549ba7-0',

tool\_calls=\[ &#123; 'name': 'ContactInfo', 'args': &#123;'name': '张三', 'email': 'zhang3@atguigu.com'&#125;, 'id': 'call\_NBLcCvMstWj1CK8PiOJ3yH4Z', 'type': 'tool\_call' &#125;, &#123; 'name': 'EventDetails', 'args': &#123;'event\_name': '公司年会', 'date': '2026-07- 15'&#125;, 'id': 'call\_74mfheDESm2LsUcO2SpC9rRD', 'type': 'tool\_call' 5

6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25

26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50

51 52 53 54 55 56

57 58


<!-- Page 61 -->

&#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 208, 'output\_tokens': 71, 'total\_tokens': 279, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ),

ToolMessage( content='请检查输入数据', name='ContactInfo', id='e4c86dc2-c481-489b-b47a-a3a4a1c6fc17',

tool\_call\_id='call\_NBLcCvMstWj1CK8PiOJ3yH4Z' ),

ToolMessage( content='请检查输入数据', name='EventDetails', id='d7675b23-eb5e-4bc4-adcc-7a1d82399edf',

tool\_call\_id='call\_74mfheDESm2LsUcO2SpC9rRD' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 71, 'prompt\_tokens': 303, 'total\_tokens': 374, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 31, 'engine\_ttlt\_ms': 254, 'pre\_inference\_ms': 79, 'service\_tbt\_ms': 4, 'service\_ttft\_ms': 414, 'service\_ttlt\_ms': 623, 'total\_duration\_ms': 636, 'user\_visible\_ttft\_ms': 335 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DmaeCOCB5Uxpn7FAtTGpNOPsBgSZm', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96

97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115


<!-- Page 62 -->

&#125;, id='lc\_run--019e8c75-c0c0-76f1-95cb-a350fc846794-0',

tool\_calls=\[ &#123; 'name': 'ContactInfo', 'args': &#123;'name': '张三', 'email': 'zhang3@atguigu.com'&#125;, 'id': 'call\_jlVDo6MSOODjW3S6qQ2Rks47', 'type': 'tool\_call' &#125;, &#123; 'name': 'EventDetails', 'args': &#123;'event\_name': '公司年会', 'date': '2026-07- 15'&#125;, 'id': 'call\_0yyMPD4ff2P5BlB7tZP1g3lX', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 303, 'output\_tokens': 71, 'total\_tokens': 374, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ),

ToolMessage( content='请检查输入数据', name='ContactInfo', id='8fc7e28a-c20a-459b-a1cf-4975561d6037',

tool\_call\_id='call\_jlVDo6MSOODjW3S6qQ2Rks47' ),

ToolMessage( content='请检查输入数据', name='EventDetails', id='620c3d86-ff48-4af4-aa81-07370d56c548',

tool\_call\_id='call\_0yyMPD4ff2P5BlB7tZP1g3lX' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 71, 'prompt\_tokens': 398, 'total\_tokens': 469, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 4, 'engine\_ttft\_ms': 46, 116 117 118 119 120 121

122 123 124 125 126 127

128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 164 165 166 167

168 169 170


<!-- Page 63 -->

'engine\_ttlt\_ms': 310, 'pre\_inference\_ms': 128, 'service\_tbt\_ms': 3, 'service\_ttft\_ms': 487, 'service\_ttlt\_ms': 687, 'total\_duration\_ms': 571, 'user\_visible\_ttft\_ms': 359 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DmaeDvP6HV3Zn4eEv5fRqEXV92Nhy', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e8c75-c65d-7d42-881f-3557838a3f03-0',

tool\_calls=\[ &#123; 'name': 'ContactInfo', 'args': &#123;'name': '张三', 'email': 'zhang3@atguigu.com'&#125;, 'id': 'call\_o935XfYmmwgt5ZimBJVg8fS7', 'type': 'tool\_call' &#125;, &#123; 'name': 'EventDetails', 'args': &#123;'event\_name': '公司年会', 'date': '2026-07- 15'&#125;, 'id': 'call\_loG60u2yeX3cSToqvEwjG4DI', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 398, 'output\_tokens': 71, 'total\_tokens': 469, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ),

ToolMessage( content='请检查输入数据', name='ContactInfo', id='6a5dc8d1-1a9f-4934-83a2-6dc037296b69',

tool\_call\_id='call\_o935XfYmmwgt5ZimBJVg8fS7' ),

ToolMessage( content='请检查输入数据', name='EventDetails', id='fc8b46e9-cfb9-42cb-b92f-97c650f91937',

tool\_call\_id='call\_loG60u2yeX3cSToqvEwjG4DI' ),

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, 171 172 173 174 175 176 177 178 179 180 181 182 183 184 185 186 187 188 189 190 191 192

193 194 195 196 197 198

199 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 220 221 222 223 224 225 226


<!-- Page 64 -->

response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 29, 'prompt\_tokens': 493, 'total\_tokens': 522, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 4, 'engine\_ttft\_ms': 39, 'engine\_ttlt\_ms': 166, 'pre\_inference\_ms': 126, 'service\_tbt\_ms': 5, 'service\_ttft\_ms': 405, 'service\_ttlt\_ms': 525, 'total\_duration\_ms': 414, 'user\_visible\_ttft\_ms': 279 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-DmaeF5dnz4cKcsowkMwqaysAyy4s2', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e8c75-cce4-7403-81f6-dbd0cd24ce63-0',

tool\_calls=\[ &#123; 'name': 'ContactInfo', 'args': &#123;'name': '张三', 'email': 'zhang3@atguigu.com'&#125;, 'id': 'call\_FXgGHA6Q2eYrXIqtyp7rLb37', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 493, 'output\_tokens': 29, 'total\_tokens': 522, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ),

ToolMessage( content='提取完成！', name='ContactInfo', id='ff4ca4b0-eec0-485a-972b-4fc07fb0f799',

tool\_call\_id='call\_FXgGHA6Q2eYrXIqtyp7rLb37' ) 227 228 229 230 231 232 233 234 235 236 237 238

239 240 241 242 243 244 245 246 247 248 249 250 251 252 253 254 255 256 257 258 259 260 261 262 263

264 265 266 267 268 269 270 271 272 273 274 275 276 277 278 279 280 281 282


<!-- Page 65 -->

以上代码中注意如下几点：

1. ToolStrategy允许指定多个类型“Union\[ContactInfo, EventDetails\]”这种写法，但是最终只会转换 成一种结构化类型输出。

2. 当ToolStrategy通过“Union\[ContactInfo, EventDetails\]”指定多个类型时，在内部调用生成结构化 类型工具会报错。此时：

handle\_errors=True（默认值）开始发挥作用，系统会生成一个ToolMessage，明确告诉 LLM“Error: Model incorrectly returned multiple structured responses (ContactInfo, EventDetails) when only one is expected.”，大模型收到这个精准的反馈后，会重新进行推 理，最终选择并输出一个最符合要求的Schema。 如果handle\_errors 设置为False，执行代码过程直接报错。 3. 当格式化输出有错误时，Agent内部会进行工具调用重试，直到符合要求格式化输出前， 可能会进 行多次重试 。

情况2：设置为指定异常类型

默认情况下，LangChain会处理结构化输出处理时抛出的两类异常：

1. MultipleStructuredOutputsError

多结构化输出错误，当返回的工具调用请求数量大于1时，抛出该异常，默认情况下LangChain会拦截异 常并提醒模型重试。

2. StructuredOutputValidationError

输出结构化验证错误，当输出格式不符合结构化要求时，抛出上述异常。

默认情况下LangChain会拦截该异常并自动重试。 \], 'structured\_response': ContactInfo(name='张三',

email='zhang3@atguigu.com') &#125; 283 284

285

from pydantic import BaseModel, Field from typing import Union from langchain.agents import create\_agent from langchain.agents.structured\_output import ToolStrategy,

StructuredOutputValidationError, MultipleStructuredOutputsError from rich import print as rprint

class ContactInfo(BaseModel): """个人联系信息"""

name: str = Field(description="姓名") email: str = Field(description="电子邮箱")

class EventDetails(BaseModel): """活动详情"""

event\_name: str = Field(description="活动名称") date: str = Field(description="活动日期")

agent = create\_agent( model=model, response\_format=ToolStrategy( Union\[ContactInfo, EventDetails\], tool\_message\_content="提取完成！", 1 2 3 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23


<!-- Page 66 -->

输出如下：

情况3：设置为自定义错误处理函数

指定异常处理函数并返回字符串时，LangChain会在遇到异常时自动重试并将异常处理函数的返回值作 为ToolMessage的内容。

我们也可以选择在异常处理函数中抛出异常。 handle\_errors= (MultipleStructuredOutputsError,StructuredOutputValidationError) # handle\_errors=(StructuredOutputValidationError) ) )

result = agent.invoke(&#123; "messages": \[&#123; "role": "user", "content": f"请提取以下文本中内容：姓名：张三，电子邮箱：

zhang3@atguigu.com，活动名称：公司年会，活动日期：2026-07-15" &#125;\] &#125;)

rprint(result) 24

25 26 27 28 29 30 31 32

33 34 35 36 37

from pydantic import BaseModel, Field from typing import Union from langchain.agents import create\_agent 1 2 3

<!-- Page 67 -->

handle\_errors指定自定义错误处理，运行后结果如下： from langchain.agents.structured\_output import ToolStrategy,

StructuredOutputValidationError, MultipleStructuredOutputsError from rich import print as rprint

\# 自定义错误处理函数 def custom\_error\_handler(error: Exception) -> str: """自定义错误处理器"""

error\_str = str(error)

print(f"捕获到错误类型：&#123;type(error).\_\_name\_\_&#125;") print(f"错误详情：&#123;error\_str&#125;")

if isinstance(error, StructuredOutputValidationError):

return "数据格式有误，请检查字段是否符合要求。" elif isinstance(error, MultipleStructuredOutputsError): return "检测到多个响应，请选择最相关的一个进行返回。" else: return f"Error: &#123;error\_str&#125;"

class ContactInfo(BaseModel): """个人联系信息"""

name: str = Field(description="姓名") email: str = Field(description="电子邮箱")

class EventDetails(BaseModel): """活动详情"""

event\_name: str = Field(description="活动名称") date: str = Field(description="活动日期")

agent = create\_agent( model=model, response\_format=ToolStrategy( Union\[ContactInfo, EventDetails\], tool\_message\_content="提取完成！", handle\_errors=custom\_error\_handler ) )

result = agent.invoke(&#123; "messages": \[&#123; "role": "user", "content": f"请提取以下文本中内容：姓名：张三，电子邮箱：

zhang3@atguigu.com，活动名称：公司年会，活动日期：2026-07-15" &#125;\] &#125;)

rprint(result) 4

5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47

48 49 50 51 52

![page 67](../public/images/langchain/07-agents/image-009.png)


<!-- Page 68 -->

\# 8、Agent的高级用法4：流式输出及模式

## 8.1 流式输出的说明

通过 invoke 调用Agent时，内部可能经历多次调用，长时间看不到调用情况，用户体验不好，可以通 过 流式调用 （渐进式显示输出）优化用户体验， 实时显示 Agent 运行过程中的更新。特别是在处理

LLM 延迟时尤其有效。

流式输出好处：

大型语言模型生成完整响应通常需要几秒钟时间，对于长输出可能达到10-20 秒，用户期望即时反 馈， 流式传输让等待过程更加可控 。 相比非流式传输需要用户长时间等待完整响应，流式传输可以立即显示文字逐渐出现的效果， 大 幅降低用户的等待焦虑 。

设置方式：

通过“ agent.stream(stream\_mode=指定模式) ”来指定。具体模式有：values、updates（默认）、

messages、custom、checkpoints、tasks、debug。

## 8.2 具体的输出模式

### 8.2.1 values输出模式

当 stream\_mode 设置为values模式时，每个步骤执行后，都会输出完整的状态信息，适用于每一步都 要获取完整状态、状态持久化场景。

举例：

from langchain.agents import create\_agent from langchain.tools import tool from typing import Dict, Any from rich import print as rprint

@tool def query\_customer\_data(customer\_id: str) -> Dict\[str, Any\]: """ 查询客户基本信息

Args: customer\_id: 客户ID，用于唯一标识客户 1 2 3 4 5 6 7 8 9 10 11 12 13

![page 68](../public/images/langchain/07-agents/image-010.png)


<!-- Page 69 -->

代码运行后示意结果如下： Returns: 包含客户基本信息的字典，如姓名、等级、加入日期等 """ # 模拟数据库查询

return &#123;"name": "张三","level": "VIP","join\_date": "2023-01-15"&#125;

@tool def check\_order\_history(customer\_id: str) -> Dict\[str, Any\]: """ 查询客户订单历史

Args: customer\_id: 客户ID，用于唯一标识客户

Returns: 包含客户订单历史的字典，如总订单数、总花费等 """

return &#123;"total\_orders": 15,"total\_spent": 25800.00&#125;

@tool def get\_current\_promotions() -> Dict\[str, Any\]: """ 获取当前可用促销活动

Returns: 包含当前可用促销活动的字典，如活动名称、有效日期等 """

return &#123; "promotions": \["老用户优惠", "会员专属折扣"\], "valid\_until": "2027-01-31" &#125;

\# 创建客户服务Agent

customer\_service\_agent = create\_agent( model=model, tools=\[query\_customer\_data, check\_order\_history, get\_current\_promotions\] )

for chunk in customer\_service\_agent.stream(

&#123;"messages": \[&#123;"role": "user","content": "查询客户ID为 CUST123456 的个 人信息、历史订单和可用优惠"&#125;\]&#125;,

stream\_mode="values" ):

rprint(chunk) print("-" \* 50) 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58

59 60 61 62


<!-- Page 70 -->

### 8.2.2 updates输出模式

这种模式就是默认模式。该模式中，每个步骤执行后，只增量更新状态中发生变化的内容，用于监控

Agent 执行进度，例如观察Agent决定调用工具、工具执行结果等步骤。

代码如下：

运行结果如下：

### 8.2.3 messages输出模式

该模式中会输出流式返回的Token以及相关的元数据（如：来自哪个节点），可以用在实现类似

ChatGPT 的打字机效果场景，为聊天机器人等交互式应用提供最佳的实时体验。

代码如下： # 其他工具代码同上，保持不变 # ... ... for chunk in customer\_service\_agent.stream( &#123;"messages": \[&#123;"role": "user","content": "查询客户ID为 CUST123456 的完整 信息和可用优惠"&#125;\]&#125;,

stream\_mode="updates" ):

rprint(chunk) print("-" \* 50) 1 2 3 4

5 6 7 8

\# 其他工具代码同上，保持不变 # ... ... for chunk in customer\_service\_agent.stream( &#123;"messages": \[&#123;"role": "user","content": "查询客户ID为 CUST123456 的完 整信息和可用优惠"&#125;\]&#125;,

stream\_mode="messages" ):

print(chunk) print("-" \* 50)

\# print(chunk\[0\].content,end="",flush=True) 1 2 3 4

5 6 7 8 9 10

<!-- Page 71 -->

运行结果如下：

### 8.2.4 tasks输出模式

该模式会输出当前task任务开始和结束的时间，包含任务的结果和错误信息，该模式用于监控任务的生 命周期。

代码如下：

运行结果如下：

### 8.2.5 debug输出模式

该模式与tasks模式类似，比task模式多输出任务步骤、时间戳、task类型（task/task\_result），该模式 用于调试、监控task任务的生命周期。

代码如下： # 其他工具代码同上，保持不变 # ... ... for chunk in customer\_service\_agent.stream( &#123;"messages": \[&#123;"role": "user","content": "查询客户ID为 CUST123456 的完整 信息和可用优惠"&#125;\]&#125;,

stream\_mode="tasks" ):

print(chunk) print("-" \* 50) 1 2 3 4

5 6 7 8

<!-- Page 72 -->

运行结果如下：

## 8.2.6 checkpoints输出模式

该模式中，每当检查点（checkpoint）被创建时会触发输出，输出包含检查点中的状态，用于需要状态 持久化、工作流恢复或分布式执行跟踪的高级场景。

代码案例如下： # 其他工具代码同上，保持不变 # ... ... for chunk in customer\_service\_agent.stream( &#123;"messages": \[&#123;"role": "user","content": "查询客户ID为 CUST123456 的完整 信息和可用优惠"&#125;\]&#125;,

stream\_mode="debug" ):

print(chunk) print("-" \* 50) 1 2 3 4

5 6 7 8

from langgraph.checkpoint.memory import InMemorySaver

\# 其他工具代码同上，保持不变 # ... ... # 1. 创建内存检查点存储

checkpointer = InMemorySaver()

\# 2. 创建Agent

customer\_service\_agent = create\_agent( model=model, tools=\[query\_customer\_data, check\_order\_history, get\_current\_promotions\], checkpointer=checkpointer # 启用检查点 )

\# 3. 创建唯一的会话ID

config = &#123;"configurable": &#123;"thread\_id": "session01"&#125;&#125;

\# 4. 调用Agent

checkpoint\_count = 0

\# 使用checkpoints模式进行流式监控 for chunk in customer\_service\_agent.stream( &#123;"messages": \[&#123;"role": "user","content": "查询客户ID为 CUST123456 的完 整信息和可用优惠"&#125;\]&#125;, 1 2 3 4 5 6 7 8 9 10 11

12 13 14 15 16 17 18 19 20 21 22 23

![page 72](../public/images/langchain/07-agents/image-011.png)


<!-- Page 73 -->

运行结果如下，每次输出都会将相关MESSAGE追加到values.messages中。

## 8.2.7 custom输出模式

开发者通过 get\_stream\_writer 在工具或节点内部 自定义发送的数据 ，用于 输出 业务逻辑相关的进 度信息（如“已处理10/100条记录”）、自定义日志或指标。

举例：生成销售报告和库存报告Agent config=config, stream\_mode="checkpoints" ):

checkpoint\_count += 1 print(f"检查点 #&#123;checkpoint\_count&#125;") print(chunk) print("-" \* 50) 24 25 26 27 28 29 30

from langchain.agents import create\_agent from langgraph.config import get\_stream\_writer from langchain.tools import tool import time

@tool def generate\_sales\_report() -> str: """生成销售报告"""

writer = get\_stream\_writer()

writer(&#123;"type": "生成销售报告", "message": "开始生成销售报告"&#125;)

\# 模拟数据处理 for i in range(1, 4):

time.sleep(0.5) writer(&#123;"type": "生成销售报告","message": f"生成销售报告进度百分比：&#123;i \* 25&#125;%"&#125;)

writer(&#123;"type": "生成销售报告", "message": "报告生成完成"&#125;)

return f"销售报告：总收入150万元，同比增长12%" 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

17 18 19 20 21 22

![page 73](../public/images/langchain/07-agents/image-012.png)


<!-- Page 74 -->

运行结果如下：

## 8.3 流式输出模式总结

如下是LangChain Agent输出模式对比： @tool def generate\_inventory\_report() -> str: """生成库存报告"""

writer = get\_stream\_writer() writer("开始库存分析...") time.sleep(0.5) writer("检查当前库存量...") time.sleep(0.5) writer("生成库存报告...")

return "当前库存量为10000件，库存充足，无异常"

\# 创建报告生成agent

reporting\_agent = create\_agent( model=model, tools=\[generate\_sales\_report, generate\_inventory\_report\] )

for chunk in reporting\_agent.stream( &#123;"messages": \[&#123;"role": "user","content": "生成销售报告和库存报告"&#125;\]&#125;,

stream\_mode="custom" ):

print(chunk) print("-" \* 50) 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47

&#123;'type': '生成销售报告', 'message': '开始生成销售报告'&#125;

-------------------------------------------------- 开始库存分析...

-------------------------------------------------- &#123;'type': '生成销售报告', 'message': '生成销售报告进度百分比：25%'&#125;

-------------------------------------------------- 检查当前库存量...

-------------------------------------------------- &#123;'type': '生成销售报告', 'message': '生成销售报告进度百分比：50%'&#125;

-------------------------------------------------- 生成库存报告...

-------------------------------------------------- &#123;'type': '生成销售报告', 'message': '生成销售报告进度百分比：75%'&#125;

-------------------------------------------------- &#123;'type': '生成销售报告', 'message': '报告生成完成'&#125;

-------------------------------------------------- 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16


<!-- Page 75 -->

模式 输出内容 使用场景

values 每个步骤执行后，都会输出完整的状态 信息 适用于每一步都要获取完整状态、状 态持久化场景

updates（默 认） 每个步骤执行后，只增量更新状态中发 生变化的内容 用于监控Agent 执行进度，例如观察 Agent决定调用工具、工具执行结果 等步骤

messages 输出流式返回的Token以及相关的元数 据（如：来自哪个节点model/tool） 实现类似ChatGPT 的打字机效果，为 聊天机器人等交互式应用提供最佳的 实时体验

tasks 输出当前task任务开始和结束的时间， 包含任务的结果和错误信息 该模式用于监控任务的生命周期

debug 与tasks模式类似，比task模式多输出 任务步骤、时间戳、task类型 （task/task\_result） 该模式用于调试、监控task任务的生 命周期

checkpoints 当检查点（checkpoint）被创建时会 触发输出，输出包含检查点中的状态 用于需要状态持久化、工作流恢复或 分布式执行跟踪的高级场景

custom 通过get\_stream\_writer在工具或节点 内部自定义发送的数据 用于输出业务逻辑相关的进度信息 （如“已处理10/100条记录”）、自定 义日志或指标

我们可以根据不同的目标来选择不同的输出模式。例如：

实现 实时对话交互 ，优先选择messages模式；

观察Agent的 思考与执行步骤 ，优先选择updates模式； 需要查看 每一步状态 优先选择values/tasks/debug模式； 在工具执行时 输出自定义业务 日志优先选择custom模式。

此外，以上这些模式还可以组合使用，例如，可以同时指定 stream\_mode=\[“tasks”，“updates”\] ，这 样在同一个循环里 既能 查看Agent task任务执行内容， 又能 显示Agent每步的更新。

举例：

\# 其他工具代码同上，保持不变 # ... ... # 创建客户服务Agent customer\_service\_agent = create\_agent( model=model, tools=\[query\_customer\_data, check\_order\_history, get\_current\_promotions\] )

for stream\_mode, chunk in customer\_service\_agent.stream( &#123;"messages": \[&#123;"role": "user","content": "查询客户ID为 CUST123456 的完 整信息和可用优惠"&#125;\]&#125;,

stream\_mode=\["tasks", "updates"\] ):

print(f"当前流模式: &#123;stream\_mode&#125;, 当前数据: &#123;chunk&#125;") print("-" \* 50) 1 2 3 4 5 6 7 8 9 10 11

12 13 14 15


<!-- Page 76 -->

当指定多模式后，可以通过“ for stream\_mode, chunk in customer\_service\_agent.stream... ”来遍历 dict，dict的key(stream\_mode)是执行模式，value(chunk)是该模式输出的结果。代码运行输出结果如 下：

\# 9、实战：多功能智能助手

项目需求：开发一个多功能智能助手，支持：

1. 天气查询：查询城市天气 2. 数学计算：复杂数学运算 3. 时间查询：获取当前时间、日期计算 4. 货币转换：多种货币之间转换 5. 信息搜索：搜索产品、新闻等信息

## 9.1 模型的初始化

## 9.2 工具的定义

\# 1、模型的初始化 import os from dotenv import load\_dotenv from langchain.chat\_models import init\_chat\_model

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

\# 模型的初始化

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=os.getenv("CLOSEAI\_API\_KEY"), base\_url=os.getenv("CLOSEAI\_BASE\_URL") ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

\# ==================== 工具定义 ==================== from langchain\_core.tools import tool import math from datetime import datetime, timedelta

@tool 1 2 3 4 5 6

![page 76](../public/images/langchain/07-agents/image-013.png)


<!-- Page 77 -->

def get\_weather(city: str) -> str: """获取指定城市的实时天气信息

支持中国主要城市的天气查询

Args: city: 城市名称，如"北京"、"上海"、"深圳"等

Returns: 包含温度、天气状况、空气质量的详细信息

Examples: get\_weather("北京") 返回 "多云，15-22℃，空气质量良" """

weather\_db = &#123; "北京": "多云，15-22℃，空气质量良，湿度 45%", "上海": "晴天，18-25℃，空气质量优，湿度 60%", "深圳": "小雨，22-28℃，空气质量优，湿度 75%", "成都": "阴天，16-23℃，空气质量良，湿度 70%", "杭州": "晴天，17-24℃，空气质量优，湿度 55%", "广州": "多云，21-29℃，空气质量良，湿度 72%" &#125;

result = weather\_db.get(city) if result:

return f"&#123;city&#125;：&#123;result&#125;" else: return f"抱歉，暂不支持查询&#123;city&#125;的天气信息。当前支持：北京、上海、深圳、成 都、杭州、广州"

@tool def calculator(expression: str) -> str: """执行数学计算

支持基本运算符（+、-、\*、/、\*\*）和常用数学函数

Args: expression: 数学表达式，可以包含：

- 基本运算：2 + 3, 10 \* 5, 100 / 4

- 幂运算：2 \*\* 10

- 函数：sqrt(16), abs(-5), pow(2, 3)

Returns: 计算结果或错误信息

Examples: calculator("2 + 3 \* 4") 返回 "14" calculator("sqrt(16)") 返回 "4.0" """

try: # 安全的数学运算环境

safe\_functions = &#123; "sqrt": math.sqrt, "pow": pow, "abs": abs, "round": round, "sin": math.sin, "cos": math.cos, 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34

35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63


<!-- Page 78 -->

"tan": math.tan, "log": math.log, "pi": math.pi, "e": math.e &#125;

result = eval(expression, &#123;"\_\_builtins\_\_": &#123;&#125;&#125;, safe\_functions) return f"&#123;expression&#125; = &#123;result&#125;" except Exception as e: return f"计算出错：&#123;str(e)&#125;\\n提示：请检查表达式格式，支持的函数有 sqrt, abs, pow, sin, cos, tan, log"

@tool def get\_time\_info(query\_type: str = "current") -> str: """获取时间相关信息

Args: query\_type: 查询类型

- "current": 当前时间

- "date": 今天日期

- "tomorrow": 明天日期

- "yesterday": 昨天日期

- "weekday": 星期几

Returns: 时间信息字符串

Examples: get\_time\_info("current") 返回 "2025年1月25日 14:30:25" get\_time\_info("weekday") 返回 "星期六" """

now = datetime.now()

if query\_type == "current":

return now.strftime("当前时间：%Y年%m月%d日 %H:%M:%S") elif query\_type == "date": return now.strftime("今天是：%Y年%m月%d日") elif query\_type == "tomorrow": tomorrow = now + timedelta(days=1)

return tomorrow.strftime("明天是：%Y年%m月%d日") elif query\_type == "yesterday": yesterday = now - timedelta(days=1) return yesterday.strftime("昨天是：%Y年%m月%d日") elif query\_type == "weekday": weekdays = \["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"\]

return f"今天是&#123;weekdays\[now.weekday()\]&#125;" else: return f"不支持的查询类型：&#123;query\_type&#125;。支持：current, date, tomorrow, yesterday, weekday"

@tool def convert\_currency(amount: float, from\_curr: str, to\_curr: str) -> str: """货币转换工具 支持主要货币之间的实时汇率转换

Args: amount: 金额数值 64 65 66 67 68 69 70 71 72 73

74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107

108 109 110

111 112 113 114 115 116 117 118


<!-- Page 79 -->

from\_curr: 源货币代码（CNY/USD/EUR/GBP/JPY/HKD）

to\_curr: 目标货币代码（CNY/USD/EUR/GBP/JPY/HKD）

Returns: 转换结果

Examples: convert\_currency(100, "CNY", "USD") 返回 "100 CNY = 14.00 USD" """ # 汇率表（相对于 CNY）

exchange\_rates = &#123; "CNY": 1.0, # 人民币

"USD": 0.14, # 美元

"EUR": 0.13, # 欧元

"GBP": 0.11, # 英镑

"JPY": 20.8, # 日元

"HKD": 1.09 # 港币 &#125;

\# 货币名称

currency\_names = &#123; "CNY": "人民币", "USD": "美元", "EUR": "欧元",

"GBP": "英镑", "JPY": "日元", "HKD": "港币" &#125;

from\_curr = from\_curr.upper()

to\_curr = to\_curr.upper()

if from\_curr not in exchange\_rates:

return f"不支持的源货币：&#123;from\_curr&#125;。支持的货币：CNY, USD, EUR, GBP, JPY, HKD" if to\_curr not in exchange\_rates:

return f"不支持的目标货币：&#123;to\_curr&#125;。支持的货币：CNY, USD, EUR, GBP, JPY, HKD"

\# 转换逻辑：先转为 CNY，再转为目标货币

cny\_amount = amount / exchange\_rates\[from\_curr\]

result\_amount = cny\_amount \* exchange\_rates\[to\_curr\]

from\_name = currency\_names\[from\_curr\]

to\_name = currency\_names\[to\_curr\]

return f"&#123;amount&#125; &#123;from\_name&#125;（&#123;from\_curr&#125;）= &#123;result\_amount:.2f&#125; &#123;to\_name&#125;（&#123;to\_curr&#125;）"

@tool def search\_info(keyword: str, category: str = "all") -> str: """搜索各类信息

Args: keyword: 搜索关键词

category: 搜索分类

- "product": 搜索产品

- "news": 搜索新闻

- "all": 搜索所有

Returns: 搜索结果 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 147 148

149 150

151 152 153 154 155 156 157 158 159

160 161 162 163 164 165 166 167 168 169 170 171 172 173


<!-- Page 80 -->

\# 9.3 agent的创建

""" # 模拟数据库

products = &#123; "手机": "iPhone 15 (¥5999), 小米14 (¥3999), 华为Mate60 (¥6999)",

"笔记本": "MacBook Pro (¥12999), ThinkPad X1 (¥9999), 华为MateBook (¥7999)", "耳机": "AirPods Pro (¥1999), Sony WH-1000XM5 (¥2499)" &#125;

news = &#123; "AI": "1. GPT-5 即将发布 2. AI 芯片市场增长 30% 3. 新AI法规出台",

"科技": "1. 量子计算新突破 2. 6G 技术测试 3. 新能源汽车销量创新高" &#125;

results = \[\]

if category in \["product", "all"\]:

for key, value in products.items():

if keyword in key:

results.append(f"【产品】&#123;key&#125;：&#123;value&#125;")

if category in \["news", "all"\]:

for key, value in news.items():

if keyword in key or keyword in value:

results.append(f"【新闻】&#123;key&#125; 相关：&#123;value&#125;")

if results:

return "\\n".join(results) else: return f"未找到关于 '&#123;keyword&#125;' 的&#123;category&#125;信息" 174 175 176 177 178

179 180 181 182 183 184 185 186 187 188 189 190 191 192 193 194 195 196 197 198 199 200 201 202 203

from langchain.agents import create\_agent

class SmartAssistant: """多功能智能助手""" def \_\_init\_\_(self):

\# 初始化模型

self.model = model

\# 工具列表

self.tools = \[ get\_weather, calculator, get\_time\_info, convert\_currency, search\_info \]

\# 系统提示词

system\_prompt = """你是一个多功能智能助手，可以帮助用户：

🌤 查询天气：使用 get\_weather 工具 🔢 数学计算：使用 calculator 工具 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23


<!-- Page 81 -->

## 9.4 主程序

⏰ 时间查询：使用 get\_time\_info 工具 货币转换：使用 convert\_currency 工具 🔍 信息搜索：使用 search\_info 工具

重要提示： 1. 仔细阅读用户问题，确定需要使用哪个工具 2. 如果需要多个工具，按顺序调用 3. 总是用友好、专业的语气回答 4. 如果工具返回了数据，要用通俗易懂的语言解释给用户 5. 如果无法完成任务，诚实地告诉用户原因

请始终使用中文回答。"""

\# ✅ 创建 agent

self.agent = create\_agent( model=self.model, tools=self.tools, system\_prompt=system\_prompt )

\# 对话历史

self.messages = \[\]

def chat(self, user\_input: str) -> str: """对话接口""" # 添加用户消息

self.messages.append(&#123;"role": "user", "content": user\_input&#125;)

\# 调用 agent

result = self.agent.invoke(&#123;"messages": self.messages&#125;)

\# 更新消息历史

self.messages = result\["messages"\]

\# 返回最后一条 AI 消息 for msg in reversed(self.messages): if msg.type == "ai" and msg.content:

return msg.content

return "抱歉，我无法处理这个请求。"

def reset(self): """重置对话历史"""

self.messages = \[\] 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68

\# ==================== 主程序 ====================

def main():

assistant = SmartAssistant()

print("=" \* 40) print("🤖 多功能智能助手（LangChain 1.2）") print("=" \* 40) print("\\n我可以帮你：") 1 2 3 4 5 6 7 8 9


<!-- Page 82 -->

输出： print(" 🌤 查询天气") print(" 🔢 数学计算") print(" ⏰ 时间查询") print("   货币转换") print(" 🔍 信息搜索") print("\\n输入 'quit' 退出，输入 'reset' 重置对话\\n")

demos = \[ "北京今天天气怎么样？", "帮我算一下 (25 + 17) \* 3", "现在几点了？", "100 美元等于多少人民币？" \]

for demo in demos:

print(f"👤 &#123;demo&#125;") response = assistant.chat(demo) print(f"🤖 &#123;response&#125;\\n")

\# 重置对话

assistant.reset()

\# 交互模式

print("=" \* 40) print("💬 进入交互模式") print("=" \* 40)

while True: user\_input = input("\\n👤 你: ")

if user\_input.lower() == 'quit':

print("再见！👋") break

if user\_input.lower() == 'reset':

assistant.reset() print("✅ 对话已重置") continue

if not user\_input.strip():

continue

\# 调用助手

response = assistant.chat(user\_input) print(f"🤖 助手: &#123;response&#125;")

if \_\_name\_\_ == "\_\_main\_\_":

main() 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57

======================================== 🤖 多功能智能助手（LangChain 1.2）

========================================

我可以帮你： 🌤 查询天气 1 2 3 4 5 6


<!-- Page 83 -->

🔢 数学计算 ⏰ 时间查询 货币转换 🔍 信息搜索

输入 'quit' 退出，输入 'reset' 重置对话

👤 北京今天天气怎么样？ 🤖 北京今天天气是：\*\*多云，15–22℃\*\*，\*\*空气质量良\*\*，湿度 \*\*45%\*\*。 整体来说比较适合外出，建议穿\*\*轻薄外套\*\*会更舒服。

👤 帮我算一下 (25 + 17) \* 3 🤖 计算结果是：\*\*126\*\*。

👤 现在几点了？ 🤖 现在是：\*\*2026年06月03日 19:45:40\*\*。

👤 100 美元等于多少人民币？ 🤖 \*\*100 美元（USD）约等于 714.29 人民币（CNY）\*\*。

======================================== 💬 进入交互模式

======================================== 再见！👋 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30
