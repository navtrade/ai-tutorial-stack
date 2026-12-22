> 尚硅谷 LangChain 1.x 课件 · <a href="./pdfs/05-tools.pdf" target="_blank">查看原始 PDF</a> · [返回课程总览](/langchain/)
>
> 本文由课件 PDF 自动提取整理；截图、图表与完整排版请以原始 PDF 为准。

<!-- Page 1 -->

# 第05章：Tools

讲师：尚硅谷-宋红康

官网：尚硅谷

\# 1、Tools概述

## 1.1 工具的重要性

要构建更强大的AI工程应用，只有生成文本这样的“ 纸上谈兵 ”能力自然是不够的。

工具是赋予大语言模型 与外部世界交互能力 的关键组件，从而能让智能体执行搜索、计算、数据库查 询、邮件发送或调用第三方API等，进而构建功能强大的AI应用。借助工具，大模型才能从“ 认识世界 ” 走向“ 改变世界 ”。

举例：

工具是构建智能体的核心要素之一！

<!-- Page 2 -->

## 1.2 工具调用的方式

在LangChain中，工具（Tools）实际上是指明确定义了输入和输出的 可调用函数 。因此， 工具调用

(Tool Calling) 也被称为 函数调用(Function Calling) 。

具体有两种调用方式：

方式1：直接调用

这种方式，适合测试时使用。

方式2：绑定到模型（主流）

这种方式，让AI来调用，开发中使用。 from langchain\_core.tools import tool

@tool def get\_weather(city: str) -> str: """ 获取指定城市的天气信息

参数:

city: 城市名称，如"北京"、"上海"

返回: 天气信息字符串 """ # 你的实现

return city + "晴天，温度 15°C" 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15

\# 使用 .invoke() 方法

result = get\_weather.invoke(&#123;"city": "北京"&#125;) print(result) 1 2 3

1 北京晴天，温度 15°C

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18


<!-- Page 3 -->

## 1.3 工具调用的整体流程

大模型能根据对话上下文决定何时调用工具以及传递哪些参数。

经典流程如下：

我们现在编写的LangChain应用对应上图中的AI助手或应用。 from langchain\_core.tools import tool

\# 定义工具 @tool def get\_weather(city: str) -> str: """获取指定城市的天气""" # 你的实现

return "晴天，温度 15°C"

\# 绑定工具

model\_with\_tools = model.bind\_tools(\[get\_weather\])

\# AI 可以决定是否调用工具

response = model\_with\_tools.invoke("北京天气如何？") # response = model\_with\_tools.invoke("2 + 3 = ？")

\# 检查 AI 是否要调用工具 if response.tool\_calls:

print("AI 想调用工具：", response.tool\_calls) else: print("AI 直接回答：", response.content) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22

AI 想调用工具： \[&#123;'name': 'get\_weather', 'args': &#123;'city': '北京'&#125;, 'id': 'call\_fR3LE8Wjqh9lnDosQ61Y892E', 'type': 'tool\_call'&#125;\] 1

![page 3](../public/images/langchain/05-tools/image-001.png)


<!-- Page 4 -->

## 1.4 从Message流转看工具的调用

前提：模型的初始化

参考1：不使用@tool修饰 from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

from langchain.messages import HumanMessage, ToolMessage

def get\_weather(city: str): """获取天气的工具"""

return f"&#123;city&#125;天气晴朗"

\# 将模型和工具绑定

model\_with\_tools = model.bind\_tools(\[get\_weather\])

messages = \[ HumanMessage("今天北京天气如何") \]

\# 模型生成调用工具请求

response = model\_with\_tools.invoke(messages)

\# 添加AIMessage

messages.append(response)

tool\_calls = response.tool\_calls

for tool\_call in tool\_calls: if tool\_call\["name"\] == "get\_weather": # 拼接出ToolMessage实例

tool\_response = ToolMessage( content=get\_weather(\*\*tool\_call\["args"\]), tool\_call\_id=tool\_call\["id"\], name=tool\_call\["name"\] )

messages.append(tool\_response) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33


<!-- Page 5 -->

参考2：使用@tool修饰

说明：被 @tool 修饰的函数可以调用 invoke 接收模型返回的入参信息执行函数，并返回

ToolMessage 实例，我们不再需要手动拼接 ToolMessage 。 print("=====================> messages &lt;=====================") for msg in messages:

msg.pretty\_print() print("=====================> messages &lt;=====================") final\_response = model\_with\_tools.invoke(messages)

print(f"final\_response: \\n&#123;final\_response&#125;") 34 35 36 37 38 39

from langchain.messages import HumanMessage, ToolMessage

@tool def get\_weather(city: str): """获取天气的工具"""

return f"&#123;city&#125;天气晴朗~"

\# 将模型和工具绑定

model\_with\_tools = model.bind\_tools(\[get\_weather\])

messages = \[ HumanMessage("今天北京天气如何") \]

\# 模型生成调用工具请求

response = model\_with\_tools.invoke(messages)

\# 添加AIMessage

messages.append(response)

tool\_calls = response.tool\_calls

for tool\_call in tool\_calls: if tool\_call\["name"\] == "get\_weather": # 返回的是ToolMessage类型消息

tool\_response = get\_weather.invoke(tool\_call) print(type(tool\_response)) messages.append(tool\_response)

print("=====================> messages &lt;=====================") for msg in messages:

msg.pretty\_print() print("=====================> messages &lt;=====================") final\_response = model\_with\_tools.invoke(messages)

print(f"final\_response: \\n&#123;final\_response&#125;") 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36

&lt;class 'langchain\_core.messages.tool.ToolMessage'>

=====================> messages &lt;===================== ================================ Human Message =================================

今天北京天气如何 1 2 3

4 5


<!-- Page 6 -->

对应图示（以参考1为例）：

工具调用流程总结：

所以如果真正要大模型根据工具调用结果进行回复，完整的调用流程包括如下四个步骤： ================================== Ai Message ==================================

好的，我来帮你查一下今天北京的天气情况。

Tool Calls:

get\_weather (call\_00\_f65kV4JKjBPK0HhURzO99449) Call ID: call\_00\_f65kV4JKjBPK0HhURzO99449 Args: city: 北京

================================= Tool Message ================================= Name: get\_weather

北京天气晴朗~

=====================> messages &lt;===================== final\_response:

content='今天北京天气\*\*晴朗\*\* ☀，是个好天气！如果你要出门的话，可以放心出行哦～' additional\_kwargs=&#123;'refusal': None&#125; response\_metadata=&#123;'token\_usage': &#123;'completion\_tokens': 24, 'prompt\_tokens': 343, 'total\_tokens': 367, 'completion\_tokens\_details': None, 'prompt\_tokens\_details': &#123;'audio\_tokens': None, 'cached\_tokens': 256&#125;, 'prompt\_cache\_hit\_tokens': 256, 'prompt\_cache\_miss\_tokens': 87&#125;, 'model\_provider': 'deepseek', 'model\_name': 'deepseek-v4-flash', 'system\_fingerprint': 'fp\_8b330d02d0\_prod0820\_fp8\_kvcache\_20260402', 'id': 'fabbebd6-498e-40f0-b1f6-e9fb43a36297', 'finish\_reason': 'stop', 'logprobs': None&#125; id='lc\_run--019e5a90-f0ca-7d43-a4e5-3d34379e8208-0'

tool\_calls=\[\] invalid\_tool\_calls=\[\] usage\_metadata=&#123;'input\_tokens': 343, 'output\_tokens': 24, 'total\_tokens': 367, 'input\_token\_details': &#123;'cache\_read': 256&#125;, 'output\_token\_details': &#123;&#125;&#125; 6

7 8 9 10 11 12 13 14

15 16 17 18 19 20

![page 6](../public/images/langchain/05-tools/image-002.png)


<!-- Page 7 -->

步骤1：模型绑定工具 ：通过model.bind\_tools(\[...\])绑定一个或者多个工具。

步骤2：模型生成工具调用请求 ：用户输入问题，调用模型（比如invoke()）。如果需要调用工具，模 型返回包含工具调用信息（如工具名称和参数）的AIMessage。

步骤3：开发者手动执行工具 ：用户从响应中提取工具调用信息并手动调用对应的工具（比如工 具.invoke()）。

步骤4：将工具执行结果ToolMessage传递给模型生成最终结果 ：将之前用户提问内容和手动执行工具 结果ToolMessage返回模型，模型最终生成回复。

特别注意：大模型调用工具是单次推理，直接响应，需要开发者手动执行工具并管理循环，适合简 单、确定的任务。

\# 2、工具的定义方式1：不使用@tool

## 2.1 模型绑定工具并发送请求

输出如下 from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

from rich import print as rprint

\# 定义工具 def get\_weather(city: str):

return f"&#123;city&#125;天气晴朗"

\# 将模型和工具绑定

model\_with\_tools = model.bind\_tools(\[get\_weather\])

response = model\_with\_tools.invoke( "今天北京天气如何" )

rprint(response) # print(response.tool\_calls) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15


<!-- Page 8 -->

AIMessage( content='', additional\_kwargs=&#123;'refusal': None&#125;, response\_metadata=&#123; 'token\_usage': &#123; 'completion\_tokens': 18, 'prompt\_tokens': 121, 'total\_tokens': 139, 'completion\_tokens\_details': &#123; 'accepted\_prediction\_tokens': 0, 'audio\_tokens': 0, 'reasoning\_tokens': 0, 'rejected\_prediction\_tokens': 0 &#125;, 'prompt\_tokens\_details': &#123;'audio\_tokens': 0, 'cached\_tokens': 0&#125;, 'latency\_checkpoint': &#123; 'engine\_tbt\_ms': 3, 'engine\_ttft\_ms': 41, 'engine\_ttlt\_ms': 100, 'pre\_inference\_ms': 99, 'service\_tbt\_ms': 3, 'service\_ttft\_ms': 207, 'service\_ttlt\_ms': 260, 'total\_duration\_ms': 168, 'user\_visible\_ttft\_ms': 108 &#125; &#125;, 'model\_provider': 'openai', 'model\_name': 'gpt-5.4-mini-2026-03-17', 'system\_fingerprint': None, 'id': 'chatcmpl-Dif1tWr37cPmJRNpJuCLJNU9Yrxlk', 'service\_tier': 'default', 'finish\_reason': 'tool\_calls', 'logprobs': None &#125;, id='lc\_run--019e54a4-6989-71b1-8c7e-6efcfa08d4bb-0',

tool\_calls=\[ &#123; 'name': 'get\_weather', 'args': &#123;'city': '北京'&#125;, 'id': 'call\_ECvZNV7RLTWpKQSjhvdGzKBd', 'type': 'tool\_call' &#125; \], invalid\_tool\_calls=\[\],

usage\_metadata=&#123; 'input\_tokens': 121, 'output\_tokens': 18, 'total\_tokens': 139, 'input\_token\_details': &#123;'audio': 0, 'cache\_read': 0&#125;, 'output\_token\_details': &#123;'audio': 0, 'reasoning': 0&#125; &#125; ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15

16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53


<!-- Page 9 -->

## 2.2 工具描述的各部分详解

### 2.2.1 了解：convert\_to\_openai\_tool

执行 model.bind\_tools(\[get\_weather\]) ，底层最终会调用 convert\_to\_openai\_tool 生成工具描述。所 以我们可以直接调用后者查看解析后的工具描述。

输出如下

结果字段说明：

(1) type：定义当前数据节点必须是什么数据类型。常见类型有 string, number, integer, boolean,

object, array, null。object即是json对象。

(2) properties：用于定义JSON 对象（Object）中可以包含哪些属性（键），以及每个属性对应的 值类型和说明。

(3) required：当 type为 "object"时使用，是一个数组，列出了对象中必须存在的属性名。

问题：为什么不使用@tool装饰器修饰的函数，也可以理解为工具呢？

查看 convert\_to\_openai\_tool 底层源码： from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool

from rich import print as rprint

def get\_weather(city: str):

return f"&#123;city&#125;天气晴朗"

rprint(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'type': 'string' &#125; &#125;, 'required': \['city'\], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

elif isinstance(function, langchain\_core.tools.base.BaseTool): oai\_function = cast("dict", \_format\_tool\_to\_openai\_function(function)) elif callable(function): oai\_function = cast( "dict", \_convert\_python\_function\_to\_openai\_function(function) ) 1 2 3 4 5 6


<!-- Page 10 -->

相当于加了@tool修饰的函数走上面的分支，没有加@tool修饰的函数走下面的分支，后者会基于函数定 义和docstring生成pydantic模式的描述，然后转换为规范的tool\_schema。

### 2.2.2 description说明

convert\_to\_openai\_tool 会从 docstring(文档字符串) 加载工具的描述信息，上面的案例中， docstring 为空，所以抽取的 description 为空。

docstring，文档字符串，使用三个双引号表示开始和结束。

输出

### 2.2.3 参数说明

convert\_to\_openai\_tool 会从 docstring 加载参数说明，这里的 docstring 必须遵循 Google 风格 。

Google 风格 docstring 说明：https://google.github.io/styleguide/pyguide.html Google 风格 docstring 示例：https://www.sphinx-doc.org/en/master/usage/extensions/exa

mple\_google.html Python docstring 通用约定：https://peps.python.org/pep-0257/

基础用法不必完整阅读规范，只需要按照下面的示例仿写即可。 from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from rich import print as rprint

def get\_weather(city: str): """ 天气查询工具 """

return f"&#123;city&#125;天气晴朗"

rprint(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '天气查询工具', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'type': 'string' &#125; &#125;, 'required': \['city'\], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16


<!-- Page 11 -->

使用 Args: 、 Returns: 、 Raises: 等关键字，这种方式可读性强。Agent通过工具的这些注释来理解 工具的用途和调用时机，因此清晰、准确的文档字符串是工具能被正确调用的前提。

输出如下：

AI 依赖 docstring 来理解工具。 from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from rich import print as rprint

def get\_weather(city: str): """ 天气查询工具

Args: city: 城市名称 """

return f"&#123;city&#125;天气晴朗"

rprint(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10 11 12 13

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '天气查询工具', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'description': '城市名称', 'type': 'string' &#125; &#125;, 'required': \['city'\], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17

\# ❌ 不好：太模糊 @tool def tool1(x: str) -> str: """做一些事情"""

... 1 2 3 4 5


<!-- Page 12 -->

### 2.2.4 参数类型说明

参数类型来源于函数的类型注解。

输出如下

删除了参数类型注解，则工具描述中不包含参数类型说明

注意：如果docstring中包含参数说明，则对应的参数必须有类型注解，否则报错 # ✅ 好：清晰明确 @tool def search\_products(query: str) -> str: """ 在产品数据库中搜索产品

Args: query: 搜索关键词，如"笔记本电脑"、"手机"

Returns: 产品列表的 JSON 字符串 """

... 1 2 3 4 5 6 7 8 9 10 11 12 13

from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from rich import print as rprint

def get\_weather(city): """ 天气查询工具 """

return f"&#123;city&#125;天气晴朗"

rprint(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '天气查询工具', 'parameters': &#123; 'properties': &#123; 'city': &#123;&#125; &#125;, 'required': \['city'\], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14


<!-- Page 13 -->

报错如下：

### 2.2.5 参数默认值说明

如果参数没有默认值，则会包含 在required对应的列表 中。

反之，则参数的描述信息会包含 default 字段，并且 不会出现在required列表 中。

输出如下 from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from rich import print as rprint

def get\_weather(city): """ 天气查询工具

Args: city: 城市名称 """

print("天气晴朗")

rprint(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10 11 12 13

Traceback... ValueError: Arg city in docstring not found in function signature. 1 2

from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from rich import print as rprint

def get\_weather(city: str="北京"): """ 天气查询工具

Args: city: 城市名称 """

return f"&#123;city&#125;天气晴朗"

rprint(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10 11 12 13

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '天气查询工具', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'default': '北京', 'description': '城市名称', 'type': 'string' &#125; &#125;, 'type': 'object' &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15


<!-- Page 14 -->

目前只有一个参数，并且有默认值，所以required字段被移除了。

举例2：

输出

\# 3、工具的定义方式2：使用@tool装饰器(推荐)

使用 @tool 装饰器修饰，可以自动将普通 Python 函数转化为智能体可调用的工具。

此方式 最直接 ，代码量极少，非常适合快速验证想法或创建参数简单的工具。 &#125; &#125; 16 17

from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from rich import print as rprint

def get\_weather(dt: str, city: str="北京"): """ 天气查询工具

Args: dt: 日期

city: 城市名称 """

return f"&#123;city&#125;天气晴朗"

rprint(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10 11 12 13 14

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '天气查询工具', 'parameters': &#123; 'properties': &#123; 'dt': &#123; 'description': '日期', 'type': 'string' &#125;, 'city': &#123; 'default': '北京', 'description': '城市名称', 'type': 'string' &#125; &#125;, 'required': \[ 'dt' \], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24


<!-- Page 15 -->

## 3.1 自定义工具描述：description

### 情况1：仅提供docstring信息

在bind\_tools()调用时，先将函数封装为 BaseTool 类型的对象，再传递给 convert\_to\_openai\_tool 函 数，生成工具的描述。

@tool 会从 docstring 生成描述信息，同样要求遵循 Google docstring 规范 。如果没有 docstring 则报错，如下。

补充 docstring

输出如下 from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from langchain.tools import tool

@tool def get\_weather(city: str):

return f"&#123;city&#125;天气晴朗"

print(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8

Traceback... ValueError: Function must have a docstring if description not provided. 1 2

from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from langchain.tools import tool

@tool def get\_weather(city: str): """ 天气查询工具 """

return f"&#123;city&#125;天气晴朗"

print(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10 11

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '天气查询工具', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'type': 'string' &#125; &#125;, 'required': \[ 'city' \], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18


<!-- Page 16 -->

### 情况2：添加工具描述：description

@tool 的参数 description 可以更改工具描述，优先级高于 docstring 的函数说明

输出

### 情况3：解析docstring：parse\_docstring

当我们没有向 @tool 传递 description 参数时，默认情况下， tool 会将 docstring 整体视为

description ，如下 from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from langchain.tools import tool from rich import print as rprint

@tool(description="根据城市名称查询当日天气的工具") def get\_weather(city: str): """ 天气查询工具 """

return f"&#123;city&#125;天气晴朗"

rprint(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10 11 12

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '根据城市名称查询当日天气的工具', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'type': 'string' &#125; &#125;, 'required': \[ 'city' \], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18

from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from rich import print as rprint

@tool def get\_weather(city: str, units: str = "celsius", include\_forecast: bool =

False) -> str: """ 获取当日天气，可选择是否同时查询未来五日天气预报

Args: city: 城市 units: 气温单位，可选：celsius-摄氏度，fahrenheit-华氏度 1 2 3 4 5

6 7 8 9 10 11


<!-- Page 17 -->

输出如下

通过将 parse\_docstring 设置为True，docstring会被解析，填充到相应的字段描述中。 include\_forecast: 是否包含未来五日的天气预报 """

temp = 22 if units == "celsius" else 72

result = f'&#123;city&#125;当天气温: &#123;temp&#125; &#123;"摄氏度" if units == "celsius" else "华 氏度"&#125;' if include\_forecast:

result += "\\n未来五天都是晴天" return result

rprint(convert\_to\_openai\_tool(get\_weather)) 12 13 14 15

16 17 18 19 20

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '获取当日天气，可选择是否同时查询未来五日天气预报 \\n\\nArgs:\\n city: 城市\\n units: 气温单位，可选：celsius-摄氏度， fahrenheit-华氏度\\n include\_forecast: 是否包含未来五日的天气预报', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'type': 'string' &#125;, 'units': &#123; 'default': 'celsius', 'type': 'string' &#125;, 'include\_forecast': &#123; 'default': False, 'type': 'boolean' &#125; &#125;, 'required': \[ 'city' \], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5

6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26

from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from rich import print as rprint

@tool(parse\_docstring=True) def get\_weather(city: str, units: str = "celsius", include\_forecast: bool =

False) -> str: """ 获取当日天气，可选择是否同时查询未来五日天气预报

Args: city: 城市 units: 气温单位，可选：celsius-摄氏度，fahrenheit-华氏度 include\_forecast: 是否包含未来五日的天气预报 1 2 3 4 5

6 7 8 9 10 11 12


<!-- Page 18 -->

输出

要注意：不使用 @tool 装饰器时，docstring不合法会被视为普通文本，作为 description ，但如果使

用了 @tool 时 docstring 不合法，将会抛出异常 """

temp = 22 if units == "celsius" else 72

result = f'&#123;city&#125;当天气温: &#123;temp&#125; &#123;"摄氏度" if units == "celsius" else "华 氏度"&#125;' if include\_forecast:

result += "\\n未来五天都是晴天" return result

rprint(convert\_to\_openai\_tool(get\_weather)) 13 14 15

16 17 18 19 20

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '获取当日天气，可选择是否同时查询未来五日天气预报', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'description': '城市', 'type': 'string' &#125;, 'units': &#123; 'default': 'celsius', 'description': '气温单位，可选：celsius-摄氏度， fahrenheit-华氏度', 'type': 'string' &#125;, 'include\_forecast': &#123; 'default': 'False', 'description': '是否包含未来五日的天气预报', 'type': 'boolean' &#125; &#125;, 'required': \[ 'city' \], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14

15 16 17 18 19 20 21 22 23 24 25 26 27 28 29

from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool

@tool(parse\_docstring=True) def get\_weather(city: str, units: str = "celsius", include\_forecast: bool =

False) -> str: """ 获取当日天气，可选择是否同时查询未来五日天气预报

Args: city: 城市 units: 气温单位，可选：celsius-摄氏度，fahrenheit-华氏度 include\_forecast: 是否包含未来五日的天气预报 1 2 3 4

5 6 7 8 9 10


<!-- Page 19 -->

报错如下

## 3.2 更改工具名称：name\_or\_callable

默认情况，使用函数名作为工具名称，但可以向@tool 传参 name\_or\_callable ，以更改工具名称。

输出如下

说明：@tool中参数name\_or\_callable名称可以省略 """

temp = 22 if units == "celsius" else 72

result = f'&#123;city&#125;当天气温: &#123;temp&#125; &#123;"摄氏度" if units == "celsius" else "华 氏度"&#125;' if include\_forecast:

result += "\\n未来五天都是晴天" return result

convert\_to\_openai\_tool(get\_weather) 11 12 13

14 15 16 17 18

Traceback... ValueError: Found invalid Google-Style docstring. 1 2

from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from langchain.tools import tool

@tool(name\_or\_callable="getWeather") def get\_weather(city: str): """ 天气查询工具 """

return f"&#123;city&#125;天气晴朗"

print(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10 11

&#123; 'type': 'function', 'function': &#123; 'name': 'getWeather', 'description': '天气查询工具', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'type': 'string' &#125; &#125;, 'required': \[ 'city' \], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18


<!-- Page 20 -->

输出如下

说明：不要使用config或runtime作为参数名，这些是LangChain内部保留的。

开发中，习惯使用函数名作为工具名称，不推荐自定义工具名称。

## 3.3 自定义args\_schema

### 3.3.1 方式1：使用Pydantic模型定义

当工具的参数变得复杂，需要 枚举值 、 范围限制 或 更复杂的业务逻辑验证 时，Pydantic 模型是理想 的选择，提供强大的类型检查和数据验证。

使用Pydantic 的主要优势在于能够精确控制工具参数的格式和验证规则，让大模型更准确地理解如何调 用工具。

3.3.1.1 pydantic类型的定义

① BaseModel基类

通过继承核心基类 BaseModel 定义数据模型，从而声明字段结构、类型约束、默认值以0及校验规则。 from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool from langchain.tools import tool

@tool("getWeather") def get\_weather(city: str): """ 天气查询工具 """

print("天气晴朗")

print(convert\_to\_openai\_tool(get\_weather)) 1 2 3 4 5 6 7 8 9 10 11

&#123; 'type': 'function', 'function': &#123; 'name': 'getWeather', 'description': '天气查询工具', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'type': 'string' &#125; &#125;, 'required': \[ 'city' \], 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18


<!-- Page 21 -->

输出如下

注意：BaseModel子类初始化时，不接收位置参数，字段值必须以关键字参数的形式传入，否则 报错。

报错如下

这是因为BaseModel的初始化函数签名如下

由此可知，所有关键字参数都会被收集到字典 data 中，然后 data 会按照参数类型注解进行校验，失 败时抛出异常。

② Field

Field() ：用来“ 定制字段 ”的函数，可用于设置默认值、描述等。

举例1：设置默认值

输出

举例2：设置参数的描述信息 from pydantic import BaseModel

class WeatherInput(BaseModel): city: str

print(WeatherInput(city="北京")) 1 2 3 4 5 6

1 city='北京'

from pydantic import BaseModel

class WeatherInput(BaseModel): city: str

print(WeatherInput("北京")) 1 2 3 4 5 6

TypeError

...... TypeError: BaseModel.\_\_init\_\_() takes 1 positional argument but 2 were given 1 2 3

1 def \_\_init\_\_(self, /, \*\*data: Any) -> None:

from pydantic import BaseModel, Field

class WeatherInput(BaseModel): city: str = Field( default= "北京" )

print(WeatherInput()) 1 2 3 4 5 6 7 8

1 city='北京'


<!-- Page 22 -->

每个字段的 description 参数至关重要，它直接影响大模型理解参数含义的能力。

输出

③ Literal

可以使用 Literal类型限定参数为固定选项。

Literal ：表示字段不能是任意某种类型的值，而只能是几个固定字面量之一。

举例1：

输出 from pydantic import BaseModel, Field

class WeatherInput(BaseModel): city: str = Field( default= "北京", description="城市" ) include\_forecast: bool = Field( default=False, description="是否包含未来五日天气预报" )

print(WeatherInput()) 1 2 3 4 5 6 7 8 9 10 11 12 13

1 city='北京' include\_forecast=False

from pydantic import BaseModel from typing import Literal

class WeatherInput(BaseModel): city: str unit: Literal\["celsius", "fahrenheit"\]

print("===============> 合法 &lt;===============") print(WeatherInput(city="北京", unit="celsius"))

print("===============> 非法 &lt;===============") try: print(WeatherInput(city="北京", unit="kelvin")) except Exception as e: print("报错类型：", type(e).\_\_name\_\_) print(e) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16


<!-- Page 23 -->

举例2：

输出

3.3.1.2 使用Pydantic定义args\_schema

通过 @tool(args\_schema=PydanticModelCls) 将这个 Pydantic 模型与工具函数关联。

利用 Pydantic 的类型系统进行参数验证，当大模型需要调用工具前，Pydantic 会自动验证参数的类型 和有效性。

举例： ===============> 合法 &lt;=============== city='北京' unit='celsius'

===============> 非法 &lt;=============== 报错类型： ValidationError

1 validation error for WeatherInput

unit Input should be 'celsius' or 'fahrenheit' \[type=literal\_error, input\_value='kelvin', input\_type=str\]

For further information visit https://errors.pydantic.dev/2.12/v/literal\_error 1 2 3 4 5 6 7

8

from pydantic import BaseModel, Field

class WeatherInput(BaseModel): city: str = Field( default= "北京", description="城市" )

unit: Literal\["celsius", "fahrenheit"\] = Field( default="celsius", description="气温单位" ) include\_forecast: bool = Field( default=False, description="是否包含未来五日天气预报" )

print(WeatherInput()) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17

1 city='北京' unit='celsius' include\_forecast=False

from pydantic import BaseModel, Field from langchain.tools import tool from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool

class WeatherInput(BaseModel): city: str = Field( default= "北京", description="城市" )

unit: Literal\["celsius", "fahrenheit"\] = Field( default="celsius", description="气温单位" ) 1 2 3 4 5 6 7 8 9 10 11 12 13


<!-- Page 24 -->

输出 include\_forecast: bool = Field( default=False, description="是否包含未来五日天气预报" )

@tool(args\_schema=WeatherInput) def get\_weather(city: str, unit: str = "celsius", include\_forecast: bool =

False) -> str: """获取当日天气，可选未来五日天气预报"""

temp = 22 if unit == "celsius" else 72

result = f'&#123;city&#125;当天气温: &#123;temp&#125; &#123;"摄氏度" if unit == "celsius" else "华氏 度"&#125;' if include\_forecast:

result += "\\n未来五天都是晴天" return result

convert\_to\_openai\_tool(get\_weather) 14 15 16 17 18 19 20

21 22 23

24 25 26 27 28

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '获取当日天气，可选未来五日天气预报', 'parameters': &#123; 'properties': &#123; 'city': &#123; 'default': '北京', 'description': '城市', 'type': 'string' &#125;, 'unit': &#123; 'default': 'celsius', 'description': '气温单位', 'enum': \[ 'celsius', 'fahrenheit' \], 'type': 'string' &#125;, 'include\_forecast': &#123; 'default': False, 'description': '是否包含未来五日天气预报', 'type': 'boolean' &#125; &#125;, 'type': 'object' &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31


<!-- Page 25 -->

## 3.3.2 方式2：使用Json Schema定义

在 LangChain 中，还可以直接使用 JSON Schema 字典 来定义工具的参数模式。这种方式提供了极大 的灵活性。

因为工具参数模式可以基于数据库配置或用户输入在 运行时动态生成 ，所以这种方式特别适合参数结 构需要动态生成的场景。

举例：

应该传递给args\_schema的只有 parameters 对应的JSON字符串，即

举例：

通过 @tool(args\_schema=json\_schema\_dict) 将一个符合 JSON Schema 标准的字典与工具函数关 联。 &#123; "type": "function", "function": &#123; "name": "get\_weather", "description": "获取当日天气，可选未来五日天气预报", "parameters": &#123; "type": "object", "properties": &#123; "location": &#123;"type": "string"&#125;, "units": &#123;"type": "string"&#125;, "include\_forecast": &#123;"type": "boolean"&#125; &#125;, "required": \["location", "units", "include\_forecast"\] &#125;, &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

&#123; "type": "object", "properties": &#123; "location": &#123;"type": "string"&#125;, "units": &#123;"type": "string"&#125;, "include\_forecast": &#123;"type": "boolean"&#125; &#125;, "required": \["location", "units", "include\_forecast"\] &#125; 1 2 3 4 5 6 7 8 9

from langchain.tools import tool from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool

weather\_schema = &#123; "type": "object", "properties": &#123; "location": &#123;"type": "string"&#125;, "units": &#123;"type": "string"&#125;, "include\_forecast": &#123;"type": "boolean"&#125; &#125;, "required": \["location", "units", "include\_forecast"\] 1 2 3 4 5 6 7 8 9 10 11


<!-- Page 26 -->

输出

\# 4、工具的应用案例

## 4.1 案例1：使用args\_schema

arg\_schema给出明确的参数信息

模型初始化： &#125;

@tool(args\_schema=weather\_schema) def get\_weather(city: str, unit: str = "celsius", include\_forecast: bool =

False) -> str: """获取当日天气，可选未来五日天气预报"""

temp = 22 if unit == "celsius" else 72

result = f'&#123;city&#125;当天气温: &#123;temp&#125; &#123;"摄氏度" if unit == "celsius" else "华氏 度"&#125;' if include\_forecast:

result += "\\n未来五天都是晴天" return result

print(convert\_to\_openai\_tool(get\_weather)) 12 13 14 15

16 17 18

19 20 21 22 23

&#123; 'type': 'function', 'function': &#123; 'name': 'get\_weather', 'description': '获取当日天气，可选未来五日天气预报', 'parameters': &#123; 'type': 'object', 'properties': &#123; 'location': &#123; 'type': 'string' &#125;, 'units': &#123; 'type': 'string' &#125;, 'include\_forecast': &#123; 'type': 'boolean' &#125; &#125;, 'required': \[ 'location', 'units', 'include\_forecast' \] &#125; &#125; &#125; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os 1 2 3


<!-- Page 27 -->

工具的定义与模拟调用：

输出 # 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 4 5 6 7 8 9 10 11 12 13 14 15 16 17

from pydantic import BaseModel, Field

from langchain.tools import tool from langchain.messages import HumanMessage from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool

class WeatherSchema(BaseModel): city: str = Field(default="北京", description="城市名称") if\_forecast: bool = Field(default=False, description="是否包含明日天气预 报")

@tool("get\_weather\_and\_forecast", description="查询当日天气，可以包含明日天气预 报", args\_schema=WeatherSchema) def get\_weather(city: str, if\_forecast: bool):

res = f"&#123;city&#125; 今天天气不错" if if\_forecast:

res += "\\n明天也不错" return res

print(convert\_to\_openai\_tool(get\_weather))

model\_with\_tools = model.bind\_tools(\[get\_weather\])

messages = \[HumanMessage("今天杭州天气如何？明天呢？")\] response = model\_with\_tools.invoke(messages) messages.append(response) tool\_calls = response.tool\_calls

for tool\_call in tool\_calls: if tool\_call\["name"\] == "get\_weather\_and\_forecast":

tool\_msg = get\_weather.invoke(tool\_call) messages.append(tool\_msg)

final\_response = model\_with\_tools.invoke(messages)

messages.append(final\_response) for msg in messages:

msg.pretty\_print() 1 2 3 4 5 6 7 8 9

10 11

12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36


<!-- Page 28 -->

## 4.2 案例2：撰写docstring

可以在docstring中撰写参数的描述信息，此时参数默认值和类型都要通过函数签名传递。

模型初始化：

工具的定义与模拟调用： &#123;'type': 'function', 'function': &#123;'name': 'get\_weather\_and\_forecast', 'description': '查询当日天气，可以包含明日天气预报', 'parameters': &#123;'properties': &#123;'city': &#123;'default': '北京', 'description': '城市名称', 'type': 'string'&#125;, 'if\_forecast': &#123;'default': False, 'description': '是 否包含明日天气预报', 'type': 'boolean'&#125;&#125;, 'type': 'object'&#125;&#125;&#125;

================================ Human Message =================================

今天杭州天气如何？,明天呢？

================================== Ai Message ================================== Tool Calls: get\_weather\_and\_forecast (call\_c82UrCpAdVAqiHfl4OkZocbg) Call ID: call\_c82UrCpAdVAqiHfl4OkZocbg Args: city: 杭州 if\_forecast: True

================================= Tool Message ================================= Name: get\_weather\_and\_forecast

杭州 今天天气不错 明天也不错

================================== Ai Message ==================================

杭州今天：天气不错。 杭州明天：也不错。 1

2

3 4 5

6 7 8 9 10 11 12

13 14 15 16 17

18 19 20

from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17

1 from langchain.tools import tool


<!-- Page 29 -->

注意：要正确解析docstring，必须在@tool中将 parse\_docstring 设置为 True 。

输出 from langchain.messages import HumanMessage from langchain\_core.utils.function\_calling import convert\_to\_openai\_tool

@tool("get\_weather\_and\_forecast", parse\_docstring=True) def get\_weather(city: str="北京", if\_forecast: bool=False): """ 查询当日天气，可以包含明日天气预报

Args: city: 城市名称 if\_forecast: 是否包含明日天气预报 """

res = f"&#123;city&#125; 今天天气不错" if if\_forecast:

res += "\\n明天要下雨" return res

print(convert\_to\_openai\_tool(get\_weather))

model\_with\_tools = model.bind\_tools(\[get\_weather\])

messages = \[HumanMessage("今天杭州天气如何？明天呢？")\] response = model\_with\_tools.invoke(messages) messages.append(response) tool\_calls = response.tool\_calls

\# 将工具调用的结果添加到消息列表中 for tool\_call in tool\_calls: if tool\_call\["name"\] == "get\_weather\_and\_forecast": # 返回值tool\_msg类型是ToolMessage

tool\_msg = get\_weather.invoke(tool\_call) messages.append(tool\_msg)

final\_response = model\_with\_tools.invoke(messages)

messages.append(final\_response)

for msg in messages:

msg.pretty\_print() 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41

&#123;'type': 'function', 'function': &#123;'name': 'get\_weather\_and\_forecast', 'description': '查询当日天气，可以包含明日天气预报', 'parameters': &#123;'properties': &#123;'city': &#123;'default': '北京', 'description': '城市名称', 'type': 'string'&#125;, 'if\_forecast': &#123;'default': False, 'description': '是 否包含明日天气预报', 'type': 'boolean'&#125;&#125;, 'type': 'object'&#125;&#125;&#125;

================================ Human Message =================================

今天杭州天气如何？明天呢？

================================== Ai Message ================================== Tool Calls: get\_weather\_and\_forecast (call\_y5vpFccj2DfWSAF6ng5dZOYH) 1

2

3 4 5

6 7


<!-- Page 30 -->

## 4.3 案例3：多工具调用

大模型调用工具是单次推理，即每次运行调用一个工具，当调用多个工具时，需要用户自己管理多次调 用循环。 Call ID: call\_y5vpFccj2DfWSAF6ng5dZOYH Args: city: 杭州 if\_forecast: True

================================= Tool Message ================================= Name: get\_weather\_and\_forecast

杭州 今天天气不错 明天要下雨

================================== Ai Message ==================================

杭州今天“天气不错”，明天“要下雨”。 如果你愿意，我也可以帮你继续看一下适合出行/穿衣的建议。 8 9 10 11 12

13 14 15 16 17

18 19 20

from langchain\_core.tools import tool from langchain\_core.messages import HumanMessage, AIMessage, ToolMessage

\# 1.定义工具 # 定义股票查询工具 @tool(parse\_docstring=True) def get\_stock\_price(company: str, timeframe: str = "today") -> str: """获取指定公司的股票价格信息

Args: company: 公司名称（如：苹果公司, 微软公司, 谷歌公司） timeframe: 时间范围（today-今日, week-本周, month-本月） """ # 模拟股票数据

mock\_data = &#123; "苹果公司": &#123;"today": 185.20, "week": 183.50, "month": 180.75&#125;, "微软公司": &#123;"today": 415.86, "week": 412.30, "month": 405.42&#125;, "谷歌公司": &#123;"today": 15.42, "week": 15.20, "month": 14.85&#125; &#125;

if company in mock\_data:

price = mock\_data\[company\].get(timeframe, "未知时间范围") return f"&#123;company&#125; &#123;timeframe&#125;价格: &#123;price&#125;美元" else: return f"未找到股票代码 &#123;company&#125; 的数据"

\# 定义新闻搜索工具 @tool(parse\_docstring=True) def search\_news(company: str) -> str: """搜索指定公司的财经新闻

Args: company: 公司名称 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36


<!-- Page 31 -->

Returns: 公司的财经新闻，每个新闻占一行 """ # 模拟新闻数据

mock\_news = &#123; "苹果公司": \[ "苹果发布新款iPhone，股价上涨3%", "苹果与欧盟达成反垄断和解协议", "苹果将在印度扩大生产规模" \], "微软公司": \[ "微软Azure云业务季度增长超预期", "微软完成对Nuance的收购", "微软推出新一代AI助手Copilot" \], "谷歌公司": \[ "谷歌发布新AI模型，性能提升20%", "谷歌与OpenAI合作，开发新的AI助手", "谷歌在欧洲展开AI研究项目" \] &#125;

news\_list = mock\_news.get(company, \[f"未找到&#123;company&#125;的相关新闻"\]) return "\\n".join(news\_list)

\# rprint(convert\_to\_openai\_tool(search\_news))

\# 2.初始化模型并绑定工具

tools = \[get\_stock\_price, search\_news\]

model\_with\_tools = model.bind\_tools(tools)

message\_list = \[\] human\_message = HumanMessage(content="苹果公司今天的股价是多少？最近有什么新闻？") # human\_message = HumanMessage(content="比较一下微软和苹果的股价") # human\_message = HumanMessage(content="腾讯最近有什么重大新闻？") # human\_message = HumanMessage(content="海水为什么是咸的？")

message\_list.append(human\_message)

\# 3.工具调用

while True: response = model\_with\_tools.invoke(message\_list)

message\_list.append(response)

\# 如果模型不需要调用工具，直接退出循环 if not response.tool\_calls:

print("没有工具调用，直接返回答案") break

\# 如果有调用工具，处理工具调用响应 # 4.开发者根据模型的响应，调用工具并获取结果 for tool\_call in response.tool\_calls: if tool\_call\["name"\] == "get\_stock\_price":

stock\_result = get\_stock\_price.invoke(tool\_call) print("stock\_result", stock\_result) message\_list.append(stock\_result) if tool\_call\["name"\] == "search\_news": 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94


<!-- Page 32 -->

输出： news\_result = search\_news.invoke(tool\_call) print("news\_result", news\_result) message\_list.append(news\_result)

\# print("response", response) # print(response.content)

for msg in message\_list:

msg.pretty\_print() 95 96 97 98 99 100 101 102 103 104

stock\_result content='苹果公司 today价格: 185.2美元' name='get\_stock\_price' tool\_call\_id='call\_cpGOhWce8rlIFSZ2G9w7ouON' news\_result content='苹果发布新款iPhone，股价上涨3%\\n苹果与欧盟达成反垄断和解协 议\\n苹果将在印度扩大生产规模' name='search\_news'

tool\_call\_id='call\_W9zjkAO8TNCmUbed2ld9tsxl' 没有工具调用，直接返回答案

================================ Human Message =================================

苹果公司今天的股价是多少？最近有什么新闻？

================================== Ai Message ================================== Tool Calls:

get\_stock\_price (call\_cpGOhWce8rlIFSZ2G9w7ouON) Call ID: call\_cpGOhWce8rlIFSZ2G9w7ouON Args: company: 苹果公司 timeframe: today

search\_news (call\_W9zjkAO8TNCmUbed2ld9tsxl) Call ID: call\_W9zjkAO8TNCmUbed2ld9tsxl Args: company: 苹果公司

================================= Tool Message ================================= Name: get\_stock\_price

苹果公司 today价格: 185.2美元

================================= Tool Message ================================= Name: search\_news

苹果发布新款iPhone，股价上涨3% 苹果与欧盟达成反垄断和解协议 苹果将在印度扩大生产规模

================================== Ai Message ==================================

苹果公司今天股价是 \*\*185.2 美元\*\*。

最近新闻包括：

- 苹果发布了\*\*新款 iPhone\*\*，带动股价上涨约 \*\*3%\*\*

- 苹果与欧盟达成了\*\*反垄断和解协议\*\*

- 苹果计划在\*\*印度扩大生产规模\*\*

1

2

3 4

5 6 7

8 9 10 11 12 13 14 15 16 17 18

19 20 21 22

23 24 25 26 27 28

29 30 31 32 33 34 35 36


<!-- Page 33 -->

## 4.4 案例4：多工具调用

输出

此时可以遍历tool\_calls列表，挨个调用工具。 37 如果你愿意，我也可以帮你继续整理这些新闻对苹果股价的可能影响。

from langchain.tools import tool from langchain.messages import HumanMessage

@tool(parse\_docstring=True) def get\_weather(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗'

@tool(parse\_docstring=True) def get\_news() -> str: """ 获取当日新闻 """

return "近期，受全球储蓄芯片短缺等多重因素影响，多地回收商称废旧手机回收市场迎来“火热 潮”，回收价格普遍上涨，旧手机成“香饽饽”。"

model\_with\_tools = model.bind\_tools(\[get\_weather, get\_news\])

messages = \[ HumanMessage("今天杭州天气如何？今天新闻是什么？别瞎编") \]

response = model\_with\_tools.invoke(messages) response.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20

21 22 23 24 25 26 27 28 29

==================================•\[1m Ai Message

- \[0m==================================

我来帮您查询杭州的天气和今日新闻。

Tool Calls:

get\_weather (call\_00\_uspkbqR7N7wIewhr8hHZAXoM) Call ID: call\_00\_uspkbqR7N7wIewhr8hHZAXoM Args: city: 杭州 get\_news (call\_01\_ksyZoO2kXFBXXp1dH4dnxZAN) Call ID: call\_01\_ksyZoO2kXFBXXp1dH4dnxZAN Args: 1

2 3 4 5 6 7 8 9 10 11

messages.append(response) 1 2


<!-- Page 34 -->

输出 for tool\_call in response.tool\_calls: if tool\_call\["name"\] == "get\_weather":

tool\_msg = get\_weather.invoke(tool\_call) print(tool\_msg) messages.append(tool\_msg) elif tool\_call\["name"\] == "get\_news": tool\_msg = get\_news.invoke(tool\_call) print(tool\_msg) messages.append(tool\_msg) else: raise Exception("不存在的工具")

final\_response = model.invoke(messages)

messages.append(final\_response)

for msg in messages:

msg.pretty\_print() 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20

content='杭州当天晴朗' name='get\_weather' tool\_call\_id='call\_00\_PhpRzVvHYLkqOgQMj4keeAso' content='近期，受全球储蓄芯片短缺等多重因素影响，多地回收商称废旧手机回收市场迎来“火 热潮”，回收价格普遍上涨，旧手机成“香饽饽”。' name='get\_news'

tool\_call\_id='call\_01\_ALWxzasKCDJzm7fgwiXVBorg'

================================•\[1m Human Message

- \[0m=================================

今天杭州天气如何？今天新闻是什么？别瞎编

==================================•\[1m Ai Message

- \[0m==================================

我来帮您查询杭州的天气和今天的新闻。

Tool Calls:

get\_weather (call\_00\_PhpRzVvHYLkqOgQMj4keeAso) Call ID: call\_00\_PhpRzVvHYLkqOgQMj4keeAso Args: city: 杭州 get\_news (call\_01\_ALWxzasKCDJzm7fgwiXVBorg) Call ID: call\_01\_ALWxzasKCDJzm7fgwiXVBorg Args:

=================================•\[1m Tool Message

- \[0m=================================

Name: get\_weather

杭州当天晴朗

=================================•\[1m Tool Message

- \[0m=================================

Name: get\_news

近期，受全球储蓄芯片短缺等多重因素影响，多地回收商称废旧手机回收市场迎来“火热潮”，回 收价格普遍上涨，旧手机成“香饽饽”。

==================================•\[1m Ai Message

- \[0m==================================

根据查询结果： 1

2

3

4 5 6

7 8 9 10 11 12 13 14 15 16 17

18 19 20 21

22 23 24

25

26 27


<!-- Page 35 -->

\# 5、拓展：强制使用工具

## 5.1 tool\_choice参数说明

bind\_tools 可以传递参数 tool\_choice ，用于控制是否强制使用工具。

该字段最终会作为 payload 的 tool\_choice 字段传递给模型，OpenAI和Deepseek的官方API服务对于

tool\_choice 的取值做了相同的规定。

OpenAI官方文档

Deepseek官方文档

none ：模型不会调用任何工具。

auto ： 默认值 ，模型可以自主决定不调用或调用任意数量的工具。

required ：模型必须调用工具，数量不限。 \*\*杭州天气\*\*：今天杭州天气晴朗。

\*\*今日新闻\*\*：近期，受全球芯片短缺等多重因素影响，多地回收商称废旧手机回收市场迎来“火 热潮”，回收价格普遍上涨，旧手机成“香饽饽”。

以上信息基于实时查询，供您参考。 28 29 30 31

32 33

<!-- Page 36 -->

此外， tool\_choice 还支持传递 any ，等价于 required 。

## 5.2 none值举例

模型初始化：

举例：

用户要求查询天气，并提供了天气查询工具，但模型不会调用。

输出 from langchain.chat\_models import init\_chat\_model from dotenv import load\_dotenv import os

\# 从.env文件中加载环境变量 load\_dotenv(override=True)

CLOSEAI\_API\_KEY = os.getenv("CLOSEAI\_API\_KEY") CLOSEAI\_BASE\_URL = os.getenv("CLOSEAI\_BASE\_URL")

model = init\_chat\_model( model="gpt-5.4-mini", model\_provider="openai", api\_key=CLOSEAI\_API\_KEY, base\_url=CLOSEAI\_BASE\_URL ) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

from langchain.tools import tool from langchain.messages import HumanMessage

@tool(parse\_docstring=True) def get\_weather(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗'

model\_with\_tools = model.bind\_tools(\[get\_weather\], tool\_choice="none")

messages = \[ HumanMessage("今天北京天气如何？别瞎编") \]

response = model\_with\_tools.invoke(messages) response.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22


<!-- Page 37 -->

## 5.3 auto值举例

tool\_choice 的默认值就是 auto 。

举例1：需要调用工具的场景

输出

举例2：不需要调用工具的场景 ==================================•\[1m Ai Message

- \[0m==================================

我无法直接获取实时天气数据。 如果您需要查询今天北京的准确天气情况，建议您： 1. 打开手机天气应用（如苹果天气、墨迹天气等）。 2. 在搜索引擎（如百度、谷歌）搜索“北京天气”。 3. 查看中国气象局官网（http://www.weather.com.cn）或权威天气平台。

这样可以确保您获得最准确的实时信息。 1

2 3 4 5 6 7 8 9

from langchain.tools import tool from langchain.messages import HumanMessage

@tool(parse\_docstring=True) def get\_weather(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗'

model\_with\_tools = model.bind\_tools(\[get\_weather\], tool\_choice="auto")

messages = \[ HumanMessage("今天杭州天气如何？别瞎编") \]

response = model\_with\_tools.invoke(messages) response.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22

==================================•\[1m Ai Message

- \[0m==================================

我来帮您查询杭州今天的天气情况。

Tool Calls:

get\_weather (call\_00\_yMeVRVUhjsGETejnWXdW4Hhp) Call ID: call\_00\_yMeVRVUhjsGETejnWXdW4Hhp Args: city: 杭州 1

2 3 4 5 6 7 8

from langchain.tools import tool from langchain.messages import HumanMessage 1 2


<!-- Page 38 -->

输出

## 5.4 required值举例

举例1：需要调用工具的场景

输出 @tool(parse\_docstring=True) def get\_weather(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗'

model\_with\_tools = model.bind\_tools(\[get\_weather\], tool\_choice="auto")

messages = \[ HumanMessage("你好啊") \]

response = model\_with\_tools.invoke(messages) response.pretty\_print() 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22

==================================•\[1m Ai Message

- \[0m==================================

你好！很高兴见到你！有什么我可以帮助你的吗？ 1

2 3

from langchain.tools import tool from langchain.messages import HumanMessage

@tool(parse\_docstring=True) def get\_weather(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗'

model\_with\_tools = model.bind\_tools(\[get\_weather\], tool\_choice="required")

messages = \[ HumanMessage("今天杭州天气如何？别瞎编") \]

response = model\_with\_tools.invoke(messages) response.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21


<!-- Page 39 -->

举例2：不需要调用工具的场景

即便此时不需要，模型依然会调用工具

输出

此外， any 行为和 required 一致。举例：略

## 5.5 强制调用特定的工具

某些场景下我们希望调用特定的工具，仍然可以用 tool\_choice 解决。 ==================================•\[1m Ai Message

- \[0m==================================

Tool Calls:

get\_weather (call\_00\_7JaeJXjd5Dc4GT9YIDV0ayJU) Call ID: call\_00\_7JaeJXjd5Dc4GT9YIDV0ayJU Args: city: 杭州 1

2 3 4 5 6

from langchain.tools import tool from langchain.messages import HumanMessage

@tool(parse\_docstring=True) def get\_weather(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗'

model\_with\_tools = model.bind\_tools(\[get\_weather\], tool\_choice="required")

messages = \[ HumanMessage("你好啊") \]

response = model\_with\_tools.invoke(messages) response.pretty\_print() 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls:

get\_weather (call\_00\_4bLIBRda88ZcvFL70f7XOEmg) Call ID: call\_00\_4bLIBRda88ZcvFL70f7XOEmg Args: city: 北京 1

2 3 4 5 6

from langchain.tools import tool from langchain.messages import HumanMessage 1 2 3


<!-- Page 40 -->

输出

反过来指定 get\_weather1 @tool(parse\_docstring=True) def get\_weather1(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗'

@tool(parse\_docstring=True) def get\_weather2(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗'

model\_with\_tools = model.bind\_tools(\[get\_weather1, get\_weather2\], tool\_choice="get\_weather2")

messages = \[ HumanMessage("杭州今天天气如何？") \]

response = model\_with\_tools.invoke(messages) response.pretty\_print() 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25

26 27 28 29 30 31 32

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls:

get\_weather2 (call\_00\_mO5sCOWWnE3bWfNXtNhOjPNq) Call ID: call\_00\_mO5sCOWWnE3bWfNXtNhOjPNq Args: city: 杭州 1

2 3 4 5 6

from langchain.tools import tool from langchain.messages import HumanMessage

@tool(parse\_docstring=True) def get\_weather1(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗' 1 2 3 4 5 6 7 8 9 10 11 12 13 14


<!-- Page 41 -->

输出

\# 6、实践经验总结

1. 清晰的描述

2. 功能单一 @tool(parse\_docstring=True) def get\_weather2(city: str) -> str: """ 获取当日天气

Args: city: 城市名称 """

return f'&#123;city&#125;当天晴朗'

model\_with\_tools = model.bind\_tools(\[get\_weather1, get\_weather2\], tool\_choice="get\_weather1")

messages = \[ HumanMessage("杭州今天天气如何？") \]

response = model\_with\_tools.invoke(messages) response.pretty\_print() 15 16 17 18 19 20 21 22 23 24 25

26 27 28 29 30 31 32

==================================•\[1m Ai Message

- \[0m==================================

Tool Calls:

get\_weather1 (call\_00\_NK8ukyIAIzFL9FK1G3W4sK0s) Call ID: call\_00\_NK8ukyIAIzFL9FK1G3W4sK0s Args: city: 杭州 1

2 3 4 5 6

\# ✅ 好 @tool(parse\_docstring=True) def search\_flights(origin: str, destination: str, date: str) -> str: """ 搜索航班信息

Args: origin: 出发城市，如"北京" destination: 目的地城市，如"上海" date: 出发日期，格式 YYYY-MM-DD

Returns: 可用航班的 JSON 列表 """ 1 2 3 4 5 6 7 8 9 10 11 12 13 14

\# ❌ 不好：一个工具做太多事 @tool def do\_everything(action: str, data: str) -> str: 1 2 3


<!-- Page 42 -->

### 3. 如何处理工具失败？

### 三层防护：

### 第1层：工具内部处理

### 第2层：Agent 级重试（使用 prompt）

### 第3层：调用级重试

在大模型应用（如 LangChain）中，网络请求和外部工具调用是最容易掉链子的地方。 @retry 就像是

一个 容错保险 。 """做各种事情""" if action == "weather": ...

elif action == "calculate": ...

elif action == "search": ...

\# ✅ 好：每个工具做一件事 @tool def get\_weather(city: str) -> str: """获取天气"""

...

@tool def calculator(operation: str, a: float, b: float) -> str: """计算"""

... 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18

@tool def divide(a: float, b: float) -> str: """ 除法计算

Args: a: 被除数 b: 除数 """

try: if b == 0:

return "错误：除数不能为零" result = a / b

return f"&#123;a&#125; / &#123;b&#125; = &#123;result&#125;"

except Exception as e: return f"计算错误：&#123;e&#125;" 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16

agent = create\_agent( model=model, tools=\[...\], prompt="如果工具失败，尝试使用其他方法解决问题。" ) 1 2 3 4 5


<!-- Page 43 -->

它的工作流程：

① 你调用 call\_agent("你好") 。

② 程序进入函数，执行 agent.invoke(...) 。

③ 如果执行成功：正常返回结果， @retry 什么都不做。

④ 如果执行失败（报错）： @retry 会拦截这个错误，不让程序直接崩溃。它会默默地帮你再次触发

agent.invoke(...) 。

⑤ 如果连续 3 次都报错：它终于放弃了，把第 3 次的报错真正抛出来，程序此时才会报错中止。

4. 返回字符串

在编写传统的 Python 代码时，返回字典（ dict ）显然更方便后续代码处理。但在 LangChain 的工具 （Tools）生态中，强烈建议工具返回字符串（str）。因为：

1）大模型（LLM）的本质只吃“文本”

2）避免大模型“胡思乱想”（乱码与格式问题）

如果你返回一个包含中文的字典 &#123;"name": "张三"&#125; ，LangChain 在强制将其转换为字符串时，默认可 能会采用 Unicode 编码，变成 &#123;"name": "\\u5f20\\u4e09"&#125; 。

大模型虽然能理解 Unicode，但极易受到干扰。直接看到中文 张三 的大模型，和看到

\\u5f20\\u4e09 的大模型，其输出的稳定性和准确率是有差距的。通过手动 json.dumps(...,

ensure\_ascii=False) ，你确保了喂给大模型的是最干净、最直观的纯文本。

json.dumps()是 Python 标准库 json模块中的函数，用于将 Python 对象（如字典、列表）序列化 成一个 JSON 格式的字符串。

ensure\_ascii=False : 这个参数默认值为 True，表示所有非 ASCII 字符（如中文）会被转换成 \\uXXXX形式的转义序列。设置为 False后，中文、表情符号等字符就能在 JSON 字符串中正常显 示，而不是一堆乱码。 from tenacity import retry, stop\_after\_attempt

\# 1. 配置重试规则：如果失败，最多尝试 3 次（即第 1 次正常调用 + 2 次重试） @retry(stop=stop\_after\_attempt(3)) def call\_agent(question): # 2. 核心业务逻辑：调用 LangChain 的 Agent return agent.invoke(&#123;"messages": \[&#123;"role": "user", "content": question&#125;\]&#125;) 1 2 3 4 5 6 7

\# ✅ 好：返回字符串 @tool def get\_user\_info(user\_id: str) -> str: """获取用户信息"""

user = &#123;"id": user\_id, "name": "张三"&#125; return json.dumps(user, ensure\_ascii=False) # 转成 JSON 字符串

\# ❌ 不好：返回字典（某些情况可能有问题） @tool def get\_user\_info(user\_id: str) -> dict: """获取用户信息"""

return &#123;"id": user\_id, "name": "张三"&#125; 1 2 3 4 5 6 7 8 9 10 11 12 13


<!-- Page 44 -->

5. 选择同步 vs 异步

同步工具 ：简单场景，CPU 密集型任务 异步工具 ：IO 密集型（API 调用、数据库、文件操作）

\# 同步 @tool def sync\_tool(x: str) -> str:

return process(x)

\# 异步 @tool

async def async\_tool(x: str) -> str: return await async\_process(x) 1 2 3 4 5 6 7 8 9
