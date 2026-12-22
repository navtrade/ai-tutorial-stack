<script setup>
import { withBase } from 'vitepress'
</script>

# LangChain 教程

> 本部分收录示例机构 LangChain 1.x 系列课程课件（共 10 章，PDF 版），围绕 Agent 开发主线，覆盖模型调用、提示词、工具、结构化输出、中间件、记忆与 RAG 等核心主题。

课件正文已转为 Markdown 页面并纳入站点全文检索，可直接在浏览器中阅读、搜索；原始 PDF 仍保留供对照下载。

## 课程目录

每章均已转为 Markdown 全文页面，可直接在站内阅读并用顶部搜索框全文检索；同时保留原始 PDF 供对照。

| 序号 | 章节 | 全文阅读 | 原始课件 |
| --- | --- | --- | --- |
| 01 | LangChain 概述 | [阅读](/langchain/01-overview) | <a :href="withBase('/langchain/pdfs/01-overview.pdf')" target="_blank">PDF</a> |
| 02 | 模型的创建与调用 | [阅读](/langchain/02-model-creation) | <a :href="withBase('/langchain/pdfs/02-model-creation.pdf')" target="_blank">PDF</a> |
| 03 | LangSmith 的使用 | [阅读](/langchain/03-langsmith) | <a :href="withBase('/langchain/pdfs/03-langsmith.pdf')" target="_blank">PDF</a> |
| 04 | Message 与提示词模板 | [阅读](/langchain/04-messages-and-prompts) | <a :href="withBase('/langchain/pdfs/04-messages-and-prompts.pdf')" target="_blank">PDF</a> |
| 05 | Tools | [阅读](/langchain/05-tools) | <a :href="withBase('/langchain/pdfs/05-tools.pdf')" target="_blank">PDF</a> |
| 06 | 结构化输出 | [阅读](/langchain/06-structured-output) | <a :href="withBase('/langchain/pdfs/06-structured-output.pdf')" target="_blank">PDF</a> |
| 07 | 智能体 | [阅读](/langchain/07-agents) | <a :href="withBase('/langchain/pdfs/07-agents.pdf')" target="_blank">PDF</a> |
| 08 | 中间件 | [阅读](/langchain/08-middleware) | <a :href="withBase('/langchain/pdfs/08-middleware.pdf')" target="_blank">PDF</a> |
| 09 | 上下文与记忆 | [阅读](/langchain/09-context-and-memory) | <a :href="withBase('/langchain/pdfs/09-context-and-memory.pdf')" target="_blank">PDF</a> |
| 10 | RAG | [阅读](/langchain/10-rag) | <a :href="withBase('/langchain/pdfs/10-rag.pdf')" target="_blank">PDF</a> |

## 环境依赖

课程配套依赖清单已整理为 `requirements.txt`，可直接下载并按版本安装：

<a :href="withBase('/langchain/requirements.txt')" download>下载 requirements.txt</a>

```bash
pip install -r requirements.txt
```

清单中包含 LangChain 1.x 核心组件、模型接入（如 Ollama）、LangGraph 编排、向量检索及 Jupyter 等依赖。

## 配套教程

LangChain 1.x 的 `create_agent` 底层基于 LangGraph 实现。需要深入了解状态图编排、持久化、人机交互与流式执行时，可继续阅读 [LangGraph 教程](/langgraph/01-fundamentals)。
