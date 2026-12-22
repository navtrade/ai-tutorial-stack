# LangGraph 教程

> LangGraph 是面向复杂工作流与有状态 Agent 的底层编排框架与 Agent Runtime，提供状态图、持久化、可恢复执行、人机交互、流式执行等能力。本教程按「环境配置 → 基础入门 → 控制流与节点 → 持久化与记忆 → 中断与部署 → 高级特性」的顺序组织，配套完整代码示例与运行截图。

## 章节导览

| 章节 | 内容 | 阅读 |
| --- | --- | --- |
| 00 | 环境配置：Miniconda、课程环境、PyCharm、API Key 与 Jupyter | [开始阅读](/langgraph/00-environment) |
| 01 | LangGraph 基础入门：LangChain 1.x 定位、Graph API vs Functional API、State 与 Reducer | [开始阅读](/langgraph/01-fundamentals) |
| 02 | 控制流与节点执行：顺序/分支/扇入/循环、重试、超时、错误处理与缓存 | [开始阅读](/langgraph/02-control-flow) |
| 03 | 持久化与记忆管理：Checkpoint、可恢复执行、短期/长期记忆、PostgreSQL 部署 | [开始阅读](/langgraph/03-persistence) |
| 04 | 中断、工具与部署：动态/静态中断、LangGraph Server 本地部署、工具节点 | [开始阅读](/langgraph/04-interrupt-tools-deploy) |
| 05 | 高级特性：流式执行、子图、子图持久化与动态路由 | [开始阅读](/langgraph/05-advanced) |

## 交互演示

配套提供了 LangGraph Runtime 运行图，可直观查看节点执行、路由与 Checkpoint 的运行时状态：[打开 Runtime 运行图](/langgraph/06-runtime-viz)。

## 前置知识

建议先了解 [LangChain 教程](/langchain/) 中的 Agent、模型调用与工具使用；LangChain 1.x 的 `create_agent` 底层即基于 LangGraph 构建。
