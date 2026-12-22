<script setup>
import { withBase } from 'vitepress'
</script>

# LangGraph Runtime 运行图

> 交互演示页面，用于直观理解 LangGraph Runtime 的节点调度、状态流转、路由边与检查点（Checkpoint）机制。点击页面中的控制按钮可逐步执行并观察各阶段状态变化。

<a :href="withBase('/langgraph-runtime-viz/index.html')" target="_blank">在新窗口打开完整演示 ↗</a>

<iframe :src="withBase('/langgraph-runtime-viz/index.html')" title="LangGraph Runtime 运行图" style="width: 100%; height: 860px; border: 1px solid var(--vp-c-divider); border-radius: 8px; margin-top: 16px;"></iframe>

如需返回教程正文，请查看 [LangGraph 教程总览](/langgraph/)。
