# AI 智能知识库问答系统 (RAG QA System)

基于 **LangChain + Anthropic Claude + ChromaDB** 的检索增强生成（RAG）系统，支持 PDF / Word / TXT 文档上传，智能问答。

## 项目亮点

- **完整 RAG 流水线**：文档加载 -> 文本切分 -> 向量嵌入 -> 语义检索 -> LLM 生成
- **多格式支持**：PDF / Word / TXT 三种文档格式一键上传
- **Agent 工具调用**：LLM 自主决策调用计算器、知识搜索、时间查询等工具
- **对话记忆**：多轮对话上下文保持，支持追问和深入讨论
- **Streamlit 可视化界面**：开箱即用的 Web UI

## 技术栈

| 组件 | 技术选型 |
|------|---------|
| LLM 框架 | LangChain 1.x |
| 大语言模型 | Anthropic Claude (Sonnet 4.6) |
| 向量数据库 | ChromaDB |
| 文本切分 | RecursiveCharacterTextSplitter |
| Web 界面 | Streamlit |
| 文档解析 | PyPDF + python-docx |

## 项目结构

```
langchain-rag-qa/
├── hello_langchain.py    # 入门: Prompt Template + LCEL Chain
├── rag_basic.py          # RAG 完整流程演示 (命令行)
├── rag_qa.py             # Streamlit Web 应用 (可视化问答)
├── agent_tools.py        # Agent 工具调用演示
├── requirements.txt      # Python 依赖
└── README.md
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 设置 API Key
set ANTHROPIC_API_KEY=your_key_here

# 3. 运行命令行演示
python hello_langchain.py
python rag_basic.py

# 4. 启动 Web 界面
python -m streamlit run rag_qa.py
# 浏览器打开 http://localhost:8501
```

## 核心功能演示

### 1. LangChain 基础 (hello_langchain.py)
- LLM 直接调用
- Prompt Template 模板化提示词
- LCEL Chain 链式调用 (prompt | llm | output_parser)

### 2. RAG 流程 (rag_basic.py)
- 文档加载与文本切分 (chunk_size / chunk_overlap)
- LLM-based 语义检索（选出最相关文档块）
- 基于检索上下文生成精准回答

### 3. Web 问答系统 (rag_qa.py)
- Streamlit 可视化界面
- 拖拽上传 PDF / Word / TXT
- 多轮对话记忆
- 参考来源追溯

### 4. Agent 工具调用 (agent_tools.py)
- @tool 装饰器定义工具函数
- create_agent 创建自主 Agent
- LLM 自主决策选择工具并汇总结果

## 面试要点

本项目涵盖 AI 应用开发面试高频考点：

- **RAG 原理**：加载 -> 切分 -> Embedding -> 向量库 -> 检索 -> 生成
- **Chunk Size / Overlap**：控制文本块粒度和语义连续性
- **向量数据库**：ANN 近似最近邻搜索 (HNSW 索引)
- **Chain vs Agent**：固定流水线 vs LLM 自主决策
- **Prompt Engineering**：模板设计、上下文拼接、Few-shot
