# LangChain for Beginners (本地版)

基于 Microsoft langchain-for-beginners 课程结构，使用 Anthropic Claude API 实现的 LangChain 入门项目。

## 章节

1. **hello_langchain.py** — LangChain 基础：Prompt Template + LLM Chain
2. **rag_basic.py** — RAG 基础：文档加载 → 向量化 → 检索 → 生成
3. **rag_qa.py** — 完整 RAG 问答系统：PDF问答 + 对话记忆
4. **agent_tools.py** — Agent 工具调用：LLM 自主决定使用什么工具

## 安装

```bash
pip install langchain langchain-community langchain-anthropic chromadb pypdf streamlit
```

## 运行

```bash
python hello_langchain.py
streamlit run rag_qa.py
```
