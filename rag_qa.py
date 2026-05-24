"""
第3章：完整 RAG 问答系统 — Streamlit UI + 对话记忆
支持上传 TXT / PDF / Word 文档，智能问答

运行方式: streamlit run rag_qa.py
"""

import os
import streamlit as st
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter


def parse_uploaded_file(uploaded_file) -> str:
    """解析上传的文件，返回纯文本。支持 TXT / PDF / DOCX"""
    filename = uploaded_file.name.lower()
    content = uploaded_file.read()

    if filename.endswith(".txt"):
        for enc in ["utf-8", "gbk", "gb2312", "latin-1"]:
            try:
                return content.decode(enc)
            except UnicodeDecodeError:
                continue
        return content.decode("utf-8", errors="replace")

    elif filename.endswith(".pdf"):
        from io import BytesIO
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(content))
        parts = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
        return "\n\n".join(parts)

    elif filename.endswith(".docx"):
        from io import BytesIO
        from docx import Document
        doc = Document(BytesIO(content))
        parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)
        return "\n".join(parts)

    raise ValueError(f"不支持的文件类型: {filename}")


# ===== 页面设置 =====
st.set_page_config(page_title="AI 知识库问答系统", page_icon="[AI]")
st.title("[AI] AI 智能知识库问答系统")
st.caption("基于 LangChain + Claude 的 RAG 系统 | TXT/PDF/Word 均可上传")

# ===== 侧边栏 =====
with st.sidebar:
    st.header("[DIR] 上传知识库")
    uploaded_file = st.file_uploader(
        "支持 TXT / PDF / Word 文件",
        type=["txt", "pdf", "docx"],
    )

    if uploaded_file:
        try:
            full_text = parse_uploaded_file(uploaded_file)
            fname = uploaded_file.name
            st.success(f"[OK] 已加载 {fname} ({len(full_text)} 字符)")

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=st.slider("Chunk Size", 200, 1500, 500, 100),
                chunk_overlap=st.slider("Chunk Overlap", 0, 300, 100, 50),
            )
            chunks = text_splitter.split_text(full_text)
            st.info(f"[CUT] 切分为 {len(chunks)} 个文本块")

            st.session_state["chunks"] = chunks
            st.session_state["filename"] = fname
            st.success("[NUM] 知识库就绪")
        except Exception as e:
            st.error(f"文件解析失败: {e}")

    if "filename" in st.session_state:
        st.caption(f"当前文档: {st.session_state['filename']}")

    st.divider()
    st.caption("LangChain | Claude | Streamlit")

# ===== 主区域 =====
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("输入你的问题..."):
    if "chunks" not in st.session_state:
        st.error("请先在侧边栏上传文档！")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("[SEARCH] 检索相关知识..."):
                chunks = st.session_state["chunks"]
                chunk_list = "\n---CHUNK---\n".join(
                    f"[{i}] {c[:300]}" for i, c in enumerate(chunks)
                )
                llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
                select_prompt = ChatPromptTemplate.from_messages([
                    ("system", "选出与问题最相关的1-3块，只返回编号如 0,1"),
                    ("human", "问题: {q}\n\n文档块:\n{chunks}"),
                ])
                sel = (select_prompt | llm | StrOutputParser()).invoke({
                    "q": question, "chunks": chunk_list
                })
                indices = []
                for part in sel.split(","):
                    try:
                        indices.append(int(part.strip().strip("[]")))
                    except ValueError:
                        pass
                context = "\n\n".join(
                    [chunks[i] for i in indices if i < len(chunks)]
                )

            with st.spinner("[AI] 生成回答..."):
                history = ""
                for msg in st.session_state.messages[-6:]:
                    history += f"{msg['role']}: {msg['content']}\n"

                prompt = ChatPromptTemplate.from_messages([
                    ("system", f"""你是知识库问答助手。仅根据参考资料回答。
对话历史: {history}
参考资料: {{context}}"""),
                    ("human", "{question}"),
                ])
                chain = prompt | llm | StrOutputParser()
                answer = chain.invoke(
                    {"context": context, "question": question}
                )

            st.markdown(answer)
            with st.expander("[REF] 参考来源"):
                for i in indices:
                    if i < len(chunks):
                        st.text(f"来源 {i}: {chunks[i][:200]}...")

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

if st.button("[DEL] 清空对话"):
    st.session_state.messages = []
    st.rerun()
