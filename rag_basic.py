"""
第2章：RAG 基础 — 文档加载 → 文本切分 → 检索 → 生成
对应 Microsoft langchain-for-beginners 第3-5章

学完你能回答面试题：
- RAG 的完整流程是什么？
- Chunk Size 和 Overlap 的作用？
- 向量数据库为什么能快速检索？

注：本演示使用 Anthropic API 做检索（无需下载 embedding 模型）。
    生产环境中这段会替换为 ChromaDB + Embedding 向量检索。
"""

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

print("=" * 60)
print("RAG 完整流程演示")
print("=" * 60)

# ===== Step 1-2: 准备并加载知识库 =====
SAMPLE_DOC = "sample_knowledge.txt"
if not os.path.exists(SAMPLE_DOC):
    with open(SAMPLE_DOC, "w", encoding="utf-8") as f:
        f.write("""
LangChain 是一个用于开发由大语言模型驱动的应用程序的框架。
它提供了以下核心功能：
1. LLM Chain：将多个调用串联成管道
2. Prompt Template：可复用的提示词模板
3. RAG（检索增强生成）：让 LLM 能访问外部知识库
4. Agent：让 LLM 自主决定使用哪些工具
5. Memory：让对话具有记忆能力

RAG 的工作流程是：
第一步：加载文档（Document Loader）
第二步：将文档切分成小块（Text Splitter），每块大小称为 chunk_size
第三步：将每块文本转换为向量（Embedding），常用模型如 text-embedding-3-small
第四步：将向量存入向量数据库（Vector Store），如 ChromaDB、FAISS、Milvus
第五步：用户提问时，将问题也转为向量
第六步：在向量数据库中搜索最相似的文档块（余弦相似度 / 欧氏距离）
第七步：将检索到的文档块和用户问题一起发给 LLM
第八步：LLM 基于检索内容生成回答

Chunk Size 的选择很重要：
- 太小（如 100 tokens）：语义不完整，检索准确度下降
- 太大（如 4000 tokens）：检索精度差，而且容易超出 LLM 上下文窗口
- 推荐：500-1500 tokens，具体看文档类型

Chunk Overlap 的作用是防止语义在切分边界断裂：
- 如果 Chunk Size=1000, Overlap=200，相邻两块会有 200 字符重叠
- 这样即使一个完整意思被切在两块之间，也能通过重叠找回

向量数据库能快速检索的原因：
- 使用 ANN（近似最近邻）索引算法，如 HNSW（分层可导航小世界图）
- 将 O(n) 的暴力搜索降为 O(log n)
- 常用相似度计算：余弦相似度（cosine）、点积（dot product）、欧氏距离（L2）
""")

with open(SAMPLE_DOC, "r", encoding="utf-8") as f:
    full_text = f.read()
print(f"\n[Step 1-2] 加载文档: {len(full_text)} 字符")

# ===== Step 3: 文本切分 =====
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", "。", "，", " ", ""],
)
# 手动切分（避免 langchain_community 依赖）
chunks = text_splitter.split_text(full_text)
print(f"\n[Step 3] 文本切分: {len(chunks)} 个块")
for i, chunk in enumerate(chunks):
    print(f"   Chunk {i+1}: {chunk[:80]}...")

# ===== Step 4-5: 检索（用 LLM 挑选相关块）=====
# 生产环境 = Embedding + 向量数据库
# 本演示 = LLM-based 检索（同样展示 RAG 概念）
question = "RAG的工作流程是什么？"

llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# 让 LLM 选出最相关的 chunk
chunk_list = "\n---CHUNK---\n".join(
    f"[{i}] {c}" for i, c in enumerate(chunks)
)
select_prompt = ChatPromptTemplate.from_messages([
    ("system", """从以下文档块中选出与问题最相关的1-2块，只返回块编号，如 "0,2"。

文档块：
{chunks}"""),
    ("human", "{question}"),
])
selection = (select_prompt | llm | StrOutputParser()).invoke({
    "chunks": chunk_list, "question": question
})
print(f"\n[Step 4-5] LLM 选出相关块: {selection.strip()}")

# ===== Step 6-7: 用选出的块生成回答 =====
selected_indices = []
for part in selection.split(","):
    try:
        selected_indices.append(int(part.strip().strip("[]")))
    except ValueError:
        pass

context = "\n\n".join([chunks[i] for i in selected_indices if i < len(chunks)])
print(f"\n[Step 6-7] 检索到的上下文 ({len(context)} 字符)")

# ===== Step 8: 生成 =====
print(f"\n[Step 8] 生成回答...")
prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个知识问答助手。请仅根据以下参考资料回答问题。
如果参考资料中没有，请诚实地说"参考资料中没有"。

参考资料：
{context}"""),
    ("human", "{question}"),
])
chain = prompt | llm | StrOutputParser()
result = chain.invoke({"context": context, "question": question})

print(f"\n{'='*60}")
print(f"问题: {question}")
print(f"回答: {result}")
print(f"\n[OK] RAG 完整流程跑通！")
print("面试要点: 加载->切分->Embedding(向量化)->向量库存储->检索->生成")
print("         Chunk Size 控制粒度, Overlap 防止语义断裂")
print("         向量库用 ANN 索引(HNSW)实现快速近似搜索")
