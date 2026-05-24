"""
第1章：LangChain 基础 — Prompt Template + LLM Chain
对应 Microsoft langchain-for-beginners 第1-2章

学完你能回答面试题：
- LangChain 的 Chain 是什么？怎么用？
- Prompt Template 的作用是什么？
"""

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

# ===== 1. 最简单的调用 =====
print("=" * 50)
print("1. 直接调用 LLM")
print("=" * 50)

llm = ChatAnthropic(
    model="claude-sonnet-4-6",  # 或 claude-haiku-4-5（更快更便宜）
    temperature=0.7,
)

response = llm.invoke("用一句话解释什么是 LangChain")
print(f"回答: {response.content}\n")


# ===== 2. Prompt Template =====
print("=" * 50)
print("2. 使用 Prompt Template")
print("=" * 50)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，用{style}的风格回答问题。"),
    ("human", "{question}"),
])

# 填充模板 → 发给 LLM
messages = prompt.invoke({
    "role": "Python编程导师",
    "style": "通俗易懂",
    "question": "什么是RAG？",
})
response = llm.invoke(messages)
print(f"回答: {response.content}\n")


# ===== 3. Chain（链式调用）=====
print("=" * 50)
print("3. LCEL Chain（LangChain 核心概念）")
print("=" * 50)

# Chain = 把多个步骤串起来：prompt | llm | output_parser
chain = prompt | llm | StrOutputParser()

# 一行调用
result = chain.invoke({
    "role": "AI面试官",
    "style": "简洁专业",
    "question": "Python中列表和元组的区别是什么？",
})
print(f"回答: {result}\n")

print("[OK] 第1章完成！你已理解: LLM调用 -> Prompt Template -> Chain")
