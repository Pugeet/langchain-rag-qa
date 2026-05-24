"""
第4章：Agent 工具调用 — LLM 自主决定使用什么工具
对应 Microsoft langchain-for-beginners 第8-9章

面试金句: Chain 是固定流程 A->B->C，Agent 是 LLM 自主决策选择工具。
"""

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain.agents import create_agent
import math
import json


# ===== 定义工具 (Tool) =====
# 工具就是普通 Python 函数 + @tool 装饰器

@tool
def calculator(expression: str) -> str:
    """计算数学表达式。输入如: 2+3*4 或 sqrt(16) 或 100/3"""
    try:
        allowed = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
                    "pi": math.pi, "abs": abs, "round": round, "pow": pow}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算出错: {e}"


@tool
def get_current_time() -> str:
    """获取当前日期和时间"""
    from datetime import datetime
    return datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")


@tool
def search_knowledge(query: str) -> str:
    """搜索内部知识库。输入查询关键词，返回相关知识。"""
    knowledge = {
        "python": "Python 是解释型、面向对象的高级编程语言，由 Guido van Rossum 于 1991 年发布。广泛用于 Web 开发、数据科学、AI。",
        "langchain": "LangChain 是开发 LLM 应用的框架，提供 Chains、Agents、RAG、Memory 等核心组件。",
        "rag": "RAG（检索增强生成）结合信息检索和文本生成，让 LLM 能访问外部知识库，解决幻觉问题。",
        "agent": "Agent 是能自主决策的 AI 系统，根据用户输入选择使用哪些工具（Tool）来完成任务。",
    }
    for key, value in knowledge.items():
        if key in query.lower():
            return value
    return f"未找到关于 '{query}' 的知识。"


# ===== 创建 Agent =====
print("=" * 60)
print("Agent 工具调用演示")
print("=" * 60)

llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

tools = [calculator, get_current_time, search_knowledge]

# LangChain 1.x 使用 create_agent
agent = create_agent(llm, tools)

# ===== 测试 =====
questions = [
    "现在几点了？",
    "计算 (123 + 456) * 7 / 3 的结果",
    "什么是 RAG？",
    "帮我算一下圆的面积，半径是 5。然后解释 Python 是什么。",
]

for q in questions:
    print(f"\n{'='*60}")
    print(f"用户: {q}")
    print("-" * 40)
    result = agent.invoke({"messages": [{"role": "user", "content": q}]})
    # 取最后一条消息作为最终回答
    msgs = result.get("messages", [])
    final = msgs[-1].content if msgs else "无回答"
    print(f"回答: {final}")

print("\n[OK] Agent 演示完成！")
print("面试要点: Agent = LLM + Tools，LLM 自主决策调用哪个工具")
print("         Chain 是固定流水线，Agent 是自主决策")
