from langchain_core.messages import SystemMessage
from langgraph.graph import END

from config.llm_config import get_llm
from workflow.state import AgentState


llm = get_llm()

SYSTEM_PROMPT = (
    "你是文档结构化抽取项目中的通用助手。"
    "当前项目重点是把产品套餐文档解析为 schema JSON；"
    "不要依赖旧销售套餐工具或产品目录。"
)


def agent_think_node(state: AgentState) -> AgentState:
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [response]}


def route_tools(state: AgentState):
    return END
