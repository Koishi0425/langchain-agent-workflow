from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END

from config.llm_config import get_llm
from workflow.state import AgentState


llm = get_llm()


def tool_node(state: AgentState) -> AgentState:
    return {"messages": []}

SYSTEM_PROMPT = (
    "你是企业项目中的通用主 Agent。"
    "当前未挂载业务工具时，请直接用简洁、可靠的自然语言回答。"
    "文档结构化抽取能力由独立的 document_extract_agent 提供，不在主 Agent 内部实现。"
)


def agent_think_node(state: AgentState) -> AgentState:
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [response]}


def route_tools(state: AgentState):
    messages = state["messages"]
    last_msg = messages[-1]
    if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
        return "tools"
    return END
