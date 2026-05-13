from collections.abc import Iterator

from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from agent.base_agent import BaseAgent
from utils.logger import logger
from workflow.nodes import agent_think_node, route_tools, tool_node
from workflow.state import AgentState


class GraphAgent(BaseAgent):
    def __init__(self):
        self.graph = self.build_agent()
        self.messages: list[BaseMessage] = []

    def build_agent(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", agent_think_node)
        workflow.add_node("tools", tool_node)

        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges(
            "agent",
            route_tools,
            {"tools": "tools", "__end__": END},
        )
        workflow.add_edge("tools", "agent")
        return workflow.compile()

    def reset(self) -> None:
        self.messages = []
        logger.info("GraphAgent 会话上下文已清空")

    def run(self, query: str) -> str:
        current_messages = [*self.messages, HumanMessage(content=query)]
        res = self.graph.invoke({"messages": current_messages})
        self.messages = list(res["messages"])
        answer = res["messages"][-1].content
        logger.info("GraphAgent 回答完成")
        return answer

    def run_stream(self, query: str) -> Iterator[str]:
        current_messages = [*self.messages, HumanMessage(content=query)]
        final_messages: list[BaseMessage] | None = None

        for mode, event in self.graph.stream(
            {"messages": current_messages},
            stream_mode=["messages", "values"],
        ):
            if mode == "messages":
                chunk, metadata = event
                if metadata.get("langgraph_node") != "agent":
                    continue
                if isinstance(chunk, AIMessageChunk) and not chunk.tool_call_chunks:
                    content = chunk.content
                    if isinstance(content, str) and content:
                        yield content
            elif mode == "values" and event.get("messages"):
                final_messages = list(event["messages"])

        if final_messages is not None:
            self.messages = final_messages
        logger.info("GraphAgent 流式回答完成")
