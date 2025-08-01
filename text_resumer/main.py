from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from text_resumer.nodes import assistant
from text_resumer.tools import tools

load_dotenv()


def build_graph():
    builder = StateGraph(MessagesState)

    # Nodes
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(tools))

    # Edges
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")

    return builder.compile()


def main():
    # Get raw text
    with open("text_resumer/resources/text.txt", encoding="utf-8") as file:
        raw_text = file.read()

    graph = build_graph()

    result = [HumanMessage(content=raw_text)]
    result = graph.invoke({"messages": result})

    for message in result["messages"]:
        message.pretty_print()


if __name__ == "__main__":
    main()
