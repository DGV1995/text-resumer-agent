from langchain_core.messages.system import SystemMessage
from langgraph.graph import MessagesState

from text_resumer.llm import llm_with_tools


# Assistant node
def assistant(state: MessagesState):
    """
    This node will read the HumanMessage from the graph state and update the graph state
    with the response message.
    """

    sys_msg = SystemMessage(
        content="You are a helpful assistant tasked with resuming long text inputs."
    )

    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}
