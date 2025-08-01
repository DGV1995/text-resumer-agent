from langchain_openai import ChatOpenAI

from text_resumer.tools import tools

llm = ChatOpenAI(model="gpt-4o-mini")
llm_with_tools = llm.bind_tools(tools)
