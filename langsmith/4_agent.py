from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
load_dotenv()

search_tool=DuckDuckGoSearchRun()

llm = ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048)
prompt ="""You are an helpful assistant.Respond to my queries."""

agent=create_agent(
  tools=[search_tool],
  model=llm,
  system_prompt=prompt
)

messages=[
  HumanMessage("Who is the current Indian ODI cricket team captain.")
]
response = agent.invoke({"messages":messages}) # type: ignore
print(response["messages"][-1].content)