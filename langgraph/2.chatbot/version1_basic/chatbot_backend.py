from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()
model=ChatGroq(model="openai/gpt-oss-120b",temperature=0.8,max_tokens=2048)

class ChatState(TypedDict):
  messages: Annotated[list[BaseMessage],"History of the conversation",add_messages]

def chat_node(state:ChatState):
  messages=state["messages"]
  response=model.invoke(messages).content
  return {"messages":[response]}

checkpointer=MemorySaver()
graph=StateGraph(ChatState)

graph.add_node("chat_node",chat_node)
graph.add_edge(START,"chat_node")
graph.add_edge("chat_node",END)

chatbot=graph.compile(checkpointer=checkpointer)