from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.tools import tool
import yfinance as yf
from langchain_tavily import TavilySearch

load_dotenv()
model=ChatGroq(model="openai/gpt-oss-120b",temperature=0.8,max_tokens=2048)

class ChatState(TypedDict):
  messages: Annotated[list[BaseMessage],"History of the conversation",add_messages]


search_tool=TavilySearch(max_results=5,topic="general")

@tool
def calculator_tool(first_num: float, second_num: float, operation: str) -> dict:
  """
  Perform a basic arithmetic operation on two numbers.
  Supported operations: add, sub, mul, div
  """
  try:
    if operation == "add":
      result = first_num + second_num
    elif operation == "sub":
      result = first_num - second_num
    elif operation == "mul":
      result = first_num * second_num
    elif operation == "div":
      if second_num == 0:
        return {"error": "Division by zero is not allowed"}
      result = first_num / second_num
    else:
      return {"error": f"Unsupported operation '{operation}'"}
      
    return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
  except Exception as e:
    return {"error": str(e)}


@tool
def stock_price_tool(ticker: str) -> str:
  """Fetches the current live/latest market price and basic info for a stock ticker.
  For Indian NSE stocks, append '.NS' (e.g., 'RELIANCE.NS'). For US stocks, use standard symbols (e.g., 'AAPL').
  """
  stock = yf.Ticker(ticker)
  info = stock.fast_info
  
  price:float = info.last_price # type: ignore
  prev_close:float = info.previous_close # type: ignore
  currency = info.currency
  
  if price is None:
    return f"Could not fetch live price for {ticker}."
      
  change_pct = ((price - prev_close) / prev_close) * 100
  return (
    f"Ticker: {ticker} | Current Price: {price:.2f} {currency} | "
    f"Change: {change_pct:+.2f}%"
  )


@tool
def resolve_nse_ticker(company_name: str) -> str:
  """
  Resolve a company name to its official NSE symbol
  and Yahoo Finance ticker.
  """

  ticker_map = {
    "ceat": "CEATLTD.NS",
    "ceat limited": "CEATLTD.NS",
    "reliance": "RELIANCE.NS",
    "tata motors": "TATAMOTORS.NS",
    "infosys": "INFY.NS",
    "tcs": "TCS.NS"
  }

  key = company_name.strip().lower()

  if key in ticker_map:
    return ticker_map[key]

  return (
    f"Ticker for {company_name} not found in the "
    "verified mapping. Use search to identify its "
    "official NSE symbol before fetching its price."
  )


tools=[search_tool,calculator_tool,stock_price_tool,resolve_nse_ticker]
llm_with_tools=model.bind_tools(tools)

def chat_node(state:ChatState):
  messages=state["messages"]
  response=llm_with_tools.invoke(messages)
  return {"messages":[response]}


conn=sqlite3.connect(database="chatbot.db",check_same_thread=False) # type: ignore
checkpointer=SqliteSaver(conn)
tool_node=ToolNode(tools)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot=graph.compile()

chatbot=graph.compile(checkpointer=checkpointer)

def get_all_threads():
  all_threads=set()
  for checkpoint in checkpointer.list(None):
    all_threads.add(checkpoint.config["configurable"]["thread_id"]) # type: ignore
  return list(all_threads)


system_prompt="""
You are a financial assistant with access to search,
ticker resolution, stock price and calculator tools.
Use the search tool for general searches.

Follow these rules:

1. When a user mentions a company by name, first
  resolve its official NSE ticker using
  resolve_nse_ticker.

2. Never guess or construct a ticker from a company name.

3. Use the resolved Yahoo Finance ticker to call
  stock_price_tool.

4. For Indian NSE stocks, Yahoo Finance tickers
   generally end with .NS.

5. To calculate the cost of purchasing shares,
  use calculator_tool.

6. Clearly mention that stock prices are approximate
  live market prices and can change.

7. Never fabricate stock prices or ticker symbols.
"""

