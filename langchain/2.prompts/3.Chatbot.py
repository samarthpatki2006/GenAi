from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage,BaseMessage

# All the messages are derived from parent class BaseMessage
# Here although we are using different roles , its not dynamic we cannot invoke at run time, This is just an simpler way of maintaining history.

load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=100)
chat_history:list[BaseMessage]=[
  SystemMessage(content="You are an helpful AI Assitant. Respond to my latest query and take the entire conversation history as your reference.")
]

while(True):
  user_input=input("You: ")
  if user_input=="exit":
    break

  chat_history.append(HumanMessage(content=user_input))
  res=model.invoke(chat_history)
  print("AI: ",res.content)
  chat_history.append(AIMessage(content=res.content))
