from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
import streamlit as st

load_dotenv()
model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=1024)

# The effective way of maintaing history with different roles and dynamic behaviour

chat_template=ChatPromptTemplate([
  ("system","You are an expert in {domain}. When giving suggestions, opinions, or explanations, keep your responses clear, practical, and brief (about 5-6 sentences)."),
  MessagesPlaceholder(variable_name="chat_history"),
  ("human","Based on your knowledge explain/respond briefly: {query}")
])

st.header("Multi Domain Chatbot")
user_domain = st.selectbox(
  "Choose a domain",
  ["Medical", "Sports", "Education", "Research"]
)
chat_history=[]

user_query = st.text_input("Enter your prompt")

if st.button("Submit") and user_query:
  chain = chat_template | model
  response = chain.invoke({
    "domain": user_domain,
    "chat_history": chat_history,
    "query": user_query
  })

  # Update conversation history
  chat_history.append(
    HumanMessage(content=user_query)
  )

  chat_history.append(
    AIMessage(content=response.content)
  )

  print(response.content)

# Display conversation history
for message in chat_history:
  if isinstance(message, HumanMessage):
    with st.chat_message("user"):
      st.write(message.content)

  elif isinstance(message, AIMessage):
    with st.chat_message("assistant"):
      st.write(message.content)
