import streamlit as st
from typing import TypedDict, Literal
from chatbot_backend import chatbot, get_all_threads, system_prompt
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
import time
import uuid

class MessageType(TypedDict):
  message: str
  role: Literal["user", "assistant"]

def generate_threadId():
  thread_id=uuid.uuid4()
  return str(thread_id)

def create_new_chat():
  new_chat=generate_threadId()
  st.session_state["chat_history"].append(new_chat)
  st.session_state["message_history"]=[]
  st.session_state["chat_id"]=new_chat

def load_chat(chat_id):
  st.session_state["chat_id"]=chat_id
  snapshot=chatbot.get_state({"configurable":{"thread_id":chat_id}}).values
  messages=[]
  st.session_state["message_history"]=[]
  if "messages" in snapshot:
    messages=snapshot["messages"]
  for msg in messages:
    role=""
    if isinstance(msg,HumanMessage):
      role="user"
    else:
      role="assistant"
    message=msg.content
    st.session_state["message_history"].append({"role":role,"message":message})

# --------------------session--------------------------

if "chat_history" not in st.session_state:
  st.session_state["chat_history"]=get_all_threads()
  create_new_chat()


# ----------------sidebar------------------------------
st.sidebar.title("ChatHub")
new_chat_btn=st.sidebar.button("New Chat")

if new_chat_btn:
  create_new_chat()

st.sidebar.text("Recent Conversations")
for chat_id in st.session_state["chat_history"]:
  chat_btn=st.sidebar.button(chat_id)
  if chat_btn:
    load_chat(chat_id)




config={
  "configurable":{
    "thread_id":st.session_state["chat_id"]
  },
  "metadata":{
    "thread_id":st.session_state["chat_id"]
  },
  "run_name":"chat_turn"
}

st.title("AI Chatbot")
st.caption("Your intelligent conversational assistant")
st.text(f"Chat Id: {st.session_state['chat_id']}")


# Display previous messages
for msg in st.session_state["message_history"]:
  with st.chat_message(msg["role"]):
    st.write(msg["message"])

user_input = st.chat_input("Type here")

if user_input:
  user_msg: MessageType = {"message": user_input,"role": "user"}
  st.session_state["message_history"].append(user_msg)

  with st.chat_message("user"):
    st.write(user_input)


  with st.chat_message("assistant"):
    def ai_only_stream():
      for message_chunk,metadata in chatbot.stream(
        {"messages":[SystemMessage(content=system_prompt),HumanMessage(content=user_input)]},
        config=config, # type: ignore
        stream_mode="messages"
      ):
        if isinstance(message_chunk,AIMessage):
          yield message_chunk.content
    
    with st.spinner("Generating Response.."):
      ai_msg=st.write_stream(ai_only_stream())
  ai_msg_obj:MessageType={"role":"assistant","message":ai_msg} # type: ignore
  st.session_state["message_history"].append(ai_msg_obj)
