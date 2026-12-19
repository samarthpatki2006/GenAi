import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0.8,max_tokens=200)
st.header("Research Assistant")
user_input=st.text_input("Enter Your Prompt: ")

if st.button("Summarize"):
  res=model.invoke(user_input)
  st.write(res.content)