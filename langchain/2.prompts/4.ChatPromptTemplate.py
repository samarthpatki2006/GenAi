# PromptTemplate used when we are calling the llm only once
# ChatPrompt template is used when we have different roles

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()
model=ChatGroq(model="openai/gpt-oss-120b",temperature=1.2,max_tokens=128)
messages=[
  ("system","You are an {domain} assistant, You will help answer my queries, If you are not sure of your response , Please reply Not Sure"),
  ("human","{query}")
]
chat_template=ChatPromptTemplate(messages)
prompt=chat_template.invoke({
  "domain":"medical",
  "query":"Medicines for fever, sore throat, body pain, fatigue"
})
# res=model.invoke(prompt)
print(prompt)

