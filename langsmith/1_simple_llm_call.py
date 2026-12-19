from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = PromptTemplate.from_template("{question}")

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048)
parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({"question": "Which model am i chatting to?"})
print(result)
