from langchain_community.document_loaders import WebBaseLoader 
from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate 
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048) # pyright: ignore[reportCallIssue]
parser=StrOutputParser()

loader=WebBaseLoader("https://www.amazon.in/s?k=macbook&crid=2OUUIFXJ5RO8Q&sprefix=macboo%2Caps%2C324&ref=nb_sb_noss_2")

docs=loader.load()

prompt=PromptTemplate(
  template="Please summarize this product: {prod}",
  input_variables=["prod"]
)

chain=prompt | model | parser
res=chain.invoke({"prod":docs})
print(res)
