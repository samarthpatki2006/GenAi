# A simple RAG, track only runnables
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv() 
os.environ["LANGCHAIN_PROJECT"]="RAG CHATBOT"
PDF_PATH = "ajax.pdf"

# 1) Load PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# 2) Chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
splits = splitter.split_documents(docs)

# 3) Embed + index
emb =HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vs = Chroma.from_documents(
  documents=docs,
  embedding=emb,
  persist_directory="./db"
)
retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# 4) Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

# 5) Chain
llm = ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048)

def format_docs(docs): return "\n\n".join(d.page_content for d in docs)

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})
parser=StrOutputParser()
chain = parallel | prompt | llm | parser
config={
  "run_name":"rag_sample",
  "tags":["rag","embeddings","chromadb"],
  "metadata":{
    "llm":"ChatGroq openai-oss-120b",
    "vectordb":"chroma",
    "embedding":"HF-sentence-transformer",
  }
}
# 6) Ask questions
print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
q = "Explain all the status codes used in xhr"
ans = chain.invoke(q.strip(),config=config) # type: ignore
print("\nA:", ans)
