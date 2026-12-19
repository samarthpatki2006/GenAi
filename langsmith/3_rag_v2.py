# A simple RAG, but also track all the python functions using the decorator traceable, but generates two traces, one for the main one and other for the set_up_pipeline traceable function
import os
from dotenv import load_dotenv
from langsmith import traceable 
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


@traceable(name="load_pdf")
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    return loader.load()  # list[Document]

@traceable(name="split_documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)

@traceable(name="build_vectorstore")
def build_vectorstore(splits):
    emb =HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vs = Chroma.from_documents(splits, emb)
    return vs

@traceable(name="setup_pipeline")
def setup_pipeline(pdf_path: str):
    docs = load_pdf(pdf_path)
    splits = split_documents(docs)
    vs = build_vectorstore(splits)
    return vs


llm = ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# Build the index under traced setup
vectorstore = setup_pipeline(PDF_PATH)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough(),
})

chain = parallel | prompt | llm | StrOutputParser()


print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
q="What is synchronus vs asynchronus"

config={
  "run_name":"rag_sample_with_traceable",
  "tags":["rag","embeddings","chromadb"],
  "metadata":{
    "llm":"ChatGroq openai-oss-120b",
    "vectordb":"chroma",
    "embedding":"HF-sentence-transformer",
  }
}

ans = chain.invoke(q, config=config) # type: ignore
print("\nA:", ans)
