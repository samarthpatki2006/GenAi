# RAG with indexing, only builds the vector db once for subsequent rounds just fetch it from the index
import os
import json
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from langsmith import traceable
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


load_dotenv()
os.environ["LANGCHAIN_PROJECT"] = "RAG CHATBOT"
PDF_PATH="ajax.pdf"
INDEX_ROOT=Path(".indices")


embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048)


# Generate a unique key for each PDF/configuration
def get_index_key(pdf_path, chunk_size, chunk_overlap):
    h = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    metadata={
        "pdf_hash": h.hexdigest(),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"
    }
    return hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode()
    ).hexdigest()


@traceable(name="load_or_build_index")
def load_or_build_index(pdf_path,chunk_size=1000,chunk_overlap=150,force_rebuild=False):
    index_dir=INDEX_ROOT / get_index_key(pdf_path, chunk_size, chunk_overlap)
    if index_dir.exists() and not force_rebuild:
        return Chroma(
            persist_directory=str(index_dir),
            embedding_function=embeddings
        )

    docs=PyPDFLoader(pdf_path).load()
    splitter=RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
    splits=splitter.split_documents(docs)
    return Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(index_dir)
    )


prompt=ChatPromptTemplate.from_messages([
    ("system","Answer only from the provided context.If the answer is not present, say you don't know."),
    ("human","Question: {question}\n\nContext:\n{context}")
])


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


@traceable(name="pdf_rag_query")
def ask_pdf(question, force_rebuild=False):
    vectorstore = load_or_build_index(PDF_PATH,force_rebuild=force_rebuild)
    retriever = vectorstore.as_retriever(search_type="similarity",search_kwargs={"k": 10})
    parallel=(RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    }))
    chain = parallel| prompt| llm| StrOutputParser()
    return chain.invoke(question)


if __name__ == "__main__":
    print("PDF RAG ready!")
    question = input("\nQ: ").strip()
    answer = ask_pdf(question)
    print("\nA:", answer)
