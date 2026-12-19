from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import CharacterTextSplitter

loader=PyPDFLoader("./langchain/6.loaders/files/8. AJAX.pdf")
docs=loader.load()

splitter=CharacterTextSplitter(separator="",chunk_size=300,chunk_overlap=40)

chunks=splitter.split_documents(docs)

print(chunks[10].page_content)



