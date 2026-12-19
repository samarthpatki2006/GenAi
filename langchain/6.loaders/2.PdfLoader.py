from langchain_community.document_loaders import PyPDFLoader

loader=PyPDFLoader("./6.loaders/files/8. AJAX.pdf")
docs=loader.load()

print(docs[0].page_content)
