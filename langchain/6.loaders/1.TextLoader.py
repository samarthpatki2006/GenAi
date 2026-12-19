from langchain_community.document_loaders import TextLoader

loader=TextLoader("./6.loaders/files/text.txt")
docs=loader.load()

print(docs)