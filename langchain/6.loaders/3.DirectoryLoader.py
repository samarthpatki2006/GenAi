from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader 

loader=DirectoryLoader(
  path="./6.loaders/files/",
  glob="*.pdf",
  loader_cls=PyPDFLoader # type: ignore
)

# docs=loader.load() #brings all the document into ram then load it
docs=loader.lazy_load() #brings a document in ram loads it and then moves it back to hard drive, then brings second doc

for d in docs:
  print(d.metadata)