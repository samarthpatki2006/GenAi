from langchain_community.document_loaders import CSVLoader

loader=CSVLoader("./6.loaders/files/transformer_models_sample.csv")
docs=loader.load()

print(docs)