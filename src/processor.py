
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def process_financial_docs(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    # Financial docs need precision; smaller chunks help avoid losing numbers
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=50,
        add_start_index=True
    )
    return text_splitter.split_documents(documents)