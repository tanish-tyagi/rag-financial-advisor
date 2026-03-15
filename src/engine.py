from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class FinAdvisor:
    def __init__(self):
        # Local embeddings - No API keys needed
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        # Local LLM - Ensure you ran 'ollama pull llama3'
        self.llm = OllamaLLM(model="llama3")
        self.vector_db = None

    def create_vector_db(self, chunks):
        self.vector_db = FAISS.from_documents(chunks, self.embeddings)

    def get_response(self, query):
        template = """
        You are a cautious Financial Advisor. Use the following context to answer. 
        If you don't know, say "Information not found in document". 
        Be specific with numbers found in the text.

        Context: {context}
        Question: {question}
        Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        retriever = self.vector_db.as_retriever(search_kwargs={"k": 3})
        
        chain = (
            {"context": retriever, "question": RunnablePassthrough()}

            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain.invoke(query)