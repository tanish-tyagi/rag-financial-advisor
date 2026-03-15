import streamlit as st
from src.processor import process_financial_docs
from src.engine import FinAdvisor
import os

st.set_page_config(page_title="Fin-AI Advisor", page_icon="💰")
st.title("📊 Personal Financial RAG Advisor")

# Keep the engine in memory across reruns
if "advisor" not in st.session_state:
    st.session_state.advisor = FinAdvisor()

# Sidebar for PDF Upload
with st.sidebar:
    st.header("1. Upload Data")
    uploaded_file = st.file_uploader("Upload Financial Report (PDF)", type="pdf")
    
    if uploaded_file:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        with st.spinner("Processing local vectors..."):
            chunks = process_financial_docs("temp.pdf")
            st.session_state.advisor.create_vector_db(chunks)
            st.success("Document Indexed In-Memory!")
        os.remove("temp.pdf")

# Chat UI
st.header("2. Ask Your Advisor")
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input():
    if not st.session_state.advisor.vector_db:
        st.error("Please upload a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)
        
        with st.spinner("Analyzing..."):
            response = st.session_state.advisor.get_response(prompt)
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.chat_message("assistant").write(response)