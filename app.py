"""Streamlit UI for Personal Document Q&A Bot."""

import os

import streamlit as st
from dotenv import load_dotenv

from rag import load_documents, create_vector_store, create_qa_chain, ask_question

load_dotenv()

st.set_page_config(page_title="Document Q&A Bot", page_icon="📚")
st.title("📚 Personal Document Q&A Bot")

# Sidebar for file upload
with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents", disabled=not uploaded_files):
        with st.spinner("Processing documents..."):
            documents = load_documents(uploaded_files)

            if not documents:
                st.error("No documents could be loaded.")
            else:
                vector_store = create_vector_store(documents)

                groq_api_key = os.getenv("GROQ_API_KEY")
                if not groq_api_key:
                    st.error("GROQ_API_KEY not found in environment.")
                else:
                    st.session_state.qa_chain = create_qa_chain(vector_store, groq_api_key)
                    st.session_state.doc_count = len(documents)
                    st.success(f"Processed {len(documents)} document(s)!")

    if "doc_count" in st.session_state:
        st.info(f"📄 {st.session_state.doc_count} document(s) loaded")

# Main area for Q&A
if "qa_chain" not in st.session_state:
    st.info("👈 Upload documents and click 'Process Documents' to get started.")
else:
    question = st.text_input("Ask a question about your documents:")

    if question:
        with st.spinner("Thinking..."):
            answer, source_docs = ask_question(st.session_state.qa_chain, question)

        st.markdown("### Answer")
        st.write(answer)

        st.markdown("### Sources")
        for i, doc in enumerate(source_docs, 1):
            source_name = doc.metadata.get("source", "Unknown")
            with st.expander(f"Source {i}: {source_name}"):
                st.write(doc.page_content)
