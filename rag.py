"""RAG logic for document Q&A."""

import tempfile
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


def load_documents(uploaded_files) -> list[Document]:
    """Load documents from uploaded files (PDF, TXT, DOCX)."""
    documents = []

    for uploaded_file in uploaded_files:
        suffix = Path(uploaded_file.name).suffix.lower()

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(tmp_path)
            elif suffix == ".txt":
                loader = TextLoader(tmp_path)
            elif suffix in (".docx", ".doc"):
                loader = Docx2txtLoader(tmp_path)
            else:
                continue

            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name
            documents.extend(docs)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    return documents


def create_vector_store(documents: list[Document]) -> FAISS:
    """Chunk documents and create FAISS vector store."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)

    return vector_store


def create_qa_chain(vector_store: FAISS, groq_api_key: str):
    """Create a QA chain with retriever and LLM."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    llm = ChatGroq(
        api_key=groq_api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=0,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based on the provided context.
Use only the context below to answer. If you cannot find the answer in the context, say so.

Context:
{context}"""),
        ("human", "{question}"),
    ])

    return {"retriever": retriever, "llm": llm, "prompt": prompt}


def ask_question(chain: dict, question: str) -> tuple[str, list[Document]]:
    """Query the chain and return answer with source documents."""
    retriever = chain["retriever"]
    llm = chain["llm"]
    prompt = chain["prompt"]

    source_docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in source_docs)

    messages = prompt.invoke({"context": context, "question": question})
    response = llm.invoke(messages)

    return response.content, source_docs
