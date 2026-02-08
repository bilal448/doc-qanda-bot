# Personal Document Q&A Bot

A Retrieval-Augmented Generation (RAG) application that lets you upload documents and ask questions about their content. Built with LangChain, Groq, and Streamlit.

## Features

- **Multi-file upload**: Support for PDF, TXT, and DOCX files
- **In-memory processing**: No data persistence, documents cleared on restart
- **Source transparency**: See which document chunks were used to generate answers
- **Fast inference**: Uses Groq's LLama 3.3 70B model for quick responses

## Tech Stack

| Component | Technology |
|-----------|------------|
| LLM | Groq (LLama 3.3 70B) |
| Embeddings | HuggingFace (all-MiniLM-L6-v2) |
| Vector Store | FAISS (in-memory) |
| Framework | LangChain |
| UI | Streamlit |

## Setup

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure API key

Create a `.env` file with your Groq API key:

```
GROQ_API_KEY=your_api_key_here
```

Get your free API key at [console.groq.com](https://console.groq.com)

### 3. Run the app

```bash
uv run streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

1. **Upload documents** using the sidebar file uploader
2. Click **"Process Documents"** to create the vector store
3. **Ask questions** in the text input field
4. View the **answer** and **source chunks** used to generate it

## Project Structure

```
langchain/
├── app.py              # Streamlit UI
├── rag.py              # RAG logic (load, chunk, embed, query)
├── .env                # API key (not committed)
├── pyproject.toml      # Dependencies
├── local-context/      # Documentation
│   └── langchain-concepts.md
└── README.md
```

## How It Works

1. **Document Loading**: Files are loaded using LangChain document loaders (PyPDFLoader, TextLoader, Docx2txtLoader)

2. **Chunking**: Documents are split into 1000-character chunks with 200-character overlap using RecursiveCharacterTextSplitter

3. **Embedding**: Chunks are converted to vectors using the all-MiniLM-L6-v2 model

4. **Storage**: Vectors are stored in a FAISS index for fast similarity search

5. **Retrieval**: When you ask a question, the 4 most relevant chunks are retrieved

6. **Generation**: The LLM generates an answer using only the retrieved context

## Configuration

| Parameter | Value | Location |
|-----------|-------|----------|
| Chunk size | 1000 chars | `rag.py:49` |
| Chunk overlap | 200 chars | `rag.py:50` |
| Retrieved chunks (k) | 4 | `rag.py:62` |
| LLM temperature | 0 | `rag.py:67` |

## License

MIT
