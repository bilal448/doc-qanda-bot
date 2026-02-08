# LangChain Concepts in This Project

This document explains the core LangChain concepts used in the Personal Document Q&A Bot, with references to the actual code.

---

## Table of Contents

1. [RAG (Retrieval-Augmented Generation)](#1-rag-retrieval-augmented-generation)
2. [Document Loaders](#2-document-loaders)
3. [Text Splitters](#3-text-splitters)
4. [Embeddings](#4-embeddings)
5. [Vector Stores](#5-vector-stores)
6. [Retrievers](#6-retrievers)
7. [Chat Models (LLMs)](#7-chat-models-llms)
8. [Prompt Templates](#8-prompt-templates)
9. [Documents](#9-documents)
10. [Putting It All Together](#10-putting-it-all-together)

---

## 1. RAG (Retrieval-Augmented Generation)

**What is it?**

RAG is a technique that enhances LLM responses by first retrieving relevant information from a knowledge base, then using that information as context for generation. Instead of relying solely on the model's training data, RAG grounds responses in your specific documents.

**Why use it?**

- LLMs have knowledge cutoffs and can hallucinate
- Your documents contain domain-specific information the model wasn't trained on
- RAG provides traceable sources for answers

**The RAG Pipeline:**

```
User Question
     ↓
[Retriever] → Find relevant chunks from vector store
     ↓
[Context + Question] → Combined into prompt
     ↓
[LLM] → Generate answer based on context
     ↓
Answer + Sources
```

**In our code (`rag.py:82-95`):**

```python
def ask_question(chain: dict, question: str) -> tuple[str, list[Document]]:
    # 1. Retrieve relevant documents
    source_docs = retriever.invoke(question)

    # 2. Build context from retrieved docs
    context = "\n\n".join(doc.page_content for doc in source_docs)

    # 3. Generate answer using LLM with context
    messages = prompt.invoke({"context": context, "question": question})
    response = llm.invoke(messages)

    return response.content, source_docs
```

---

## 2. Document Loaders

**What are they?**

Document loaders are classes that load data from various sources (files, URLs, databases) and convert them into LangChain `Document` objects.

**Key concept:** Each loader is specialized for a specific format and handles the complexities of parsing that format.

**Loaders used in this project:**

| Loader | Format | Import |
|--------|--------|--------|
| `PyPDFLoader` | PDF files | `langchain_community.document_loaders` |
| `TextLoader` | Plain text | `langchain_community.document_loaders` |
| `Docx2txtLoader` | Word documents | `langchain_community.document_loaders` |

**In our code (`rag.py:15-43`):**

```python
def load_documents(uploaded_files) -> list[Document]:
    for uploaded_file in uploaded_files:
        suffix = Path(uploaded_file.name).suffix.lower()

        # Choose loader based on file type
        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
        elif suffix == ".txt":
            loader = TextLoader(tmp_path)
        elif suffix in (".docx", ".doc"):
            loader = Docx2txtLoader(tmp_path)

        # Load returns list of Document objects
        docs = loader.load()
```

**Important:** Loaders return `Document` objects with:
- `page_content`: The actual text
- `metadata`: Dictionary with source info (filename, page number, etc.)

---

## 3. Text Splitters

**What are they?**

Text splitters break large documents into smaller chunks. This is essential because:
1. Embeddings work better on focused content
2. LLMs have context limits
3. Smaller chunks = more precise retrieval

**RecursiveCharacterTextSplitter**

The most commonly used splitter. It tries to split on natural boundaries in order:
1. Paragraphs (`\n\n`)
2. Lines (`\n`)
3. Sentences (`. `)
4. Words (` `)
5. Characters

This preserves semantic meaning better than splitting at arbitrary positions.

**Key parameters:**

| Parameter | Description | Our Value |
|-----------|-------------|-----------|
| `chunk_size` | Maximum characters per chunk | 1000 |
| `chunk_overlap` | Characters shared between chunks | 200 |

**Why overlap?** Context at chunk boundaries would be lost without overlap. A sentence might be cut in half - overlap ensures the full sentence appears in at least one chunk.

**In our code (`rag.py:46-52`):**

```python
def create_vector_store(documents: list[Document]) -> FAISS:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents)
```

---

## 4. Embeddings

**What are they?**

Embeddings convert text into numerical vectors (arrays of numbers). These vectors capture semantic meaning - similar text produces similar vectors.

**Why needed?**

Computers can't understand text directly. By converting text to vectors, we can:
- Calculate similarity between texts using math (cosine similarity)
- Store and search text efficiently in vector databases

**all-MiniLM-L6-v2 Model**

We use HuggingFace's `all-MiniLM-L6-v2`:
- **Free**: No API costs, runs locally
- **Fast**: Small model (80MB), quick inference
- **Quality**: Good performance for general text
- **Dimensions**: Produces 384-dimensional vectors

**In our code (`rag.py:54-55`):**

```python
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(chunks, embeddings)
```

**How it works:**

```
"What is machine learning?"
        ↓
   [Embedding Model]
        ↓
[0.023, -0.156, 0.089, ..., 0.042]  # 384 numbers
```

---

## 5. Vector Stores

**What are they?**

Vector stores are specialized databases for storing and searching embedding vectors. They enable efficient similarity search - finding vectors (and their associated text) most similar to a query vector.

**FAISS (Facebook AI Similarity Search)**

We use FAISS because:
- **In-memory**: No external database needed
- **Fast**: Optimized for similarity search
- **Simple**: Easy to set up for prototypes

**How similarity search works:**

1. Your question is embedded into a vector
2. FAISS finds the k nearest vectors (by cosine similarity)
3. The text chunks associated with those vectors are returned

**In our code (`rag.py:55`):**

```python
vector_store = FAISS.from_documents(chunks, embeddings)
```

This single line:
1. Embeds all chunks using the embedding model
2. Stores vectors in FAISS index
3. Maintains mapping between vectors and original text

---

## 6. Retrievers

**What are they?**

Retrievers are an abstraction over vector stores that provide a simple interface for fetching relevant documents. They wrap the complexity of similarity search.

**Key method:** `invoke(query)` - takes a question, returns relevant documents

**Configuration:**

| Parameter | Description | Our Value |
|-----------|-------------|-----------|
| `k` | Number of documents to retrieve | 4 |

**In our code (`rag.py:62`):**

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

**Usage (`rag.py:88`):**

```python
source_docs = retriever.invoke(question)
```

**Why k=4?**
- Too few: Might miss relevant information
- Too many: Dilutes context with less relevant content
- 4 is a good balance for most use cases

---

## 7. Chat Models (LLMs)

**What are they?**

Chat models are LLMs optimized for conversational interactions. They take messages (with roles like "system" and "human") and generate responses.

**ChatGroq**

We use Groq's hosted LLama 3.3 70B:
- **Fast**: Groq's LPU provides very low latency
- **Capable**: 70B parameters, strong reasoning
- **Free tier**: Generous rate limits for development

**Key parameters:**

| Parameter | Description | Our Value |
|-----------|-------------|-----------|
| `model_name` | Which model to use | llama-3.3-70b-versatile |
| `temperature` | Randomness (0=deterministic) | 0 |
| `api_key` | Authentication | From .env |

**In our code (`rag.py:64-68`):**

```python
llm = ChatGroq(
    api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile",
    temperature=0,
)
```

**Why temperature=0?**

For Q&A, we want consistent, factual answers. Temperature=0 makes the model deterministic - same input always produces same output.

---

## 8. Prompt Templates

**What are they?**

Prompt templates are reusable structures for building prompts. They define the format and allow variable substitution.

**ChatPromptTemplate**

Creates prompts with message roles:
- `system`: Instructions for the AI's behavior
- `human`: The user's input

**In our code (`rag.py:70-77`):**

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant that answers questions based on the provided context.
Use only the context below to answer. If you cannot find the answer in the context, say so.

Context:
{context}"""),
    ("human", "{question}"),
])
```

**Variables:**
- `{context}`: Filled with retrieved document chunks
- `{question}`: Filled with user's question

**Usage (`rag.py:92`):**

```python
messages = prompt.invoke({"context": context, "question": question})
```

---

## 9. Documents

**What are they?**

`Document` is LangChain's core data structure for text content. It's simple but fundamental.

**Structure:**

```python
from langchain_core.documents import Document

doc = Document(
    page_content="The actual text content...",
    metadata={"source": "file.pdf", "page": 1}
)
```

**In our code:**

Documents flow through the entire pipeline:
1. **Created by loaders** (`rag.py:36`)
2. **Split into chunks** (`rag.py:52`)
3. **Stored in vector store** (`rag.py:55`)
4. **Returned by retriever** (`rag.py:88`)
5. **Displayed as sources** (`app.py:58-61`)

---

## 10. Putting It All Together

Here's the complete data flow:

```
┌─────────────────────────────────────────────────────────────┐
│                     INDEXING PHASE                          │
│                  (Process Documents button)                 │
└─────────────────────────────────────────────────────────────┘
                              │
     ┌────────────────────────┼────────────────────────┐
     ▼                        ▼                        ▼
┌─────────┐            ┌─────────┐              ┌─────────┐
│  PDF    │            │  TXT    │              │  DOCX   │
└────┬────┘            └────┬────┘              └────┬────┘
     │                      │                        │
     └──────────────────────┼────────────────────────┘
                            ▼
                   ┌─────────────────┐
                   │ Document Loaders │
                   │   (PyPDFLoader,  │
                   │   TextLoader,    │
                   │   Docx2txtLoader)│
                   └────────┬────────┘
                            ▼
                   ┌─────────────────┐
                   │   Documents     │
                   │ (page_content + │
                   │    metadata)    │
                   └────────┬────────┘
                            ▼
                   ┌─────────────────┐
                   │  Text Splitter  │
                   │ (1000 chars,    │
                   │  200 overlap)   │
                   └────────┬────────┘
                            ▼
                   ┌─────────────────┐
                   │     Chunks      │
                   │  (smaller docs) │
                   └────────┬────────┘
                            ▼
                   ┌─────────────────┐
                   │   Embeddings    │
                   │ (all-MiniLM-    │
                   │    L6-v2)       │
                   └────────┬────────┘
                            ▼
                   ┌─────────────────┐
                   │  Vector Store   │
                   │    (FAISS)      │
                   └─────────────────┘


┌─────────────────────────────────────────────────────────────┐
│                     QUERY PHASE                             │
│                   (Ask a question)                          │
└─────────────────────────────────────────────────────────────┘

┌─────────────────┐
│    Question     │
│ "What is X?"    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐         ┌─────────────────┐
│   Embeddings    │────────▶│  Vector Store   │
│ (same model)    │         │    (FAISS)      │
└─────────────────┘         └────────┬────────┘
                                     │
                                     ▼
                            ┌─────────────────┐
                            │   Retriever     │
                            │   (k=4 docs)    │
                            └────────┬────────┘
                                     │
                                     ▼
                            ┌─────────────────┐
                            │ Source Documents│
                            │ (4 most similar │
                            │     chunks)     │
                            └────────┬────────┘
                                     │
         ┌───────────────────────────┴───────────────────────┐
         ▼                                                   │
┌─────────────────┐                                          │
│ Prompt Template │                                          │
│ Context: {docs} │                                          │
│ Question: {q}   │                                          │
└────────┬────────┘                                          │
         │                                                   │
         ▼                                                   │
┌─────────────────┐                                          │
│    ChatGroq     │                                          │
│ (LLama 3.3 70B) │                                          │
└────────┬────────┘                                          │
         │                                                   │
         ▼                                                   ▼
┌─────────────────┐                                 ┌─────────────────┐
│     Answer      │                                 │    Sources      │
│                 │                                 │ (shown in UI)   │
└─────────────────┘                                 └─────────────────┘
```

---

## Key Takeaways

1. **RAG = Retrieval + Generation**: Don't just ask the LLM - give it relevant context first

2. **Chunking matters**: Too big = imprecise retrieval, too small = lost context

3. **Embeddings enable search**: Convert text to vectors to find similar content

4. **Vector stores are specialized**: Regular databases can't do efficient similarity search

5. **Prompt engineering**: The system prompt controls how the LLM uses the context

6. **Sources build trust**: Always show users where answers came from

---

## Further Learning

- [LangChain Documentation](https://python.langchain.com/docs/)
- [RAG Conceptual Guide](https://python.langchain.com/docs/concepts/rag/)
- [FAISS Documentation](https://faiss.ai/)
- [Sentence Transformers](https://www.sbert.net/)
- [Groq Console](https://console.groq.com/)
