# PDF RAG Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their contents.

## Features

* Upload one or more PDF files
* Semantic document search
* Retrieval-Augmented Generation (RAG)
* LangChain Tool Calling
* Groq LLM Integration
* Ollama Embeddings
* Streamlit Interface

## Tech Stack

* Python
* Streamlit
* LangChain
* LangGraph
* Groq
* Ollama
* nomic-embed-text

## Installation

```bash
git clone <repo-url>

cd pdf-rag-assistant

pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key
```

Run:

```bash
streamlit run app.py
```

## Future Improvements

* Source Citations
* FAISS Vector Database
* Streaming Responses
* Document Summarization
* DOCX Support
