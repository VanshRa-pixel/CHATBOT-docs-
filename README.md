# RAG Document Chatbot

An AI-powered Retrieval-Augmented Generation (RAG) chatbot that answers user queries based on uploaded PDF documents instead of relying only on the LLM's general knowledge.

## Features

- PDF document-based question answering
- Semantic search using ChromaDB
- HuggingFace Embeddings (BAAI/bge-small-en-v1.5)
- Google Gemini 2.5 Flash integration
- Interactive Streamlit interface
- Displays retrieved source chunks
- Fast document retrieval using LangChain

---

## Tech Stack

- Python
- Streamlit
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Google Gemini API
- python-dotenv

---

## Project Structure

```text
.
├── app.py
├── build_vectorstore.py
├── requirements.txt
├── documents/
├── vectordb/        # Generated locally
├── .env             # Not committed
└── README.md
```

---

## Installation

### Clone the repository

```bash
git clone https://github.com/VanshRa-pixel/CHATBOT-docs-.git
cd CHATBOT-docs-
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows**

```bash
.venv\Scripts\activate
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Create a `.env` file

```env
GEMINI_API_KEY=YOUR_API_KEY
```

### Build the vector database

```bash
python build_vectorstore.py
```

### Run the application

```bash
streamlit run app.py
```

---

## Demo

Add screenshots of the application here.

---

## How It Works

1. Load PDF documents.
2. Generate embeddings using HuggingFace.
3. Store embeddings in ChromaDB.
4. Retrieve the most relevant document chunks.
5. Send the retrieved context to Gemini.
6. Return answers with supporting sources.

---

## Future Improvements

- Multiple PDF upload support
- Persistent chat history
- Source citation highlighting
- User authentication
- Docker support
- Cloud deployment

---

## Author

**Vansh Rajput**

GitHub: https://github.com/VanshRa-pixel
