import streamlit as st
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import google.generativeai as genai

# Load environment variables
load_dotenv()

VECTOR_DB_PATH = "vectordb"

st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("RAG Chatbot")
st.caption("Ask questions answered using your document knowledge base")

# ── Sidebar: API key + settings ──────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    default_api_key = os.getenv("GEMINI_API_KEY", "")

    api_key = st.text_input(
        "Gemini API Key",
        value=default_api_key,
        type="password",
        help="Get one from https://aistudio.google.com/apikey"
    )

    k = st.slider("Number of chunks to retrieve (k)", 1, 20, 10)
    fetch_k = st.slider("Fetch_k (MMR candidate pool)", 10, 100, 50)

    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()


# ── Cache resource-heavy objects ──────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )


@st.cache_resource(show_spinner="Loading vector database...")
def load_vector_store(_embedding_model):
    return Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=_embedding_model
    )


# ── Validate API key ─────────────────────────────────────────────────────────
if not api_key:
    st.warning("Please enter your Gemini API Key.")
    st.stop()

genai.configure(api_key=api_key)

try:
    llm = genai.GenerativeModel("gemini-2.5-flash")
except Exception as e:
    st.error(f"Failed to load Gemini model:\n{e}")
    st.stop()


# ── Check vector store exists ────────────────────────────────────────────────
if not os.path.exists(VECTOR_DB_PATH):
    st.error(
        f"""
Vector store not found at '{VECTOR_DB_PATH}/'

Run:

python build_vectorstore.py
"""
    )
    st.stop()


# ── Load vector store ────────────────────────────────────────────────────────
try:
    embedding_model = load_embeddings()
    vector_store = load_vector_store(embedding_model)

    doc_count = vector_store._collection.count()

    if doc_count == 0:
        st.error(
            "Vector database is empty. Run build_vectorstore.py first."
        )
        st.stop()

    st.sidebar.success(f"Loaded {doc_count} chunks")

except Exception as e:
    st.error(f"Failed to load vector database:\n{e}")
    st.stop()


# ── Chat History ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("View Sources"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**Source {i}:**")
                    st.text(src[:500] + ("..." if len(src) > 500 else ""))


# ── Chat Input ───────────────────────────────────────────────────────────────
query = st.chat_input("Ask a question about your documents...")

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents..."):

            retriever = vector_store.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": k,
                    "fetch_k": fetch_k
                }
            )

            docs = retriever.invoke(query)

        if not docs:

            answer = "I couldn't find any relevant information in the uploaded documents."
            sources = []

        else:

            context = "\n\n".join(
                doc.page_content for doc in docs
            )

            sources = [
                doc.page_content for doc in docs
            ]

            prompt = f"""
Answer ONLY from the context below.

If the answer is not available, reply:

'I don't know based on the provided documents.'

Context:
{context}

Question:
{query}

Answer:
"""

            with st.spinner("Generating answer..."):

                try:
                    response = llm.generate_content(prompt)
                    answer = response.text

                except Exception as e:
                    answer = f"Error: {e}"

        st.markdown(answer)

        if sources:

            with st.expander("View Sources"):

                for i, src in enumerate(sources, 1):
                    st.markdown(f"**Source {i}:**")
                    st.text(src[:500] + ("..." if len(src) > 500 else ""))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources
        }
    )