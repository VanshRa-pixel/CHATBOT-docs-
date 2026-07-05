"""
build_vectorstore.py
Run this once to build/rebuild the Chroma vector store from PDFs in ./documents
Run with: python build_vectorstore.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import platform
import traceback
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DOCS_PATH = "documents"          
VECTOR_DB_PATH = "vectordb"     

def main():
    pdf_files = [f for f in os.listdir(DOCS_PATH) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"No PDF files found in '{DOCS_PATH}'.")
        return

    print(f"Found {len(pdf_files)} PDF(s): {pdf_files}")

    # Load all PDFs
    docs = []
    for filename in pdf_files:
        path = os.path.join(DOCS_PATH, filename)
        print(f"Loading {filename}...")
        loader = PyPDFLoader(path)
        docs.extend(loader.load())

    print(f"Loaded {len(docs)} pages total.")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    # Environment debug info
    logging.basicConfig(level=logging.INFO)
    print("Python:", sys.version.splitlines()[0])
    print("Platform:", platform.platform())
    print("HUGGINGFACE_HUB_TOKEN set:", bool(os.environ.get("HUGGINGFACE_HUB_TOKEN")))

    # Load embedding model with debug and a quick test embed to verify
    print("Loading embedding model (BAAI/bge-small-en-v1.5)...")
    try:
        embedding_model = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        print("Embedding model object created.")
        # quick smoke-test: generate a tiny embedding to ensure the model loads
        try:
            test_text = ["test embedding"]
            print("Generating a sample embedding to verify the model...")
            sample_embedding = embedding_model.embed_documents(test_text)
            if sample_embedding and isinstance(sample_embedding, list):
                print(f"Sample embedding generated: vectors={len(sample_embedding)}, dim={len(sample_embedding[0]) if sample_embedding[0] else 0}")
            else:
                print("Sample embedding returned unexpected type/value:", type(sample_embedding))
        except Exception:
            print("Failed to generate sample embedding:")
            traceback.print_exc()
            return
    except Exception:
        print("Failed to create embedding model (HuggingFaceEmbeddings).")
        traceback.print_exc()
        return

    # Build and persist Chroma vector store
    print("Building vector store.")
    try:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=VECTOR_DB_PATH
        )
        count = vector_store._collection.count()
        print(f"counts for vector  {count}")
        print(f"\n Done! Vector store saved to '{VECTOR_DB_PATH}/' with {count} chunks.")
    except Exception as e:
        import traceback
        print("\n FAILED to build vector store:")
        traceback.print_exc()


if __name__ == "__main__":
    main()