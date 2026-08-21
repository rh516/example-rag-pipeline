import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path


def load_documents(data_directory):
    """Load text files from the specified directory and return them as a list of documents."""
    documents = []

    for file_path in data_directory.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        documents.append({
            "source": file_path.name,
            "content": text
        })

    return documents


def chunk_text(text, chunk_size=1000, overlap=200):
    """Split text into chunks of a specified size with overlap."""
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def create_chunk_records(documents):
    """Create chunk records from documents."""
    all_chunks = []

    for doc in documents:
        doc_chunks = chunk_text(doc["content"])

        for i, chunk in enumerate(doc_chunks):
            all_chunks.append({
                "source": doc["source"],
                "chunk_index": i,
                "content": chunk
            })

    return all_chunks


def create_embeddings(client, chunks):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[chunk["content"] for chunk in chunks]
    )
    return [item.embedding for item in response.data]


def store_chunks(chunks, embeddings):
    """Persist chunk records and their embeddings in ChromaDB."""
    chroma_client = chromadb.PersistentClient(path="chroma_db")
    collection = chroma_client.get_or_create_collection("documents")

    collection.upsert(
        ids=[
            f'{chunk["source"]}-{chunk["chunk_index"]}'
            for chunk in chunks
        ],
        embeddings=embeddings,
        documents=[chunk["content"] for chunk in chunks],
        metadatas=[
            {
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
            }
            for chunk in chunks
        ],
    )


def main():
    load_dotenv(override=True)
    openai = OpenAI()

    documents = load_documents(Path("data"))
    print(documents)

    all_chunks = create_chunk_records(documents)
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"First chunk: {all_chunks[0]}")

    embeddings = create_embeddings(openai, all_chunks)
    print(f"Embeddings: {embeddings}")

    store_chunks(all_chunks, embeddings)
    print(f"Stored {len(all_chunks)} chunks in ChromaDB.")


if __name__ == "__main__":
    main()
