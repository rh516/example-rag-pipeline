import chromadb
from dotenv import load_dotenv
from openai import OpenAI


def retrieve_context(client, collection, question, num_results=3):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=question,
    )

    results = collection.query(
        query_embeddings=[response.data[0].embedding],
        n_results=num_results,
        include=["documents", "metadatas"],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    return "\n\n".join(
        f"Source: {metadata['source']}\n{document}"
        for document, metadata in zip(documents, metadatas)
    )


def answer_question(openai, context, question):
    response = openai.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": "Answer only from the supplied context. If the answer is not in the context, say you don't know."
            },
            {
                "role": "user",
                "content": f"Context: {context}\n\nQuestion: {question}"
            }
        ]
    )
    return response.choices[0].message.content


def main():
    load_dotenv(override=True)
    openai = OpenAI()

    chroma_client = chromadb.PersistentClient(path="chroma_db")
    collection = chroma_client.get_collection("documents")

    question = input("Ask a question: ")
    context = retrieve_context(openai, collection, question)
    answer = answer_question(openai, context, question)

    print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    main()