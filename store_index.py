from src.helper import load_docs, split_docs, download_embedding_model, setup_pinecone

def main():
    """
    Main function to run the data ingestion process.
    """
    documents = load_docs()
    docs = split_docs(documents)
    embeddings = download_embedding_model()
    setup_pinecone(docs, embeddings)

if __name__ == "__main__":
    main()
