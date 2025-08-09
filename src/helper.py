from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
PINECONE_API_ENV = os.environ.get('PINECONE_API_ENV')


#Function to load the documents
def load_docs(directory="data/"):
    """
    Loads PDF documents from a specified directory.

    Args:
        directory (str): The path to the directory containing the PDF files.

    Returns:
        list: A list of loaded documents, or an empty list if the directory is empty.
    """
    print("Loading documents...")
    if not os.path.exists(directory) or not os.listdir(directory):
        print("Data directory is empty or does not exist.")
        return []
    loader = DirectoryLoader(directory, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    print(f"Loaded {len(documents)} documents.")
    return documents


#Function to split the documents into chunks
def split_docs(documents, chunk_size=500, chunk_overlap=20):
    """
    Splits the documents into smaller chunks.

    Args:
        documents (list): A list of documents to be split.
        chunk_size (int): The size of each chunk.
        chunk_overlap (int): The overlap between consecutive chunks.

    Returns:
        list: A list of text chunks.
    """
    print("Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = text_splitter.split_documents(documents)
    print(f"Split into {len(docs)} chunks.")
    return docs


#Function to download the embedding model
def download_embedding_model(model_name="all-MiniLM-L6-v2"):
    """
    Downloads the sentence transformer embedding model.

    Args:
        model_name (str): The name of the model to download.

    Returns:
        SentenceTransformerEmbeddings: The embedding model.
    """
    print("Downloading embedding model...")
    embeddings = SentenceTransformerEmbeddings(model_name=model_name)
    print("Embedding model downloaded.")
    return embeddings


#Function to initialize Pinecone and create the index
def setup_pinecone(docs, embeddings, index_name="medical-chatbot"):
    """
    Initializes Pinecone, creates an index if it doesn't exist, and stores the document embeddings.

    Args:
        docs (list): A list of text chunks.
        embeddings (SentenceTransformerEmbeddings): The embedding model.
        index_name (str): The name of the Pinecone index.
    """
    print("Setting up Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY, environment=PINECONE_API_ENV)

    if index_name not in pc.list_indexes().names():
        print(f"Creating new index: {index_name}")
        pc.create_index(name=index_name, dimension=384, metric="cosine")

    print(f"Using existing index: {index_name}")
    if docs:
        docsearch = PineconeVectorStore.from_documents(docs, embeddings, index_name=index_name)
        print("Pinecone setup complete.")
        return docsearch
    else:
        print("No documents to index. Pinecone setup skipped.")
        return None
