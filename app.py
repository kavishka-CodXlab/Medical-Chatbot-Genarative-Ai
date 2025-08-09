from flask import Flask, render_template, jsonify, request
from src.helper import download_embedding_model
from langchain.prompts import PromptTemplate
from langchain_openai import OpenAI
from langchain.chains import RetrievalQA
from langchain_pinecone import PineconeVectorStore
from src.prompt import prompt_template
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# Download embeddings
embeddings = download_embedding_model()

# Pinecone setup
index_name = "medical-chatbot"
# Initialize PineconeVectorStore without documents to connect to an existing index
docsearch = PineconeVectorStore.from_existing_index(index_name, embeddings)


# Create prompt
PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

# OpenAI Language Model
llm = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), model_name="gpt-3.5-turbo-instruct", temperature=0.8)


# Retrieval QA Chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=docsearch.as_retriever(search_kwargs={'k': 2}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT})


@app.route("/")
def index():
    return render_template('chat.html')


@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    input = msg
    print(input)
    result = qa({"query": input})
    print("Response : ", result["result"])
    return str(result["result"])


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True)
