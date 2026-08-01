from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os


# Load .env file
load_dotenv()


# Load embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Load existing FAISS database
db = FAISS.load_local(
    "faiss_index",
    embedding,
    allow_dangerous_deserialization=True
)

print("✅ FAISS loaded successfully!")


# Connect to Groq LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)


# User question
#question = "What are healthy eating habits?"
question = input("Ask your question: ")


# Retrieve relevant chunks
results = db.similarity_search(
    question,
    k=3
)


# Combine retrieved chunks
context = "\n\n".join(
    doc.page_content
    for doc in results
)


# Create prompt
prompt = f"""
You are a helpful assistant.

Answer the question using only the context provided.

Context:
{context}

Question:
{question}

Answer:
"""


# Ask LLM
response = llm.invoke(prompt)


print("\nFinal Answer:\n")
print(response.content)