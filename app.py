from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import streamlit as st


# Load environment variables
load_dotenv()


# Page settings
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄"
)


st.title("📄 PDF RAG Chatbot")
st.write("Ask questions from your PDF")


# Load embedding model
@st.cache_resource
def load_vector_db():

    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        "faiss_index",
        embedding,
        allow_dangerous_deserialization=True
    )

    return db


db = load_vector_db()


# Load LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)


# User input
question = st.text_input(
    "Ask your question:"
)


if question:

    # Search PDF
    docs = db.similarity_search(
        question,
        k=3
    )


    # Prepare context
    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )


    prompt = f"""
You are a PDF assistant.

Answer only using the provided context.

Context:
{context}

Question:
{question}

Answer:
"""


    response = llm.invoke(prompt)


    st.subheader("Answer")

    st.write(response.content)


    st.subheader("Sources")

    for i, doc in enumerate(docs):

        st.write(
            f"📄 Page {doc.metadata['page'] + 1}"
        )

        st.write(
            doc.page_content[:200]
        )