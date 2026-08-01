from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

print(f"Total Pages: {len(documents)}")


# Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print(f"Total Chunks: {len(chunks)}")


# Create embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Create FAISS database
db = FAISS.from_documents(
    chunks,
    embedding
)


# Save FAISS
db.save_local("faiss_index")

print("✅ FAISS database created and saved!")