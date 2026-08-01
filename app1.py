from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

print(f"Total Pages: {len(documents)}")

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print(f"\nTotal Chunks: {len(chunks)}")

print("\nFirst Chunk:\n")
print(chunks[0].page_content)

print("\nMetadata:\n")
print(chunks[0].metadata)

# Create embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Convert one chunk into a vector
vector = embedding.embed_query(chunks[0].page_content)

print("\nVector Length:", len(vector))
print("\nFirst 10 Values:")
print(vector[:10])

# Create FAISS vector database
db = FAISS.from_documents(
    chunks,
    embedding
)

print("\n✅ FAISS Database Created Successfully!")
db.save_local("faiss_index")

print("✅ FAISS Database Saved!")

question = "What are healthy eating habits?"

results = db.similarity_search(
    question,
    k=3
)

print("\nTop Results:\n")

for i, doc in enumerate(results, start=1):
    print(f"----- Result {i} -----")
    print(doc.page_content[:300])
    print()