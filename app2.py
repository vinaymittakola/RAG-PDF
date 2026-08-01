from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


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