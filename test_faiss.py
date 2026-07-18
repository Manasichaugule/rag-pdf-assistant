from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

texts = [
    "Apple is a fruit.",
    "Banana is yellow.",
    "Python is a programming language."
]

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Creating FAISS database...")

db = FAISS.from_texts(texts, embeddings)

print("Searching...")

results = db.similarity_search("What is Python?", k=1)

print("\nAnswer Found:")
print(results[0].page_content)