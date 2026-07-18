from langchain_huggingface import HuggingFaceEmbeddings

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector = embeddings.embed_query("Hello World")

print("\nEmbedding generated successfully!")
print("Vector length:", len(vector))
print("First 5 values:", vector[:5])