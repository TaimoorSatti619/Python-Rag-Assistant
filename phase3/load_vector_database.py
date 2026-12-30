from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Step 1: Load Embedding Model

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Step 2: Load Existing ChromaDB

vector_store = Chroma(
    collection_name="python_book",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# Step 3: Check Stored Documents

total_chunks = vector_store._collection.count()

print("ChromaDB Loaded Successfully!")
print("Total Stored Chunks:", total_chunks)


# Step 4: Test Retrieval

query = "Who created Python?"

results = vector_store.similarity_search(
    query,
    k=3
)


# Step 5: Display Results

print("\nUser Question:", query)

for i, result in enumerate(results):

    print(f"\nResult {i + 1}")

    print("Page:", result.metadata["page"])

    print("Content:")
    print(result.page_content)

    print("-" * 50)
