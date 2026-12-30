from langchain_huggingface import HuggingFaceEmbeddings


# Step 1: Load embedding model

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Step 2: Create sample sentences

sentences = [
    "Python is a programming language.",
    "Python is used to develop software.",
    "I love eating pizza."
]


# Step 3: Convert sentences into vectors

vectors = embeddings.embed_documents(sentences)


# Step 4: Display results

print("Total Sentences:", len(sentences))

print("Vector Dimensions:", len(vectors[0]))

print("\nFirst Sentence Vector:")
print(vectors[0])

print("\nFirst 10 Values:")
print(vectors[0][:10])