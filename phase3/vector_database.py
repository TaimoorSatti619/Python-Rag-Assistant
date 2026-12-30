import pymupdf

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ----------------------------------
# STEP 1: Load PDF
# ----------------------------------

pdf_path = "data/Smarter Way to Learn Python.pdf"

pdf = pymupdf.open(pdf_path)

pages = []

for page_number, page in enumerate(pdf):

    text = page.get_text()

    if text.strip():

        document = Document(
            page_content=text,
            metadata={
                "source": pdf_path,
                "page": page_number + 1
            }
        )

        pages.append(document)

pdf.close()


# ----------------------------------
# STEP 2: Split PDF into chunks
# ----------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(pages)

print("Total PDF Pages:", len(pages))
print("Total Chunks:", len(chunks))


# ----------------------------------
# STEP 3: Load Embedding Model
# ----------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ----------------------------------
# STEP 4: Store chunks in ChromaDB
# ----------------------------------

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="python_book",
    persist_directory="./chroma_db",
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print("\nChunks successfully stored in ChromaDB!")


# ----------------------------------
# STEP 5: Test Semantic Search
# ----------------------------------

query = "How do I run Python in Windows terminal?"

results = vector_store.similarity_search(
    query,
    k=3
)


# ----------------------------------
# STEP 6: Display Retrieved Results
# ----------------------------------

print("\nUser Question:", query)

print("\nRelevant Chunks:\n")

for i, result in enumerate(results):

    print(f"\nResult {i + 1}")

    print("Page:", result.metadata["page"])

    print("Content:")
    print(result.page_content)

    print("-" * 50)