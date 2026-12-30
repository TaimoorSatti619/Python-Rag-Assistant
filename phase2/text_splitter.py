import pymupdf

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1 = PDF file path
pdf_path = "data/Smarter Way to Learn Python.pdf"

pdf = pymupdf.open(pdf_path)

pages = []


# Step = 2 : Extract text from every page

for page_num, page in enumerate(pdf):
    text = page.get_text()

    if text.strip():
        document = Document(
            page_content = text,
            metadata = {
                "source" : pdf_path,
                "page" : page_num + 1
            }
        )

        pages.append(document)


# Close PDF
pdf.close()


# Step 3: Initialize Text Splitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 100
)



# Step 4: Split documents into chunks

chunks = text_splitter.split_documents(pages)


# Step 5: Display results

print("Total PDF Pages:", len(pages))
print("Total Chunks:", len(chunks))

print("\nFirst Chunk:")
print(chunks[0].page_content)

print("\nFirst Chunk Metadata:")
print(chunks[0].metadata)

print("\nFirst Chunk Length:")
print(len(chunks[0].page_content))