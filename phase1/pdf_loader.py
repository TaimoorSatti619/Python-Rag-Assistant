import pymupdf

# PDF file path
pdf_path = "data/Smarter Way to Learn Python.pdf"

# open
doc = pymupdf.open(pdf_path)


# Total pages
print("Total Pages:", len(doc))

# Extract text from every page
for page_num, page in enumerate(doc):
    text = page.get_text()
    print(f"\n---------- Page {page_num + 1} ----------")
    print(text)



# Close PDF
doc.close()