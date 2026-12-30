
import os
from dotenv import load_dotenv
from google import genai

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import time


load_dotenv()


# STEP 1: Initialize Gemini and ChromaDB
def initialize_rag():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found")

    client = genai.Client(api_key=api_key)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        collection_name="python_book",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    return client, vector_store


# STEP 2: Generate Answer
def ask_question(query, client, vector_store):

    # Start Retrieval Timer
    start_time = time.perf_counter()

    results = vector_store.similarity_search(
        query,
        k=4
    )

    retrieval_time = time.perf_counter() - start_time

    print(f"\nRetrieval Time: {retrieval_time:.2f} seconds")



    # Prepare context
    context = ""
    pages = set()

    for i, result in enumerate(results):

        page = result.metadata.get("page", "Unknown")
        pages.add(page)

        context += f"""
        Chunk {i + 1}
        Page: {page}
        Content:
        {result.page_content}
        """

    # STEP 3: Hybrid RAG Prompt
    prompt = f"""
You are an intelligent Python tutor and AI assistant.

Your job is to provide accurate, detailed and easy-to-understand
answers to the user's questions.

Use the provided PDF context as your primary reference.

IMPORTANT RULES:

1. First check the provided book context.
2. If the book contains the answer, explain it clearly.
3. If the context is incomplete, supplement it with
   your own general knowledge.
4. Never pretend general knowledge came from the book.
5. If you use outside knowledge, clearly label it
   as "Additional Explanation".
6. Do not refuse to answer simply because the PDF
   does not contain complete information.
7. If you are uncertain about something, say so.

ANSWER FORMATTING:

- Start with a direct answer.
- Use meaningful headings.
- Explain concepts step by step.
- Use bullet points for important information.
- Include Python code examples when useful.
- Explain code examples.
- Include practical examples where relevant.
- Avoid unnecessarily long introductions.
- Use Markdown formatting.

ANSWER LENGTH:

- Keep answers detailed but concise.
- Prefer 3-6 meaningful sections.
- Avoid repeating the same information.
- Use code examples only when useful.
- Explain code in simple language.
- For simple questions, give short answers.
- For complex questions, provide detailed explanations.
- Do not generate unnecessary introductions.s

PDF CONTEXT:

{context}

USER QUESTION:

{query}

Now provide a helpful and well-structured answer.
"""

    # STEP 4: Generate Streaming Response
    response_stream = client.models.generate_content_stream(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response_stream, sorted(pages)


# STEP 5: Stream response text
def generate_answer(response_stream):

    start_time = time.perf_counter()
    first_token = True

    for chunk in response_stream:

        if chunk.text:

            if first_token:
                print(
                    f"\nGemini First Token Time: "
                    f"{time.perf_counter() - start_time:.2f} seconds"
                )
                first_token = False

            yield chunk.text

    print(
        f"\nGemini Total Generation Time: "
        f"{time.perf_counter() - start_time:.2f} seconds"
    )
