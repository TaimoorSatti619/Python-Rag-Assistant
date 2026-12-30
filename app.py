
import os
import time
import streamlit as st

from dotenv import load_dotenv
from google import genai

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Python Tutor",
    page_icon="🐍",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.html("""
<style>

/* Main background */
.stApp {
    background: #0B1120;
    color: #E2E8F0;
}

.block-container {
    max-width: 900px;
    padding-top: 1.5rem;
    padding-bottom: 5rem;
}

/* Hide default elements */
#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Header */
.brand {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 12px 0 20px;
}

.brand-icon {
    width: 48px;
    height: 48px;
    min-width: 48px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 15px;
    font-size: 25px;
    background: linear-gradient(135deg, #3B82F6, #8B5CF6);
    box-shadow: 0 5px 20px #3B82F633;
}

.brand-name {
    color: #F8FAFC;
    font-size: 22px;
    font-weight: 750;
}

.brand-subtitle {
    color: #94A3B8;
    font-size: 12px;
    margin-top: 3px;
}

.status {
    margin-left: auto;
    background: #12352C;
    color: #6EE7B7;
    border: 1px solid #225B49;
    padding: 6px 12px;
    border-radius: 30px;
    font-size: 11px;
    white-space: nowrap;
}

/* Welcome section */
.welcome {
    text-align: center;
    padding: 65px 10px 35px;
}

.welcome-icon {
    font-size: 45px;
    margin-bottom: 15px;
}

.welcome h1 {
    color: #F8FAFC;
    font-size: 34px;
    font-weight: 750;
    letter-spacing: -1px;
    margin-bottom: 12px;
}

.welcome p {
    color: #94A3B8;
    font-size: 15px;
    line-height: 1.8;
}

/* Topic label */
.topic-heading {
    color: #CBD5E1;
    font-size: 14px;
    font-weight: 650;
    margin: 10px 0 15px;
}

/* Buttons */
div.stButton > button {
    background: #151F32;
    color: #DCE7F8;
    border: 1px solid #293950;
    border-radius: 13px;
    min-height: 65px;
    font-weight: 550;
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    background: #202F49;
    border-color: #648FEA;
    color: #FFFFFF;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #141E30;
    border: 1px solid #27354B;
    border-radius: 16px;
    padding: 17px;
    margin-bottom: 15px;
}

[data-testid="stChatMessage"] p {
    line-height: 1.75;
}

[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3 {
    color: #F1F5F9;
}

[data-testid="stChatMessage"] pre {
    background: #080F1C !important;
    border: 1px solid #2A3850;
    border-radius: 10px;
}

/* Chat input */
[data-testid="stChatInput"] > div {
    background: #111C2D !important;
    border: 1px solid #35445D !important;
    border-radius: 16px !important;
}

[data-testid="stChatInput"] > div:focus-within {
    border-color: #6092F4 !important;
    box-shadow: 0 0 0 2px #3B82F622;
}

[data-testid="stChatInput"] textarea {
    color: #F8FAFC !important;
    caret-color: #60A5FA;
}

/* Source expander */
[data-testid="stExpander"] {
    background: #121D2E;
    border: 1px solid #293850;
    border-radius: 12px;
}

/* Footer */
.app-footer {
    text-align: center;
    color: #64748B;
    font-size: 11px;
    padding: 25px 0 5px;
}

/* Mobile */
@media (max-width: 600px) {

    .block-container {
        padding: 1rem 1rem 5rem;
    }

    .welcome {
        padding-top: 40px;
    }

    .welcome h1 {
        font-size: 26px;
    }

    .brand-name {
        font-size: 19px;
    }

    .status {
        font-size: 9px;
        padding: 5px 8px;
    }
}

</style>
""")


# ==========================================
# 3. ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY not found in .env file.")
    st.stop()


# ==========================================
# 4. INITIALIZE RAG SYSTEM
# ==========================================

@st.cache_resource
def initialize_rag():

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


try:
    client, vector_store = initialize_rag()

except Exception as e:
    st.error(f"Failed to initialize RAG system: {e}")
    st.stop()


# ==========================================
# 5. RAG FUNCTION
# ==========================================

def ask_question(query):

    # Retrieve relevant chunks
    start_time = time.time()

    results = vector_store.max_marginal_relevance_search(
        query,
        k=4,
        fetch_k=12,
        lambda_mult=0.5
    )

    retrieval_time = time.time() - start_time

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

    # Create prompt
    prompt = f"""
You are Python Tutor, a friendly and expert Python programming assistant.

Your task is to teach Python in a clear and beginner-friendly way.

RULES:

1. Give accurate and helpful answers.
2. Use the provided book context as your primary reference.
3. You may supplement the book with your general Python knowledge.
4. Clearly label extra information as Additional Explanation.
5. Never claim additional knowledge came from the book.
6. Use headings, bullet points and numbered lists.
7. Provide Python code examples whenever useful.
8. Explain code examples clearly.
9. Never invent PDF page numbers.
10. If the question is unrelated to Python, politely guide the user
    back to Python learning.

BOOK CONTEXT:

{context}

USER QUESTION:

{query}

Provide a detailed, well-structured and easy-to-understand answer.
"""

    # Generate streaming response
    response = client.models.generate_content_stream(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response, sorted(pages)


# ==========================================
# 6. STREAMING FUNCTION
# ==========================================

def stream_answer(response):

    for chunk in response:

        if chunk.text:
            yield chunk.text


# ==========================================
# 7. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ==========================================
# 8. HEADER
# ==========================================

st.html("""
<div class="brand">

    <div class="brand-icon">🐍</div>

    <div>
        <div class="brand-name">Python Tutor</div>
        <div class="brand-subtitle">
            Your personal Python learning assistant
        </div>
    </div>

    <div class="status">● AI ONLINE</div>

</div>
""")

st.divider()


# ==========================================
# 9. CHAT HEADING
# ==========================================

col1, col2 = st.columns([5, 1])

with col1:
    st.markdown("### Your Python Learning Space")

with col2:

    if st.button("＋ New Chat", use_container_width=True):

        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()


# ==========================================
# 10. WELCOME SCREEN
# ==========================================

if not st.session_state.messages:

    st.html("""
    <div class="welcome">

        <div class="welcome-icon">✨</div>

        <h1>What would you like to learn?</h1>

        <p>
            Ask anything about Python.
            Get clear explanations, practical examples
            and helpful code snippets.
        </p>

    </div>
    """)

    st.html("""
    <div class="topic-heading">
        Explore Python topics
    </div>
    """)

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "📘  Python Basics",
            use_container_width=True
        ):

            st.session_state.pending_question = (
                "What is Python? Explain its basic features."
            )

            st.rerun()

        if st.button(
            "💻  Code Examples",
            use_container_width=True
        ):

            st.session_state.pending_question = (
                "Explain Python functions with examples."
            )

            st.rerun()

    with col2:

        if st.button(
            "🧩  Data Structures",
            use_container_width=True
        ):

            st.session_state.pending_question = (
                "Explain Python lists, tuples and dictionaries."
            )

            st.rerun()

        if st.button(
            "🎯  OOP Concepts",
            use_container_width=True
        ):

            st.session_state.pending_question = (
                "Explain object oriented programming in Python."
            )

            st.rerun()


# ==========================================
# 11. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    avatar = "👤" if message["role"] == "user" else "🐍"

    with st.chat_message(message["role"], avatar=avatar):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("pages"):

            with st.expander("📖 View PDF Sources"):

                st.write(
                    "Retrieved from Smarter Way to Learn Python:"
                )

                st.write([
                    f"Page {p}" for p in message["pages"]
                ])


# ==========================================
# 12. USER INPUT
# ==========================================

user_query = st.chat_input(
    "Ask me anything about Python..."
)

if st.session_state.pending_question:

    user_query = st.session_state.pending_question

    st.session_state.pending_question = None


# ==========================================
# 13. PROCESS QUESTION
# ==========================================

if user_query:

    # Save user question
    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="🐍"):

        try:

            with st.spinner("Searching your Python book..."):

                response, pages = ask_question(user_query)

            # Stream Gemini answer
            answer = st.write_stream(
                stream_answer(response)
            )

            # Show PDF sources
            with st.expander("📖 View PDF Sources"):

                st.write(
                    "Retrieved pages from your Python book:"
                )

                st.write([
                    f"Page {p}" for p in pages
                ])

            # Save answer
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "pages": pages
            })

        except Exception as e:

            st.error(f"Something went wrong: {e}")


# ==========================================
# 14. FOOTER
# ==========================================

st.html("""
<div class="app-footer">
    Powered by Gemini AI · Built for Python learners 🐍
</div>
""")
