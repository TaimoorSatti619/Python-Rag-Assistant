# 🐍 Python PDF RAG Assistant

An AI-powered Python learning assistant built using **Retrieval-Augmented Generation (RAG)**. It allows users to ask questions about Python and receive clear, detailed answers using the *A Smarter Way to Learn Python* book as a reference, along with additional explanations from Gemini AI.

## ✨ Features

- 📚 **PDF-Based Knowledge:** Uses a 240-page Python book as its knowledge source.
- 🔍 **Semantic Search:** Retrieves relevant information using HuggingFace embeddings.
- 🧠 **RAG Architecture:** Combines document retrieval with Gemini AI generation.
- 💬 **Interactive Chat:** Ask Python-related questions through a Streamlit interface.
- ⚡ **Streaming Responses:** Displays AI-generated answers progressively.
- 📝 **Detailed Explanations:** Provides structured answers with headings, bullet points, and Python code examples.
- 📖 **Source References:** Displays relevant PDF page numbers.
- 🎨 **Custom UI:** Clean dark-themed interface with suggested questions.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive frontend |
| Google Gemini API | AI answer generation |
| LangChain | RAG workflow and integration |
| HuggingFace | Text embeddings |
| ChromaDB | Vector database |
| PyMuPDF | PDF text extraction |
| Python Dotenv | Environment variable management |

## 🏗️ Project Architecture

1. **PDF Loading:** Extracts text from the Python book.
2. **Text Splitting:** Divides extracted text into smaller chunks.
3. **Embeddings:** Converts text chunks into numerical vector representations.
4. **Vector Storage:** Stores embeddings and metadata in ChromaDB.
5. **Retrieval:** Finds relevant chunks based on the user's question.
6. **Generation:** Sends retrieved context and the question to Gemini.
7. **Response:** Displays the generated answer and source pages through Streamlit.

## 📂 Project Structure

```text
Python-PDF-RAG-Assistant/
│
├── app.py
├── .env
├── .gitignore
├── README.md
│
├── data/
│   └── Smarter Way to Learn Python.pdf
│
├── phase2/
│   └── text_splitter.py
│
├── phase3/
│   ├── vector_database.py
│   └── load_vector_database.py
│
├── phase4/
│   ├── gemini_test.py
│   └── rag_pipeline.py
│
├── chroma_db/
│
└── requirements.txt
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Python-PDF-RAG-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

### 5. Prepare the Vector Database

Place the PDF in the `data/` directory and run the project's PDF processing, embedding, and vector database scripts in the appropriate order.

### 6. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 💡 Example Questions

- What is Python?
- Who created Python?
- Explain Python dictionaries with examples.
- What is the difference between a list and a tuple?
- Explain Python functions.
- How can I create and save a Python program?

## 🔐 Environment Variables

Never upload your `.env` file or expose your Gemini API key publicly.

The virtual environment and generated ChromaDB files are excluded through `.gitignore`.

## 🚀 Future Improvements

- Improve retrieval accuracy.
- Add conversation memory.
- Support multiple PDF documents.
- Add chat export functionality.
- Deploy the application online.

## 👨‍💻 Project Purpose

This project was developed as a practical implementation of **Retrieval-Augmented Generation (RAG)** to explore how Large Language Models, vector databases, embeddings, and document retrieval can work together to create an interactive learning assistant.

---

**Built with Python, LangChain, ChromaDB, HuggingFace, Gemini AI and Streamlit.** 🐍