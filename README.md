# 📄 RAG PDF Chatbot

A simple Retrieval-Augmented Generation (RAG) based application that allows users to ask questions from a PDF document.

---

## 🚀 Features

- 📥 Load and process PDF documents  
- 🧹 Smart text cleaning and chunking  
- 🧠 Generate embeddings using HuggingFace  
- 🗄️ Store vectors in ChromaDB  
- 🔍 Retrieve relevant chunks using similarity search  
- 🤖 Generate answers using local LLM (Ollama - LLaMA 3.2)  
- 🌐 Simple UI using Streamlit  

---

## 🛠️ Tech Stack

- Python  
- LangChain  
- ChromaDB  
- HuggingFace Embeddings  
- Ollama  
- Streamlit  

---

## ⚙️ How It Works

1. Load PDF  
2. Split into chunks  
3. Create embeddings  
4. Store in vector database  
5. Retrieve relevant chunks  
6. Generate answer using LLM  

---

## ▶️ Run Locally

### 1. Install dependencies
```bash
pip install -r requirements.txt