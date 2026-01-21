# 🧠 Project 5 — RAG Question Answering App (Groq + LangChain)

A Retrieval-Augmented Generation (RAG) powered question-answering system built using **LangChain**, **Groq API**, and **FAISS vector database**.  
This project allows users to ask natural language questions and receive precise answers derived from a custom document dataset.

---

## 🚀 Features

- 🔍 **Context-aware Answers** — Combines document retrieval and LLM reasoning.  
- ⚡ **Groq-Powered Inference** — Uses high-speed inference via Groq API.  
- 🧩 **LangChain Integration** — Seamlessly chains document loading, vectorization, and LLM querying.  
- 💾 **FAISS Vector Store** — Efficient similarity search for large document sets.  
- 💬 **Interactive CLI Mode** — Ask questions directly in the terminal.

---

## 🧰 Tech Stack

| Component | Description |
|------------|-------------|
| **Python** | Core language |
| **LangChain** | Framework for chaining LLM components |
| **FAISS** | Vector similarity search database |
| **Groq API** | Model inference provider |
| **dotenv** | Securely loads API keys |
| **Streamlit (optional)** | UI for experimentation |

---

## ⚙️ Installation

1. **Clone this repository**
   ```bash
   git clone
   cd rag-question-answering


2. Create and activate a virtual environment

python3 -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows

3. Install dependencies

pip install -r https://github.com/analyst-ujjwal/Ai_project_5/raw/refs/heads/main/slided/project-Ai-2.8.zip

4. Add your Groq API key
Create a .env file in the project root:

GROQ_API_KEY=your_groq_api_key_here
