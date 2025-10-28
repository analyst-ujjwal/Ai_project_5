import os
from typing import TypedDict, List
from dotenv import load_dotenv
import streamlit as st
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

# Disable tokenizer parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# -------------------------------
# 1. Load environment variables
# -------------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found in environment variables. Please set it in your .env file.")
    st.stop()

# -------------------------------
# 2. Initialize LLM
# -------------------------------
@st.cache_resource
def init_llm():
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0.7,
        max_tokens=512
    )
    return llm

llm = init_llm()

# -------------------------------
# 3. Initialize embedding model
# -------------------------------
@st.cache_resource
def init_embedding_model():
    model = SentenceTransformer("BAAI/bge-base-en")

    class LocalEmbedding:
        def __init__(self, model):
            self.model = model

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            embs = self.model.encode(texts, normalize_embeddings=True)
            return [emb.astype("float32").tolist() for emb in embs]

        def embed_query(self, text: str) -> List[float]:
            emb = self.model.encode([text], normalize_embeddings=True)[0]
            return emb.astype("float32").tolist()

        def __call__(self, text: str):
            return self.embed_query(text)

    return LocalEmbedding(model)

embedding = init_embedding_model()

# -------------------------------
# 4. Create FAISS vector store
# -------------------------------
@st.cache_resource
def init_vectorstore():
    sample_texts = [
        "LangGraph is a library for building stateful, multi-actor applications with LLMs. It extends LangChain with the ability to coordinate multiple chains across multiple steps of computation in a cyclic manner.",
        "RAG (Retrieval-Augmented Generation) is a technique that combines information retrieval with text generation. It retrieves relevant documents and uses them to provide context for generating more accurate responses.",
        "Vector databases store high-dimensional vectors and enable efficient similarity search. They are commonly used in RAG systems to find relevant documents based on semantic similarity.",
        "Agentic systems are AI systems that can take actions, make decisions, and interact with their environment autonomously. They often use planning and reasoning capabilities."
    ]

    documents = [Document(page_content=text) for text in sample_texts]
    vectorstore = FAISS.from_documents(documents, embedding)
    return vectorstore.as_retriever(k=3)

retriever = init_vectorstore()

# -------------------------------
# 5. Define Agent State
# -------------------------------
class AgentState(TypedDict):
    question: str
    documents: List[Document]
    answer: str
    needs_retrieval: bool

# -------------------------------
# 6. Node functions
# -------------------------------
def decide_retrieval(state: AgentState) -> AgentState:
    question = state["question"]
    retrieval_keywords = ["what", "how", "explain", "describe", "tell me"]
    needs_retrieval = any(keyword in question.lower() for keyword in retrieval_keywords)
    return {**state, "needs_retrieval": needs_retrieval}

def retrieve_documents(state: AgentState) -> AgentState:
    question = state["question"]
    documents = retriever.invoke(question)
    return {**state, "documents": documents}

def generate_answer(state: AgentState) -> AgentState:
    question = state["question"]
    documents = state.get("documents", [])

    if documents:
        context = "\n\n".join([doc.page_content for doc in documents])
        prompt = f"""Based on the following context, answer the question:

Context:
{context}

Question: {question}

Answer:"""
    else:
        prompt = f"Answer the following question: {question}"

    response = llm.invoke(prompt)
    answer = getattr(response, "content", str(response))
    return {**state, "answer": answer}

def should_retrieve(state: AgentState) -> str:
    return "retrieve" if state["needs_retrieval"] else "generate"

# -------------------------------
# 7. Build LangGraph workflow
# -------------------------------
@st.cache_resource
def build_workflow():
    workflow = StateGraph(AgentState)
    workflow.add_node("decide", decide_retrieval)
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("generate", generate_answer)
    workflow.set_entry_point("decide")
    workflow.add_conditional_edges("decide", should_retrieve, {
        "retrieve": "retrieve",
        "generate": "generate"
    })
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()

app = build_workflow()

# -------------------------------
# 8. Helper function
# -------------------------------
def ask_question(question: str):
    initial_state = {
        "question": question,
        "documents": [],
        "answer": "",
        "needs_retrieval": False
    }
    result = app.invoke(initial_state)
    return result

# -------------------------------
# 9. Streamlit UI
# -------------------------------
st.set_page_config(page_title="LangGraph + Groq RAG App", page_icon="🧠")
st.title("🧠 Project-5 LangGraph RAG Assistant (Groq + FAISS)")

st.markdown("""
This app uses **LangGraph**, **FAISS**, and **Groq's Llama 3.1 model**  
to answer questions using a small knowledge base.
""")

question = st.text_input("Enter your question:", placeholder="e.g., What is LangGraph?")
submit = st.button("Get Answer")

if submit and question.strip():
    with st.spinner("Thinking..."):
        try:
            result = ask_question(question)
            st.subheader("Answer")
            st.write(result["answer"])

            with st.expander("🔍 Retrieved Documents"):
                for i, doc in enumerate(result["documents"], 1):
                    st.markdown(f"**Document {i}:** {doc.page_content}")
        except Exception as e:
            st.error(f"Error: {e}")

st.markdown("---")
st.caption("Powered by LangGraph, Groq, and FAISS 🔗")
