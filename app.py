import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ── Page Config ─────────────────────────────────────────────
st.set_page_config(page_title="RAG PDF Chatbot", layout="wide")

st.title("📄 RAG PDF Chatbot")
st.write("Ask questions from your PDF")

# ── Load Embeddings ─────────────────────────────────────────
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

# ── Load Vector DB ──────────────────────────────────────────
@st.cache_resource
def load_vectorstore():
    embeddings = load_embeddings()
    return Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings,
        collection_name="rag_collection"
    )

# ── Load LLM ────────────────────────────────────────────────
@st.cache_resource
def load_llm():
    return Ollama(model="llama3.2:1b")

# ── Load Components ─────────────────────────────────────────
vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
llm = load_llm()

# ── Prompt ──────────────────────────────────────────────────
prompt_template = """
Use the following context to answer the question.
If you don't know the answer, just say you don't know.

Context: {context}
Question: {question}
Answer:
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# ── Format Docs ─────────────────────────────────────────────
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ── Build RAG Chain ─────────────────────────────────────────
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ── UI Input ────────────────────────────────────────────────
user_question = st.text_input("💬 Ask your question:")

# ── Button ─────────────────────────────────────────────────
if st.button("Get Answer"):
    if user_question:
        with st.spinner("Thinking... 🤔"):
            answer = rag_chain.invoke(user_question)
            st.success("✅ Answer:")
            st.write(answer)
    else:
        st.warning("Please enter a question")