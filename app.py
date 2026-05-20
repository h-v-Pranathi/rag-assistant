from dotenv import load_dotenv
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
import hashlib
import json
import os
import streamlit as st
import fitz

# ─── SETUP ───────────────────────────────────────────
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ─── STREAMLIT PAGE CONFIG ────────────────────────────
st.set_page_config(
    page_title="Pranathi's RAG Assistant",
    page_icon="🤖",
    layout="centered"
)
st.title("🤖 Pranathi's RAG Assistant")
st.caption("Ask me anything about your documents")

# ─── CACHED RESOURCES (load only once) ───────────────
@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    db_client = chromadb.PersistentClient(path="./vector_db")
    collection = db_client.get_or_create_collection(name="company_docs")
    return embedding_model, collection

embedding_model, collection = load_models()

# ─── LONG TERM MEMORY ────────────────────────────────
MEMORY_FILE = "memory.json"

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_memory(history):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

# ─── LOAD DOCUMENTS ──────────────────────────────────
def load_all_documents(folder_path):
    all_text = []
    if not os.path.exists(folder_path):
        return []
    
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        
        if filename.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8") as file:
                all_text.append(file.read())
                print(f"Loaded txt: {filename}")
        
        elif filename.endswith(".pdf"):
            doc = fitz.open(filepath)
            text = ""
            for page in doc:
                text += page.get_text()
            # Clean up repeated characters from decorative fonts
            import re
            text = re.sub(r'(.)\1{2,}', r'\1', text)
            text = re.sub(r'\n{3,}', '\n\n', text)
            all_text.append(text)
            print(f"Loaded pdf: {filename}")
    
    return all_text

# ─── CHUNK DOCUMENT ──────────────────────────────────
def chunk_document(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)

# ─── STORE CHUNKS ────────────────────────────────────
def store_chunks(chunks):
    embeddings = embedding_model.encode(chunks).tolist()
    ids = [hashlib.md5(chunk.encode()).hexdigest() for chunk in chunks]
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )

# ─── SEARCH ──────────────────────────────────────────
def search(question, n_results=3):
    question_embedding = embedding_model.encode([question]).tolist()
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=n_results
    )
    return results["documents"][0]

# ─── FOLLOWUP CHECK ──────────────────────────────────
def is_followup(question):
    followup_signals = [
        "summarize", "summary", "what you just", "you just said",
        "what was my", "previous", "again", "repeat", "told me"
    ]
    return any(signal in question.lower() for signal in followup_signals)

# ─── ASK AI ──────────────────────────────────────────
def ask_ai(question, relevant_chunks, conversation_history):
    context = "\n\n".join(relevant_chunks)

    messages = [
        {
            "role": "system",
            "content": f"""You are a friendly and helpful assistant for a document system.

Rules:
1. Answer questions using ONLY the context below
2. If the answer is not in the context, say "I don't have that information"
3. For casual conversation respond naturally and warmly
4. Keep answers short and direct
5. Never narrate what the user is doing

Context:
{context}"""
        }
    ]

    messages.extend(conversation_history[-6:])
    messages.append({"role": "user", "content": question})

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            timeout=30
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}. Please try again."

# ─── INITIALISE DATABASE ─────────────────────────────
if collection.count() == 0:
    all_texts = load_all_documents("documents")
    all_chunks = []
    for text in all_texts:
        all_chunks.extend(chunk_document(text))
    if all_chunks:
        store_chunks(all_chunks)

    # ── TEMPORARY DEBUG ──
    results = collection.get()
    for i, doc in enumerate(results["documents"][:3]):
        print(f"\n--- Chunk {i} ---")
        print(doc)

# ─── INITIALISE SESSION STATE ─────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = load_memory()

if "last_chunks" not in st.session_state:
    st.session_state.last_chunks = []

# ─── DISPLAY CHAT HISTORY ─────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ─── CHAT INPUT ──────────────────────────────────────
if prompt := st.chat_input("Ask me anything..."):

    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Find relevant chunks
    if is_followup(prompt) and st.session_state.last_chunks:
        relevant_chunks = st.session_state.last_chunks
    else:
        relevant_chunks = search(prompt)
        st.session_state.last_chunks = relevant_chunks

    # Get AI answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask_ai(
                prompt,
                relevant_chunks,
                st.session_state.conversation_history
            )
        st.markdown(answer)

    # Save to session and memory
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.conversation_history.append({"role": "user", "content": prompt})
    st.session_state.conversation_history.append({"role": "assistant", "content": answer})
    save_memory(st.session_state.conversation_history)