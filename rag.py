from dotenv import load_dotenv
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
import hashlib
import json
import os
import fitz

# ─── SETUP ───────────────────────────────────────────
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
db_client = chromadb.PersistentClient(path="./vector_db")
collection = db_client.get_or_create_collection(name="company_docs")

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

conversation_history = load_memory()

# ─── STEP 1: LOAD DOCUMENT ───────────────────────────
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

# ─── STEP 2: CHUNK DOCUMENT ──────────────────────────
def chunk_document(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)

# ─── STEP 3: EMBED AND STORE ─────────────────────────
def store_chunks(chunks):
    embeddings = embedding_model.encode(chunks).tolist()
    ids = [hashlib.md5(chunk.encode()).hexdigest() for chunk in chunks]
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )
    print(f"Stored {len(chunks)} chunks in the database")

# ─── STEP 4: SEARCH ──────────────────────────────────
def search(question, n_results=3):
    question_embedding = embedding_model.encode([question]).tolist()
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=n_results
    )
    return results["documents"][0]

# ─── CHECK IF FOLLOWUP ───────────────────────────────
def is_followup(question):
    followup_signals = [
        "summarize", "summary", "what you just", "you just said",
        "what was my", "previous", "again", "repeat", "told me"
    ]
    return any(signal in question.lower() for signal in followup_signals)

# ─── STEP 5: ASK AI WITH MEMORY ──────────────────────
def ask_ai(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)

    messages = [
        {
            "role": "system",
            "content": f"""You are a friendly and helpful assistant for a company document system.

Rules:
1. Answer questions using ONLY the context below
2. If the answer is not in the context, say "I don't have that information"
3. For casual conversation (greetings, thanks, goodbye) respond naturally and warmly
4. Keep answers short and direct
5. Never narrate what the user is doing

Context:
{context}"""
        }
    ]

    # Only use last 6 exchanges (3 questions + 3 answers)
    messages.extend(conversation_history[-6:])

    # Add current question
    messages.append({"role": "user", "content": question})

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            timeout=30
        )
        answer = response.choices[0].message.content

        # Save to memory
        conversation_history.append({"role": "user", "content": question})
        conversation_history.append({"role": "assistant", "content": answer})
        save_memory(conversation_history)

        return answer

    except Exception as e:
        return f"Error connecting to AI: {str(e)}. Please try again."

# ─── MAIN PIPELINE ───────────────────────────────────
print("Checking database...")
if collection.count() == 0:
    print("Database empty — loading documents...")
    all_texts = load_all_documents("documents")
    all_chunks = []
    for text in all_texts:
        chunks = chunk_document(text)
        all_chunks.extend(chunks)
    store_chunks(all_chunks)


    # ── TEMPORARY DEBUG ──
    results = collection.get()
    for i, doc in enumerate(results["documents"][:3]):
        print(f"\n--- Chunk {i} ---")
        print(doc)


else:
    print(f"Database ready — {collection.count()} chunks loaded")

print("\nRAG system ready! Ask me anything about the document.")
print("Type 'quit' to exit\n")

last_chunks = []

while True:
    question = input("You: ")
    if question.lower() == "quit":
        break

    if is_followup(question) and last_chunks:
        relevant_chunks = last_chunks
    else:
        relevant_chunks = search(question)
        last_chunks = relevant_chunks

    answer = ask_ai(question, relevant_chunks)
    print(f"\nAI: {answer}\n")