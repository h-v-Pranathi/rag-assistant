from dotenv import load_dotenv
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
import hashlib
import os

# ─── SETUP ───────────────────────────────────────────
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
db_client = chromadb.PersistentClient(path="./vector_db")
collection = db_client.get_or_create_collection(name="company_docs")

# ─── SHORT TERM MEMORY ───────────────────────────────
conversation_history = []

# ─── STEP 1: LOAD DOCUMENT ───────────────────────────
def load_document(filepath):
    with open(filepath, "r", encoding="utf-8") as file:
        return file.read()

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
def search(question, n_results=2):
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
            "content": f"""You are a helpful assistant. Answer questions using ONLY the context below.
If the answer is not in the context, say "I don't have that information."

Context:
{context}"""
        }
    ]

    # Add last 6 exchanges only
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

        # Save to short term memory
        conversation_history.append({"role": "user", "content": question})
        conversation_history.append({"role": "assistant", "content": answer})

        return answer

    except Exception as e:
        return f"Error connecting to AI: {str(e)}. Please try again."

# ─── MAIN PIPELINE ───────────────────────────────────
print("Loading and storing document...")
text = load_document("sample.txt")
chunks = chunk_document(text)
store_chunks(chunks)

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