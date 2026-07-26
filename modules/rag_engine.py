import os
import json
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ── Named Constants ────────────────────────────────────────────────────────────
# Keeping these as named constants makes them easy to explain in interviews.
# Instead of seeing a magic number like 1000 buried inside a function call,
# you can point to this section and say exactly what each number means and why.

CHUNK_SIZE    = 1000   # Maximum characters per chunk.
                       # Why 1000? It's small enough to fit many chunks in a
                       # prompt, but large enough to contain a meaningful idea.

CHUNK_OVERLAP = 100    # Characters shared between adjacent chunks.
                       # Why overlap? If a sentence is cut at a chunk boundary,
                       # the overlap ensures the next chunk still has context
                       # from the previous one, so no meaning is lost.

TOP_K_CHUNKS  = 4      # Number of most-relevant chunks to retrieve per query.
                       # In interviews, "k" is the standard name for this.
                       # 4 chunks × ~1000 chars = ~4000 chars of context,
                       # which comfortably fits in the LLM's prompt window.

# ── Groq Client Setup ─────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# ── Embedding Model ────────────────────────────────────────────────────────────
@st.cache_resource
def get_embeddings():
    """
    Loads and caches the embedding model for the entire Streamlit session.

    @st.cache_resource means Streamlit runs this function only ONCE, then
    reuses the same model object for every subsequent call.  This prevents
    the model from being re-downloaded every time the user interacts with
    the app.

    FastEmbed is CPU-friendly — it does not need a GPU.
    The model 'BAAI/bge-small-en-v1.5' is a compact but high-quality
    sentence-embedding model that converts text into 384-dimensional vectors.
    """
    return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")


# ════════════════════════════════════════════════════════════════════════════════
# STEP 1 — PDF PROCESSING
# ════════════════════════════════════════════════════════════════════════════════

def process_pdf(file):
    """
    Reads a PDF, extracts text, splits it into chunks, embeds each chunk,
    and stores the embeddings in a FAISS vector index.

    This function has ONE job: turn a raw PDF file into a searchable index.
    It does NOT generate any answers — that is query_ai()'s job.

    Returns:
        tuple:
            vector_store (FAISS | None): The searchable vector index.
                Used for: Ask PDF chat, quiz generation, flashcard generation.
            raw_text (str):  The full extracted text of the document.
                Used for: whole-document tasks like Summary and Roadmap,
                where you want the LLM to see the entire document, not just
                the chunks most similar to a specific question.

        On failure, returns (None, error_message_string).

    Interview talking point:
        "process_pdf() is the indexing phase of RAG. We extract, chunk,
        embed, and index — all before the user asks a single question.
        This up-front cost means retrieval later is very fast."
    """
    try:
        # 1. Extract raw text from every page
        pdf = PdfReader(file)
        raw_text = ""
        for page in pdf.pages:
            content = page.extract_text()
            if content:
                raw_text += content

        if not raw_text.strip():
            return None, "Error: No text found. Is this a scanned image PDF?"

        # 2. Split the full text into overlapping chunks
        #    RecursiveCharacterTextSplitter tries to split on paragraph breaks
        #    first, then sentences, then words — it prefers natural boundaries.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        chunks = splitter.split_text(raw_text)

        if not chunks:
            return None, "Error: Document too short to process."

        # 3. Embed chunks and build the FAISS index
        #    FAISS.from_texts() calls get_embeddings() on every chunk and
        #    stores the resulting vectors in an in-memory index.
        vector_store = FAISS.from_texts(chunks, get_embeddings())

        # Return both the vector index AND the full raw text.
        # - vector_store → used when we need RELEVANCE  (retrieval-based tasks)
        # - raw_text     → used when we need COMPLETENESS (whole-doc tasks)
        return vector_store, raw_text

    except Exception as e:
        return None, f"Error reading PDF: {e}"


# ════════════════════════════════════════════════════════════════════════════════
# STEP 2 — RETRIEVAL  (The "R" in RAG)
# ════════════════════════════════════════════════════════════════════════════════

def retrieve_chunks(question, vector_store, k=TOP_K_CHUNKS):
    """
    Finds the TOP-K most semantically relevant chunks for a given question.

    This is the core of Retrieval-Augmented Generation.

    How it works internally:
        1. The question string is embedded into a vector using the SAME
           model that was used to embed the chunks during indexing.
        2. FAISS computes the cosine similarity between the question vector
           and every chunk vector stored in the index.
        3. The k chunks with the highest similarity scores are returned.

    Why is this better than text[:6000]?
        text[:6000] always returns the FIRST 6000 characters of the document,
        regardless of what the user asked.  retrieve_chunks() returns the
        chunks that are most RELEVANT to the specific question, even if they
        appear on page 40 of a 50-page document.

    Args:
        question     (str):   The user's query (e.g. "What is photosynthesis?").
        vector_store (FAISS): The indexed document built by process_pdf().
        k            (int):   Number of chunks to retrieve. Default: TOP_K_CHUNKS.

    Returns:
        str: The retrieved chunk texts joined into a single context string,
             ready to be inserted into the LLM prompt.

    Interview talking point:
        "retrieve_chunks() is the retrieval phase of RAG. We use the same
        embedding model to encode the question, then find the nearest
        neighbour vectors in the FAISS index. This is an approximate nearest
        neighbour search — very fast even on large corpora."
    """
    docs = vector_store.similarity_search(question, k=k)
    # docs is a list of LangChain Document objects.
    # Each Document has a .page_content attribute (the raw chunk text).
    return "\n\n".join(doc.page_content for doc in docs)


# ════════════════════════════════════════════════════════════════════════════════
# CONVENIENCE HELPER  (Called by app.py for "Ask PDF" chat mode)
# ════════════════════════════════════════════════════════════════════════════════

def answer_pdf_question(question, vector_store, difficulty="Medium"):
    """
    Runs the full RAG pipeline for a single PDF-based question.

    This is a convenience function — a facade — that hides the three
    internal steps behind one simple call.  app.py calls this for the
    'Ask PDF' chat mode instead of juggling retrieve / build / generate
    separately.

    The three steps, in order:
        1. retrieve_chunks()  → embed the question, find the TOP_K most
                                similar chunks in the FAISS index.
        2. build_prompt()     → wrap the question + retrieved chunks into
                                the message list the Groq API expects.
        3. generate_answer()  → send the messages to Groq, get the reply.

    Interview talking point:
        "answer_pdf_question() is a facade pattern. It exposes a simple
        interface — question in, answer out — while hiding the three-step
        RAG pipeline behind it.  The caller does not need to know about
        vectors, prompts, or API formats."

    Args:
        question     (str):   The user's question.
        vector_store (FAISS): The indexed document returned by process_pdf().
        difficulty   (str):   'Easy', 'Medium', or 'Hard'. Default: 'Medium'.

    Returns:
        str: The LLM's answer, grounded in the retrieved document context.
    """
    # Step 1 — Retrieve the most relevant chunks for this specific question.
    #           This is what makes it RAG instead of a plain LLM call.
    context = retrieve_chunks(question, vector_store)

    # Step 2 — Build a structured prompt with the retrieved context injected.
    messages = build_prompt(question, context, "Ask PDF", difficulty)

    # Step 3 — Call Groq and return the generated answer.
    return generate_answer(messages)


# ════════════════════════════════════════════════════════════════════════════════
# STEP 3 — PROMPT CONSTRUCTION  (The "A" in RAG — Augmented prompt)
# ════════════════════════════════════════════════════════════════════════════════

def build_prompt(question, context, mode, difficulty):
    """
    Constructs the list of messages to send to the Groq chat API.

    Separating prompt construction from the API call is important:
    - You can test build_prompt() without making a real API call.
    - You can swap the model inside generate_answer() without touching prompts.
    - The prompt logic is in one place, easy to read and modify.

    Chat APIs (Groq, OpenAI) expect a list of message dicts:
        [
            {"role": "system",    "content": "...instructions..."},
            {"role": "user",      "content": "...user question..."}
        ]
    The "system" message sets the AI's persona and rules.
    The "user" message is the actual question.

    Args:
        question   (str): The user's question or the task description.
        context    (str): Retrieved chunks (for Ask PDF) or empty string
                          (for General mode or whole-document tasks that
                           pass raw_text directly as the question payload).
        mode       (str): 'Ask PDF' or 'General'.
        difficulty (str): 'Easy', 'Medium', or 'Hard'.

    Returns:
        list[dict]: A ready-to-send messages list for the Groq API.
    """
    if mode == "Ask PDF" and context:
        system_message = (
            f"You are an expert tutor. Answer ONLY using the CONTEXT below.\n"
            f"If the answer is not in the context, say: "
            f"\"I cannot find that information in the document.\"\n"
            f"Explain at a {difficulty} level.\n\n"
            f"CONTEXT:\n{context}"
        )
    else:
        # General mode: no document context, the LLM answers from its training.
        system_message = (
            f"You are a helpful AI Tutor. "
            f"Explain the answer at a {difficulty} level."
        )

    return [
        {"role": "system", "content": system_message},
        {"role": "user",   "content": question},
    ]


# ════════════════════════════════════════════════════════════════════════════════
# STEP 4 — LLM CALL  (The "G" in RAG — Generation)
# ════════════════════════════════════════════════════════════════════════════════

def generate_answer(messages):
    """
    Sends a prepared list of messages to the Groq API and returns the reply.

    This function has ONE job: make the API call and return the text.
    It knows nothing about prompts, retrieval, or the document — those
    concerns belong to build_prompt() and retrieve_chunks().

    Keeping this function thin makes it trivial to swap providers later.
    For example, to switch from Groq to OpenAI, you change only this function.

    Args:
        messages (list[dict]): The message list built by build_prompt().

    Returns:
        str: The model's response text, or an error string.

    Interview talking point:
        "generate_answer() is the generation phase of RAG. We pass the
        augmented prompt — the user's question plus the retrieved context —
        to the LLM. The model generates an answer grounded in the document,
        not hallucinated from general training data."
    """
    if not client:
        return "⚠️ API Key Missing. Please check your .env file."

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.3,   # Low temperature = more factual, less creative.
            max_tokens=1024,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"AI Connection Error: {e}"


# ════════════════════════════════════════════════════════════════════════════════
# PUBLIC WRAPPER  (Keeps app.py unchanged in Phase 1)
# ════════════════════════════════════════════════════════════════════════════════

def query_ai(prompt, context="", mode="General", difficulty="Medium"):
    """
    Public wrapper that the rest of the app (app.py, algorithms.py) calls.

    Phase 1 purpose:
        This wrapper keeps the SAME function signature as before,
        so app.py and algorithms.py do not need any changes yet.
        Internally, it now uses the clean build_prompt() + generate_answer()
        pipeline instead of the old monolithic code.

    Phase 2 will update app.py to pass the vector_store into query_ai()
    so that the 'Ask PDF' chat path uses retrieve_chunks() instead of
    the raw context string passed here.

    Args:
        prompt     (str): The user's question or task description.
        context    (str): Text context. Can be:
                          - Empty string "" for General mode.
                          - raw_text for whole-document tasks (Summary, Roadmap).
                          - Retrieved chunks string (wired in Phase 2 for chat).
        mode       (str): 'General' or 'Ask PDF'.
        difficulty (str): 'Easy', 'Medium', or 'Hard'.

    Returns:
        str: The LLM's answer.
    """
    messages = build_prompt(prompt, context, mode, difficulty)
    return generate_answer(messages)