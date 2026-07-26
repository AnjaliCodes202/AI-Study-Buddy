import json
import re

# retrieve_chunks is imported so that all retrieval logic stays inside
# rag_engine.py. algorithms.py never talks to FAISS or embeddings directly.
from modules.rag_engine import query_ai, retrieve_chunks


# ════════════════════════════════════════════════════════════════════════════════
# ROADMAP GENERATION
# Unchanged from original. Roadmap is a general-knowledge task — it does not
# depend on the uploaded document, so no retrieval is needed here.
# ════════════════════════════════════════════════════════════════════════════════

def generate_roadmap_code(topic, level="Medium"):
    """
    Asks the LLM to produce a Graphviz DOT diagram for a learning roadmap.

    This function is general-knowledge: it works without a PDF.
    The LLM generates the roadmap from its training data.

    Args:
        topic (str): The subject to create a roadmap for (e.g. "Machine Learning").
        level (str): 'Easy', 'Medium', or 'Hard' — controls roadmap depth.

    Returns:
        str | None: A Graphviz DOT code string, or None if generation failed.
    """
    if level == "Easy":
        focus = "Focus only on the absolute basics and high-level overview. Keep it simple and linear."
    elif level == "Medium":
        focus = "Cover standard concepts, tools, and best practices. Create a balanced path."
    else:  # Hard
        focus = "Include advanced topics, deep dives, edge cases, and expert-level skills. Create a comprehensive, detailed path."

    prompt = f"""
    Create a step-by-step learning roadmap for '{topic}'.
    Level: {level}.
    Instruction: {focus}
    Output strictly Graphviz DOT code.
    Rules:
    1. Start with `digraph G {{ rankdir=LR; bgcolor="transparent"; node [style=filled, fillcolor="#262730", fontcolor="white", color="#ff4b4b", shape=box, fontname="Arial"]; edge [color="#a3a8b8"];`
    2. Create nodes for key concepts.
    3. Connect them logically.
    4. Return ONLY the code inside the braces.
    """
    res = query_ai(prompt)
    if "digraph" in res:
        # Strip any markdown code fences the LLM may have added
        clean = re.sub(r'```dot|```', '', res).strip()
        return clean
    return None


# ════════════════════════════════════════════════════════════════════════════════
# QUIZ GENERATION  (RAG-powered when a PDF is provided)
# ════════════════════════════════════════════════════════════════════════════════

def generate_quiz_json(topic, num, q_type, vector_store=None):
    """
    Generates quiz questions, optionally grounded in an uploaded PDF.

    RAG flow (when vector_store is provided):
        1. retrieve_chunks() searches the FAISS index for content about 'topic'.
        2. The retrieved chunks become the context in the LLM prompt.
        3. The LLM generates questions based ONLY on that retrieved content.

    Without a PDF (vector_store=None):
        The LLM generates questions from its general training knowledge.

    Why this is better than the old approach:
        Old: context[:4000] — always the FIRST 4000 characters of the PDF,
             regardless of what topic the user selected. A student asking
             about Chapter 10 got questions from Chapter 1.
        New: retrieve_chunks() finds the TOP 4 chunks most similar to the
             topic query. Questions now come from the RELEVANT sections.

    Interview talking point:
        "The quiz generator uses RAG. We embed the topic query, find the
        most similar chunks in the FAISS index, and inject those chunks
        into the prompt. The LLM then generates questions grounded in the
        actual relevant content of the document."

    Args:
        topic        (str):         The subject for the quiz (e.g. "Photosynthesis").
        num          (int):         Number of questions to generate.
        q_type       (str):         'MCQ' or 'Theory'.
        vector_store (FAISS | None): The indexed document. If None, generates
                                     from general knowledge (no PDF needed).

    Returns:
        list[dict]: A list of question dicts, or [] if parsing fails.
    """
    # ── Retrieval phase ────────────────────────────────────────────────────────
    if vector_store is not None:
        # Build a descriptive query so the embedding model finds the right chunks.
        # A plain topic word like "DNA" is less precise than a full sentence.
        retrieval_query = f"Find all content related to {topic}."
        context = retrieve_chunks(retrieval_query, vector_store)
    else:
        # No PDF provided — General Knowledge quiz. No retrieval needed.
        context = ""

    # ── Prompt construction phase ──────────────────────────────────────────────
    if q_type == "MCQ":
        prompt = f"""
        Create exactly {num} distinct Multiple Choice Questions (MCQs) about "{topic}".
        {"Use ONLY the following context from the uploaded document:" if context else ""}
        {context}

        STRICT OUTPUT FORMAT: A JSON List with exactly {num} items.
        Example:
        [
            {{ "q": "Question 1?", "opts": ["A", "B", "C", "D"], "a": "A" }},
            {{ "q": "Question 2?", "opts": ["A", "B", "C", "D"], "a": "B" }}
        ]
        Return ONLY the JSON. No explanation. No markdown.
        """
    else:  # Theory
        prompt = f"""
        Create exactly {num} distinct Theory/Short Answer Questions about "{topic}".
        {"Use ONLY the following context from the uploaded document:" if context else ""}
        {context}

        STRICT OUTPUT FORMAT: A JSON List with exactly {num} items.
        Example:
        [
            {{ "q": "Explain concept 1...", "a": "Answer 1..." }},
            {{ "q": "Define concept 2...", "a": "Answer 2..." }}
        ]
        Return ONLY the JSON. No explanation. No markdown.
        """

    # ── Generation phase ───────────────────────────────────────────────────────
    res = query_ai(prompt)

    try:
        # Strip markdown code fences if the LLM added them (e.g. ```json ... ```)
        clean = re.sub(r'```json|```', '', res).strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        # Specific exception: we only catch JSON parsing failures.
        # If the LLM returned something unparseable, return an empty list
        # rather than crashing the app.
        return []


# ════════════════════════════════════════════════════════════════════════════════
# FLASHCARD GENERATION  (RAG-powered)
# ════════════════════════════════════════════════════════════════════════════════

def generate_flashcards_json(vector_store):
    """
    Generates flashcards from the most concept-dense parts of an uploaded PDF.

    RAG flow:
        1. retrieve_chunks() is called with a query designed to surface
           the most information-dense sections of the document
           (definitions, formulas, key ideas).
        2. The retrieved chunks are injected into the LLM prompt.
        3. The LLM creates flashcard term-definition pairs from that content.

    Why this is better than the old approach:
        Old: context[:2000] — always the FIRST 2000 characters of the PDF.
             A document with an abstract or introduction at the top would
             produce flashcards about the intro, not the core concepts.
        New: The retrieval query is specifically designed to find concept-heavy
             sections. The LLM now creates flashcards from the most meaningful
             parts of the document, no matter where they appear.

    Interview talking point:
        "Flashcard generation uses RAG with a fixed retrieval query. We ask
        FAISS to find chunks containing concepts, definitions, and key ideas.
        The resulting flashcards are grounded in the actual important content
        of the document, not just its first few paragraphs."

    Args:
        vector_store (FAISS): The indexed document returned by process_pdf().

    Returns:
        list[dict]: A list of {"term": ..., "def": ...} dicts, or [] on failure.
    """
    # ── Retrieval phase ────────────────────────────────────────────────────────
    # This query is intentionally descriptive. More specific queries produce
    # better embedding matches than short generic words.
    retrieval_query = (
        "Important concepts, definitions, formulas, key terms, "
        "and core ideas from this document."
    )
    context = retrieve_chunks(retrieval_query, vector_store)

    # ── Prompt construction + generation phase ─────────────────────────────────
    prompt = f"""
    Create 5 flashcards from the following document content.
    Each flashcard must have a clear term and a concise definition.

    DOCUMENT CONTENT:
    {context}

    STRICT OUTPUT FORMAT: A JSON list with exactly 5 items.
    Example: [{{"term": "Concept", "def": "Explanation"}}]
    Return ONLY the JSON. No explanation. No markdown.
    """
    res = query_ai(prompt)

    try:
        clean = re.sub(r'```json|```', '', res).strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        # Specific exception: only catches JSON parsing failures.
        return []