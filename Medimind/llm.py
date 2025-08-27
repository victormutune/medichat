# llm.py
from groq import Groq
from dotenv import load_dotenv
import os
import re

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

def _extract_relevant_facts_from_prompt(prompt: str) -> str:
    # Look for the "Relevant facts:" section from the prompt format in app.py
    m = re.search(r"Relevant facts:\s*(.+?)\n\s*\n", prompt, flags=re.IGNORECASE | re.DOTALL)
    if m:
        facts = m.group(1).strip()
        return facts
    return "Not found in knowledge base."

def _fallback_answer_from_prompt(prompt: str) -> str:
    facts_used = _extract_relevant_facts_from_prompt(prompt)
    if not facts_used or facts_used.lower().startswith("no valid"):
        return (
            "I don't have enough information to answer precisely. Try asking about causes, "
            "symptoms, treatments, or prevention of a specific condition."
        )
    # Keep it concise and safe
    return (
        "Based on the knowledge graph, here are relevant items: "
        f"{facts_used}. This is informational and not medical advice."
    )

def call_groq(prompt, model="llama3-70b-8192", max_tokens=256):
    if not client:
        return _fallback_answer_from_prompt(prompt)
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            model=model,
            temperature=0.3,
            max_tokens=max_tokens
        )
        return chat_completion.choices[0].message.content.strip()
    except Exception:
        # Fallback locally if remote call fails
        return _fallback_answer_from_prompt(prompt)

def _heuristic_metta_query(question: str) -> str:
    q = (question or "").strip()
    if not q:
        return ""
    ql = q.lower()
    # Try to detect function
    if any(w in ql for w in ["cause", "causes", "why does", "lead to"]):
        # Extract symptom-like last noun-ish token
        # Simple heuristic: last two words capitalized into PascalCase
        words = re.findall(r"[a-zA-Z]+", q)
        if words:
            symptom = ''.join(w.capitalize() for w in words[-2:]) if len(words) >= 2 else words[-1].capitalize()
            return f"(getCauses {symptom})"
    if any(w in ql for w in ["symptom", "symptoms"]):
        m = re.search(r"symptom[s]? of ([a-zA-Z ]+)", ql)
        cond = (m.group(1) if m else q).strip()
        condition = ''.join(w.capitalize() for w in re.findall(r"[a-zA-Z]+", cond))
        return f"(getSymptoms {condition})"
    if any(w in ql for w in ["treat", "treated", "treatment"]):
        m = re.search(r"treat(?:ed)? (?:for )?([a-zA-Z ]+)", ql)
        cond = (m.group(1) if m else q).strip()
        condition = ''.join(w.capitalize() for w in re.findall(r"[a-zA-Z]+", cond))
        return f"(getTreatment {condition})"
    if "prevent" in ql or "prevention" in ql:
        m = re.search(r"prevent(?:ion)? of ([a-zA-Z ]+)|prevent ([a-zA-Z ]+)", ql)
        cond = (m.group(1) or m.group(2) or q).strip() if m else q
        condition = ''.join(w.capitalize() for w in re.findall(r"[a-zA-Z]+", cond))
        return f"(getPrevention {condition})"
    m = re.search(r"why does ([a-zA-Z ]+) cause ([a-zA-Z ]+)", ql)
    if m:
        c = ''.join(w.capitalize() for w in re.findall(r"[a-zA-Z]+", m.group(1)))
        s = ''.join(w.capitalize() for w in re.findall(r"[a-zA-Z]+", m.group(2)))
        return f"(explain-cause {c} {s})"
    # Default to causes of last token
    tokens = re.findall(r"[a-zA-Z]+", q)
    if tokens:
        guess = tokens[-1].capitalize()
        return f"(getCauses {guess})"
    return ""

def generate_metta_query(question):
    """Use LLM to convert natural language to MeTTa query. Falls back to heuristics offline."""
    prompt = f"""
    You are a MeTTa query translator for a healthcare knowledge system.
    Convert the user's question into a MeTTa function call.
    Only output the MeTTa expression. No explanations.

    Available functions:
    - (getCauses $symptom)
    - (getSymptoms $condition)
    - (getTreatment $condition)
    - (getPrevention $condition)
    - (explain-cause $condition $symptom)

    Examples:
    "What causes chest pain?" → (getCauses ChestPain)
    "How is malaria treated?" → (getTreatment Malaria)
    "What are the symptoms of anxiety?" → (getSymptoms Anxiety)
    "Why does HeartAttack cause chest pain?" → (explain-cause HeartAttack ChestPain)

    Question: {question}
    →
    """
    if not client:
        return _heuristic_metta_query(question)
    try:
        return call_groq(prompt, max_tokens=64)
    except Exception:
        return _heuristic_metta_query(question)