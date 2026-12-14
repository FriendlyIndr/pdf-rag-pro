from groq import Groq
from app.config import GROQ_API_KEY, GROQ_MODEL

def generate_answer(question: str, sources: list[dict]) -> str | None:
    if not GROQ_API_KEY:
        return None

    context = "\n\n".join(
        f"[Source {i}: {source['filename']}, page {source['page_number']}]\n"
        f"{source['text']}"
        for i, source in enumerate(sources, start=1)
    )
    prompt = f"""Answer using only the document excerpts below.
If the excerpts do not contain enough information, say so.
Do not invent facts. Cite supporting sources using [Source N].

DOCUMENT EXCERPTS:
{context}

QUESTION:
{question}
"""
    client = Groq(api_key=GROQ_API_KEY)
    result = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": "You are a careful document question-answering assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    return result.choices[0].message.content
