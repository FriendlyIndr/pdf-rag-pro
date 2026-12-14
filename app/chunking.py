from app.config import CHUNK_SIZE, CHUNK_OVERLAP

def chunk_pages(pages: list[tuple[int, str]]) -> list[dict]:
    """Split page text into overlapping chunks without crossing page boundaries."""
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

    result = []
    for page_number, page_text in pages:
        text = " ".join(page_text.split())
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            piece = text[start:end].strip()
            if piece:
                result.append({
                    "page_number": page_number,
                    "text": piece,
                })
            if end == len(text):
                break
            start = end - CHUNK_OVERLAP
    return result
