from pathlib import Path
import fitz  # PyMuPDF

def extract_pdf(path: str | Path) -> tuple[list[tuple[int, str]], int]:
    """Return (page_number, extracted_text) pairs and total page count."""
    pages = []
    with fitz.open(path) as pdf:
        page_count = pdf.page_count
        for index, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append((index, text))
    return pages, page_count
