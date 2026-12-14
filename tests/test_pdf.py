from app.pdf import extract_pdf

def test_extract_pdf_returns_page_text(tmp_path):
    import fitz
    path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "RAG systems retrieve relevant passages.")
    doc.save(path)
    doc.close()

    pages, page_count = extract_pdf(path)
    assert page_count == 1
    assert pages[0][0] == 1
    assert "retrieve relevant passages" in pages[0][1]
