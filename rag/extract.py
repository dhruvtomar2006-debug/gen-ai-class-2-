"""Step 1: load the PDF and turn every page image into text (OCR), keeping the page number."""

import pymupdf
import pytesseract
from PIL import Image


def ocr_page(page, dpi):
    """Render one PDF page to a grayscale image and run Tesseract on it."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    return pytesseract.image_to_string(image)


def load_and_extract(pdf_path, dpi=300, min_text_layer_chars=20):
    """Return one record per page.

    If a page already has a real text layer we use it. If it does not (a scanned
    page), we OCR the page image. Either way the page number stays with the text.
    """
    doc = pymupdf.open(pdf_path)
    pages = []
    for page_no, page in enumerate(doc, start=1):
        text_layer = page.get_text().strip()
        n_images = len(page.get_images(full=True))

        if len(text_layer) >= min_text_layer_chars:
            text = text_layer
            ocr_chars = 0
            method = "Text layer (PyMuPDF)"
        else:
            text = ocr_page(page, dpi)
            ocr_chars = len(text)
            method = f"OCR (Tesseract, {dpi} dpi)"

        pages.append({
            "page": page_no,
            "text": text,
            "text_layer_chars": len(text_layer),
            "images": n_images,
            "ocr_chars": ocr_chars,
            "method": method,
        })
    doc.close()
    return pages
