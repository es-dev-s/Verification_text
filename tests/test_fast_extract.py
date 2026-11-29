"""Fast read matches today's native PDF and text DOCX, and does not load Paddle."""

import os
import subprocess
import sys
import tempfile
import unittest

import fitz

from extractor.docx_extract import extract_docx
from extractor.fast_extract import fast_extract_file
from extractor.text_extract import extract_full_document


NATIVE_SENTENCE = (
    "Bachelor of Engineering in Civil Engineering. "
    "This transcript page has a real text layer and is not a scan."
)


class FastExtractTest(unittest.TestCase):
    def test_fast_module_does_not_import_paddle(self):
        subprocess.check_call(
            [
                sys.executable,
                "-c",
                "import extractor.fast_extract, sys; "
                "assert 'extractor.ocr' not in sys.modules; "
                "assert 'paddle' not in sys.modules",
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )

    def test_native_pdf_matches_the_current_extractor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "native.pdf")
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 72), NATIVE_SENTENCE, fontsize=12)
            doc.save(path)
            doc.close()

            fast = fast_extract_file(path, filename="native.pdf")
            current = extract_full_document(path, use_ocr=False, filename="native.pdf")

        self.assertFalse(fast["needs_ocr"])
        self.assertEqual(fast["method"], "native")
        self.assertEqual(fast["raw_text"], current["raw_text"])
        self.assertIn("Bachelor of Engineering", fast["raw_text"])

    def test_scanned_pdf_asks_for_ocr_without_reading_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scan.pdf")
            doc = fitz.open()
            page = doc.new_page()
            pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 80, 80), 1)
            pix.clear_with(200)
            page.insert_image(page.rect, pixmap=pix)
            doc.save(path)
            doc.close()
            fast = fast_extract_file(path, filename="scan.pdf")
        self.assertTrue(fast["needs_ocr"])
        self.assertEqual(fast["raw_text"], "")

    def test_docx_matches_the_current_text_extract(self):
        from docx import Document

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cv.docx")
            document = Document()
            document.add_paragraph("Bachelor of Engineering, civil works, 2014 to 2018.")
            document.add_paragraph("Site engineer on a bridge project.")
            document.save(path)
            fast = fast_extract_file(path, filename="cv.docx")
            current = extract_docx(path, filename="cv.docx")
        self.assertFalse(fast["needs_ocr"])
        self.assertEqual(fast["raw_text"], current["raw_text"])
        self.assertEqual(fast["method"], "docx")


if __name__ == "__main__":
    unittest.main()
