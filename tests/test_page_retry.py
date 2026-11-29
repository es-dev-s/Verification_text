import unittest

from extractor.text_extract import _ocr_plan_with_retry


def _scripted(*outcomes):
    calls = []

    def run(_pdf_path, plan):
        calls.append(plan["page_number"])
        return outcomes[len(calls) - 1], None

    return run, calls


class PageRetryTest(unittest.TestCase):
    plan = {"page_index": 0, "page_number": 1, "action": "ocr", "spans": []}

    def test_failed_page_is_read_again(self):
        run, calls = _scripted(
            {**self.plan, "action": "ocr_failed", "spans": [], "error": "OCR failed: boom"},
            {**self.plan, "action": "ocr", "spans": [{"text": "PUNJAB BOARD"}]},
        )
        plan, warning = _ocr_plan_with_retry("x.pdf", self.plan, ocr_page=run, delay_sec=0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(plan["spans"], [{"text": "PUNJAB BOARD"}])
        self.assertIn("second OCR pass", warning)

    def test_empty_page_is_read_again(self):
        run, calls = _scripted(
            {**self.plan, "spans": []},
            {**self.plan, "spans": []},
        )
        plan, _ = _ocr_plan_with_retry("x.pdf", self.plan, ocr_page=run, delay_sec=0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(plan["spans"], [])

    def test_read_page_runs_once(self):
        run, calls = _scripted({**self.plan, "spans": [{"text": "ok"}]})
        _ocr_plan_with_retry("x.pdf", self.plan, ocr_page=run, delay_sec=0)
        self.assertEqual(len(calls), 1)

    def test_unavailable_engine_is_not_retried(self):
        run, calls = _scripted({**self.plan, "action": "ocr_unavailable", "spans": []})
        _ocr_plan_with_retry("x.pdf", self.plan, ocr_page=run, delay_sec=0)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
