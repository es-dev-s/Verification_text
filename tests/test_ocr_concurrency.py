import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch


class OcrConcurrencyTest(unittest.TestCase):
    def test_sidecar_threads_match_engine_count(self):
        for env, expected in [({}, "2"), ({"PADDLEOCR_WORKERS": "1"}, "1")]:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True), \
                    patch("subprocess.Popen") as launch, patch("urllib.request.urlopen") as health, \
                    patch("os.execvp", side_effect=SystemExit):
                launch.return_value.poll.return_value = None
                health.return_value.__enter__.return_value.status = 200
                with self.assertRaises(SystemExit):
                    runpy.run_path(str(Path(__file__).resolve().parents[1] / "entrypoint.py"))
                args = launch.call_args.args[0]
                self.assertEqual(args[args.index("--threads") + 1], expected)
                self.assertEqual(launch.call_args.kwargs["env"]["PADDLEOCR_WORKERS"], expected)
