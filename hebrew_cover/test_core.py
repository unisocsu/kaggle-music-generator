"""CPU-only smoke tests; no model weights or GPU required."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf

from hebrew_cover.pipeline import process_hebrew_text, mix_with_accompaniment, _syllable_chunks

class CoreTests(unittest.TestCase):
    def test_hebrew_text_override(self):
        x = process_hebrew_text("שלום עולם", "שָׁלוֹם עוֹלָם")
        self.assertEqual(x["spoken_text"], "שָׁלוֹם עוֹלָם")

    def test_syllable_split_nonempty(self):
        self.assertTrue(_syllable_chunks("שלום עולם"))

    def test_mix_writes_wav(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            a = d / "v.wav"; b = d / "b.wav"; out = d / "mix.wav"
            sf.write(a, np.zeros((8000, 1), dtype=np.float32), 8000)
            sf.write(b, np.zeros((8000, 2), dtype=np.float32), 8000)
            mix_with_accompaniment(a, b, out)
            self.assertTrue(out.exists())
            data, sr = sf.read(out)
            self.assertEqual(sr, 8000)
            self.assertEqual(data.shape, (8000, 2))

if __name__ == "__main__":
    unittest.main()
