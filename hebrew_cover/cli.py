import argparse
from pathlib import Path
from .pipeline import run_hebrew_cover

def main():
    p = argparse.ArgumentParser(description="Generate Hebrew singing over an original accompaniment.")
    p.add_argument("--audio", required=True)
    p.add_argument("--lyrics", required=True, help="Hebrew lyrics, or @path/to/lyrics.txt")
    p.add_argument("--output", default="/kaggle/working/hebrew-cover.wav")
    p.add_argument("--midi")
    p.add_argument("--nikud-override", help="Pointed Hebrew or pronunciation-corrected text")
    p.add_argument("--work-dir", default="/kaggle/working/hebrew_cover")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = p.parse_args()
    lyrics = Path(a.lyrics[1:]).read_text(encoding="utf-8") if a.lyrics.startswith("@") else a.lyrics
    result = run_hebrew_cover(a.audio, lyrics, a.output, a.midi, a.nikud_override, a.work_dir, a.device)
    print(f"HEBREW_COVER_OUTPUT:{result}")

if __name__ == "__main__":
    main()
