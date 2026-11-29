"""Convenience script for Kaggle: set the three variables below and run."""
from hebrew_cover import run_hebrew_cover

SOURCE_AUDIO = "/kaggle/input/source-audio/original.m4a"
HEBREW_LYRICS = "הכניסו כאן את המילים החדשות"
OUTPUT_WAV = "/kaggle/working/hebrew-cover.wav"
MIDI_FILE = None  # e.g. "/kaggle/input/source-midi/song.mid"

if __name__ == "__main__":
    print(run_hebrew_cover(
        audio_path=SOURCE_AUDIO,
        hebrew_lyrics=HEBREW_LYRICS,
        output_wav=OUTPUT_WAV,
        midi_path=MIDI_FILE,
    ))
