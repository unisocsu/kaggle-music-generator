"""Melody-conditioned Hebrew cover baseline.

Stages are independently cached under work_dir/cache. The original ACE-Step
runtime is not imported or modified.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import medfilt


def _digest(path: Path, extra: str = "") -> str:
    h = hashlib.sha256(extra.encode("utf-8"))
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _cached(cache: Path, name: str, key: str) -> Path | None:
    p = cache / f"{name}-{key}"
    return p if p.exists() else None


def _atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def separate_vocals(audio_path: Path, cache: Path, key: str, device: str = "cuda") -> tuple[Path, Path]:
    """Demucs two-stem separation. Returns (vocals, accompaniment)."""
    cached = _cached(cache, "separation", key)
    if cached and (cached / "vocals.wav").exists() and (cached / "no_vocals.wav").exists():
        return cached / "vocals.wav", cached / "no_vocals.wav"
    out = cache / f"separation-{key}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "demucs", "-n", "htdemucs", "--two-stems", "vocals",
           "-d", device, "-o", str(out), str(audio_path)]
    subprocess.run(cmd, check=True)
    stem_dir = out / "htdemucs" / audio_path.stem
    vocals, accompaniment = stem_dir / "vocals.wav", stem_dir / "no_vocals.wav"
    if not vocals.is_file() or not accompaniment.is_file():
        raise RuntimeError(f"Demucs did not produce expected stems under {stem_dir}")
    result = cache / f"separation-{key}"
    return vocals, accompaniment


def _midi_events(midi_path: Path) -> list[dict]:
    try:
        import pretty_midi
    except ImportError as exc:
        raise RuntimeError("MIDI input requires pretty_midi; install hebrew_cover/requirements-midi.txt") from exc
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = [n for inst in midi.instruments for n in inst.notes]
    if not notes:
        raise ValueError("MIDI contains no notes")
    return [{"start": float(n.start), "end": float(n.end), "f0": float(440 * 2 ** ((n.pitch - 69) / 12))}
            for n in sorted(notes, key=lambda n: n.start)]


def extract_f0(vocals_path: Path, cache: Path, key: str, midi_path: Path | None = None) -> tuple[Path, Path]:
    """Extract vocal F0 with pYIN; MIDI, when supplied, is the authoritative melody."""
    npz = cache / f"f0-{key}.npz"
    plot = cache / f"f0-{key}.png"
    if npz.exists() and plot.exists():
        return npz, plot
    y, sr = sf.read(vocals_path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    hop = 256
    if midi_path:
        events = _midi_events(midi_path)
        duration = len(y) / sr
        times = np.arange(0, duration, hop / sr)
        f0 = np.zeros_like(times, dtype=np.float32)
        for ev in events:
            f0[(times >= ev["start"]) & (times < ev["end"])] = ev["f0"]
    else:
        if sr != 22050:
            y = librosa.resample(y, orig_sr=sr, target_sr=22050)
            sr = 22050
        f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=sr, frame_length=2048,
                                     hop_length=hop, fill_na=0.0)
        f0 = np.nan_to_num(f0).astype(np.float32)
        f0[~voiced] = 0
        positive = f0 > 0
        if positive.any():
            midi_values = np.zeros_like(f0)
            midi_values[positive] = np.rint(librosa.hz_to_midi(f0[positive]))
            # Median filtering suppresses octave flicker while retaining note changes.
            filled = np.interp(np.arange(len(f0)), np.flatnonzero(positive), midi_values[positive])
            smooth = medfilt(filled, kernel_size=5)
            f0[positive] = librosa.midi_to_hz(smooth[positive])
    times = librosa.times_like(f0, sr=sr, hop_length=hop)
    np.savez_compressed(npz, times=times, f0=f0, sr=sr, hop=hop)
    plt.figure(figsize=(14, 3))
    plt.plot(times, f0, linewidth=0.8)
    plt.xlabel("Time (s)"); plt.ylabel("F0 (Hz)"); plt.title("Extracted melody / F0")
    plt.tight_layout(); plt.savefig(plot, dpi=140); plt.close()
    return npz, plot


def process_hebrew_text(text: str, override_text: str | None = None) -> dict:
    """Keep user nikud/phonetic override if supplied; otherwise preserve Hebrew text.

    Automatic nikud is deliberately not guessed. The selected MMS tokenizer handles
    unpointed Hebrew; users can pass fully pointed text for ambiguous words.
    """
    spoken = (override_text or text).strip()
    if not spoken:
        raise ValueError("Hebrew lyrics are empty")
    return {"original": text, "spoken_text": spoken, "phoneme_override": None}


def synthesize_hebrew_tts(text_info: dict, cache: Path, key: str, device: str = "cuda") -> Path:
    out = cache / f"tts-{key}.wav"
    if out.exists():
        return out
    import torch
    from transformers import AutoTokenizer, VitsModel
    model_id = os.environ.get("HEBREW_TTS_MODEL", "facebook/mms-tts-heb")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = VitsModel.from_pretrained(model_id).to(device)
    model.eval()
    inputs = tokenizer(text_info["spoken_text"], return_tensors="pt").to(device)
    with torch.inference_mode():
        waveform = model(**inputs).waveform[0].float().cpu().numpy()
    sf.write(out, waveform, int(model.config.sampling_rate), subtype="PCM_16")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _syllable_chunks(text: str) -> list[str]:
    """Approximate Hebrew syllable nuclei for timing allocation; not a linguistic aligner."""
    words = text.split()
    chunks: list[str] = []
    vowels = set("אהויְִֵֶַָׇֹֻ")
    for word in words:
        current = ""
        nuclei = 0
        for ch in word:
            current += ch
            if ch in vowels:
                nuclei += 1
                if nuclei == 1:
                    chunks.append(current)
                    current = ""
                    nuclei = 0
        if current:
            if chunks:
                chunks[-1] += current
            else:
                chunks.append(current)
    return chunks or [text]


def align_tts_to_notes(tts_path: Path, text_info: dict, f0_npz: Path, cache: Path, key: str) -> tuple[Path, Path]:
    """Time-stretch the TTS waveform to F0-derived note spans, preserving its pitch."""
    out = cache / f"aligned-{key}.wav"
    events_file = cache / f"events-{key}.json"
    if out.exists() and events_file.exists():
        return out, events_file
    data = np.load(f0_npz)
    times, f0, sr = data["times"], data["f0"], int(data["sr"])
    active = f0 > 0
    if not active.any():
        raise RuntimeError("No voiced F0 was detected; supply MIDI or inspect the separated vocal.")
    # Group adjacent voiced frames with near-identical MIDI pitch into note events.
    midi = np.zeros(len(f0), dtype=int)
    midi[active] = np.rint(librosa.hz_to_midi(f0[active])).astype(int)
    events = []
    start = None
    last = None
    for i, (t, m) in enumerate(zip(times, midi)):
        if m == 0:
            if start is not None and i - start >= 4:
                events.append({"start": float(times[start]), "end": float(t), "midi": int(last)})
            start = last = None
            continue
        if start is None:
            start, last = i, int(m)
        elif int(m) != last:
            if i - start >= 4:
                events.append({"start": float(times[start]), "end": float(t), "midi": int(last)})
            start, last = i, int(m)
    if start is not None and len(times) - start >= 4:
        events.append({"start": float(times[start]), "end": float(times[-1] + (times[1]-times[0])), "midi": int(last)})
    if not events:
        raise RuntimeError("F0 track had no stable note events")
    chunks = _syllable_chunks(text_info["spoken_text"])
    # Allocate syllables over note durations, proportionally; manual event JSON can replace this file.
    durations = np.array([max(0.08, e["end"] - e["start"]) for e in events])
    edges = np.linspace(0, len(chunks), len(events) + 1)
    assigned = []
    for i, ev in enumerate(events):
        a, b = int(round(edges[i])), int(round(edges[i+1]))
        assigned.append({**ev, "syllables": chunks[a:b] or [chunks[min(a, len(chunks)-1)]]})
    y, source_sr = sf.read(tts_path, dtype="float32")
    if y.ndim == 2: y = y.mean(axis=1)
    pieces = []
    # Evenly divide the generated speech into syllable-sized source slices.
    source_edges = np.linspace(0, len(y), len(chunks) + 1).astype(int)
    chunk_audio = [y[source_edges[i]:source_edges[i+1]] for i in range(len(chunks))]
    cursor = 0
    for ev in assigned:
        target_n = max(1, int((ev["end"] - ev["start"]) * source_sr))
        ids = [chunks.index(s) for s in ev["syllables"] if s in chunks]
        segment = np.concatenate([chunk_audio[j] for j in ids]) if ids else np.zeros(1, dtype=np.float32)
        if len(segment) < 32: segment = np.pad(segment, (0, 32-len(segment)))
        rate = len(segment) / target_n
        stretched = librosa.effects.time_stretch(segment, rate=max(0.25, min(4.0, rate)))
        if len(stretched) > target_n: stretched = stretched[:target_n]
        elif len(stretched) < target_n: stretched = np.pad(stretched, (0, target_n-len(stretched)))
        pieces.append(stretched.astype(np.float32))
        cursor += target_n
    aligned = np.concatenate(pieces)
    sf.write(out, aligned, source_sr, subtype="PCM_16")
    _atomic_json(events_file, {"events": assigned, "alignment": "approximate; review by ear"})
    return out, events_file


def apply_external_f0(aligned_tts: Path, f0_npz: Path, events_file: Path, cache: Path, key: str) -> Path:
    """Apply melody with WORLD vocoder, or RVC if an explicit trained model is configured."""
    out = cache / f"singing-{key}.wav"
    if out.exists():
        return out
    rvc_model = os.environ.get("RVC_MODEL")
    if rvc_model:
        f0_path = cache / f"external-f0-{key}.txt"
        data = np.load(f0_npz)
        f0 = data["f0"]
        # RVC CLI's --f0-file format is one pitch (Hz) per line.
        np.savetxt(f0_path, f0, fmt="%.5f")
        rvc_out = cache / f"rvc-{key}.wav"
        subprocess.run(["rvc", "infer", "-m", rvc_model, "-i", str(aligned_tts),
                        "-o", str(rvc_out), "-ff", str(f0_path)], check=True)
        shutil.copy2(rvc_out, out)
        return out
    try:
        import pyworld
    except ImportError as exc:
        raise RuntimeError("Install pyworld or configure RVC_MODEL with an installed RVC CLI and trained checkpoint") from exc
    y, sr = sf.read(aligned_tts, dtype="float64")
    if y.ndim == 2: y = y.mean(axis=1)
    f0data = np.load(f0_npz)
    source_times, source_f0 = f0data["times"], f0data["f0"]
    duration = len(y) / sr
    target_times = np.arange(0, duration, 0.005)
    melody = np.interp(target_times, source_times, source_f0, left=0, right=0)
    # WORLD requires a source F0 track to estimate spectral envelope and aperiodicity.
    frame_period = 5.0
    f0_src, t_src = pyworld.harvest(y, sr, frame_period=frame_period)
    sp = pyworld.cheaptrick(y, f0_src, t_src, sr)
    ap = pyworld.d4c(y, f0_src, t_src, sr)
    f0_target = np.interp(t_src, target_times, melody, left=0, right=0)
    # Avoid unvoiced gaps swallowing consonants; retain low-level source voicing there.
    f0_target[(f0_target <= 0) & (f0_src > 0)] = f0_src[(f0_target <= 0) & (f0_src > 0)]
    singing = pyworld.synthesize(f0_target, sp, ap, sr, frame_period)
    sf.write(out, singing.astype(np.float32), sr, subtype="PCM_16")
    return out


def mix_with_accompaniment(singing_path: Path, accompaniment_path: Path, output_path: Path,
                           vocal_gain: float = 1.0, backing_gain: float = 0.85) -> Path:
    """Mix generated vocal with original accompaniment and write a WAV master."""
    vocal, vsr = sf.read(singing_path, dtype="float32", always_2d=True)
    backing, bsr = sf.read(accompaniment_path, dtype="float32", always_2d=True)
    if vsr != bsr:
        backing = librosa.resample(backing.T, orig_sr=bsr, target_sr=vsr).T
    channels = max(vocal.shape[1], backing.shape[1])
    if vocal.shape[1] == 1 and channels == 2: vocal = np.repeat(vocal, 2, axis=1)
    if backing.shape[1] == 1 and channels == 2: backing = np.repeat(backing, 2, axis=1)
    n = min(len(vocal), len(backing))
    mix = vocal[:n] * vocal_gain + backing[:n] * backing_gain
    peak = float(np.max(np.abs(mix))) if mix.size else 0
    if peak > 0.98: mix *= 0.98 / peak
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, mix, vsr, subtype="PCM_16")
    return output_path


def run_hebrew_cover(audio_path: str | Path, hebrew_lyrics: str, output_wav: str | Path,
                     midi_path: str | Path | None = None, nikud_override: str | None = None,
                     work_dir: str | Path = "/kaggle/working/hebrew_cover",
                     device: str = "cuda") -> Path:
    """Single public entry point for the complete melody-preserving cover pipeline."""
    audio = Path(audio_path).resolve()
    if not audio.is_file(): raise FileNotFoundError(audio)
    midi = Path(midi_path).resolve() if midi_path else None
    if midi and not midi.is_file(): raise FileNotFoundError(midi)
    work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
    cache = work / "cache"; cache.mkdir(exist_ok=True)
    key = _digest(audio, hebrew_lyrics + (nikud_override or "") + (str(midi) if midi else ""))
    state = work / "state.json"
    stages = {}
    def record(stage: str, **kwargs):
        stages[stage] = kwargs
        _atomic_json(state, {"input": str(audio), "cache_key": key, "completed": stages})
    vocals, backing = separate_vocals(audio, cache, key, device)
    record("separation", vocals=str(vocals), accompaniment=str(backing))
    f0, f0_plot = extract_f0(vocals, cache, key, midi)
    record("f0", npz=str(f0), plot=str(f0_plot))
    text_info = process_hebrew_text(hebrew_lyrics, nikud_override)
    tts = synthesize_hebrew_tts(text_info, cache, key, device)
    record("tts", speech=str(tts))
    aligned, events = align_tts_to_notes(tts, text_info, f0, cache, key)
    record("alignment", audio=str(aligned), events=str(events))
    singing = apply_external_f0(aligned, f0, events, cache, key)
    record("pitch_conversion", audio=str(singing))
    result = mix_with_accompaniment(singing, backing, Path(output_wav))
    record("mix", output=str(result))
    return result
