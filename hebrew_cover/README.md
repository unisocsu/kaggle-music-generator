# Hebrew Cover — melody-conditioned singing prototype

This module is separate from ACE-Step. It does not edit or import the ACE-Step server.
The single entry point is `run_hebrew_cover()` in `hebrew_cover.pipeline`.

## Design decisions and known limitations

1. **Separation:** Demucs `htdemucs`, two stems, CUDA by default. It downloads its checkpoint on first use and caches the separated stems.
2. **Melody:** if a MIDI is supplied, MIDI notes are the source of F0. Otherwise pYIN estimates F0 from the separated vocal and writes an inspectable PNG. This is a baseline pitch tracker, not RMVPE.
3. **Hebrew:** MMS-TTS `facebook/mms-tts-heb` produces speech. The model supports Hebrew but is not a singing model. Text is passed as entered. Automatic Hebrew nikud is not claimed; use `nikud_override` to supply pointed text where ambiguity matters.
4. **Alignment:** syllable splitting and note assignment are approximate. The current baseline distributes generated speech chunks over detected note events; inspect and correct `events-*.json` if the phrase-to-note alignment is poor. It is not a forced phoneme aligner.
5. **Pitch conversion:** default is WORLD vocoder resynthesis with the extracted external F0 contour. This is an explicit F0-controlled signal-processing baseline, not a learned singer-conversion model; timbre can sound synthetic. If an RVC CLI and a trained RVC checkpoint are available, set `RVC_MODEL`; the module writes an external F0 file and calls the documented RVC CLI `--f0-file` path. RVC without a compatible trained checkpoint is not usable.
6. **SoulX-Singer:** not wired in. Its published conditioning modes include F0/MIDI, but its documented training/inference data are Mandarin, English and Cantonese; Hebrew pronunciation quality is unverified.
7. **Checkpoints:** stage outputs are cached under `work_dir/cache`; `state.json` records completed stages. A repeated run with identical source audio and lyrics reuses cached artifacts.
8. **Runtime:** Demucs and MMS-TTS weights are downloaded at first run. T4/P100 runtime and peak memory have not been benchmarked here. A Kaggle internet-enabled GPU session is needed.
9. **Licenses:** MMS-TTS Hebrew model card is CC-BY-NC-4.0; review licensing before any commercial use. Demucs and the other libraries have their own licenses.

## Kaggle setup

From a Kaggle notebook with GPU and Internet enabled, clone this repository and run:

```bash
%cd /kaggle/working/kaggle-music-generator
!python -m pip install -r hebrew_cover/requirements.txt
!python -m pip install -r hebrew_cover/requirements-midi.txt  # only if using MIDI
```

Then:

```python
from hebrew_cover import run_hebrew_cover
output = run_hebrew_cover(
    audio_path="/kaggle/input/your-dataset/source.m4a",
    hebrew_lyrics="כאן מכניסים את המילים החדשות",
    output_wav="/kaggle/working/hebrew-cover.wav",
    midi_path=None,                 # optional .mid/.midi
    nikud_override=None,            # optional fully pointed Hebrew
    work_dir="/kaggle/working/hebrew_cover",
    device="cuda",
)
print(output)
```

CLI alternative:

```bash
python -m hebrew_cover.cli --audio source.m4a --lyrics @lyrics.txt --output result.wav
```

## Inspectable intermediate files

- `cache/separation-<key>/htdemucs/<track>/vocals.wav`
- `cache/separation-<key>/htdemucs/<track>/no_vocals.wav`
- `cache/f0-<key>.png` and `.npz`
- `cache/tts-<key>.wav`
- `cache/aligned-<key>.wav`
- `cache/events-<key>.json`
- `cache/singing-<key>.wav`
- final WAV at the path passed to `output_wav`

## Verification status

CPU-only tests cover Hebrew text override, syllable helper and stereo mixing. Full pipeline tests require downloading Demucs and MMS weights, and GPU inference; they were not run during repository authoring. The exact external-F0 RVC behavior depends on the installed RVC CLI version and a compatible model and is therefore optional.
