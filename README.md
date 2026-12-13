# Local Vlog Editor

A local, preview-first Windows editing pipeline for an RTX 4060 8 GB. Raw footage stays on your computer. The automatic output is a **rough cut for review**, not a guarantee of professional storytelling.

## Workflow

```mermaid
flowchart LR
  A[Read-only footage] --> B[Scenes / frames / quality]
  A --> C[Local Whisper transcript]
  B --> D[Optional local vision descriptions]
  C --> D
  B --> E[Chronological selection]
  C --> E
  D --> E
  M[Local music] --> F[Beat detection]
  F --> E
  E --> G[JSON + OTIO timeline]
  G --> H[480p preview]
  H --> I[Review]
  I --> J[1080p or 4K NVENC export]
```

## Setup

Install Python 3.12 and a full FFmpeg build with NVENC, libass and drawtext. Install software only with the machine owner's approval. FFmpeg and NVIDIA licensing is independent of this project's source licence.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Create `local.json` containing absolute paths to `ffmpeg.exe` and `ffprobe.exe`:

```json
{"ffmpeg":"C:\\tools\\ffmpeg\\bin\\ffmpeg.exe","ffprobe":"C:\\tools\\ffmpeg\\bin\\ffprobe.exe"}
```

The Python NVIDIA wheels provide CUDA 12 cuBLAS and cuDNN 9 DLLs. A compatible NVIDIA driver is also required. The pipeline adds the environment's DLL directories at runtime; it does not change the system PATH. CPU transcription and encoding are explicit options if GPU execution fails.

`requirements-lock.txt` records the tested Windows environment. `requirements.txt` describes the direct dependencies for deliberate upgrades; rerun validation after upgrading. PyAV is pinned because its newer API broke Faster Whisper in testing.

After approving the model download, run:

```powershell
.\.venv\Scripts\python.exe Scripts\download_model.py
.\Scripts\vlog.ps1 doctor
```

Model download contacts Hugging Face and downloads `Systran/faster-whisper-small`. Editing loads this directory with `local_files_only=True`. No footage is involved in downloads. `small` with `int8_float16`, one worker and eight CPU threads is a conservative starting configuration for 8 GB VRAM. It is not a hardware performance benchmark.

## Make a vlog

Place footage in `Raw Videos` and optional licensed music in `Music`. These directories may contain subdirectories. Keep generated files out of `Raw Videos`.

```powershell
.\Scripts\vlog.ps1 analyse
# Optional: add descriptions using an already installed local Ollama vision model.
.\Scripts\vlog.ps1 understand --model YOUR_LOCAL_VISION_MODEL
.\Scripts\vlog.ps1 plan --seconds 180 --title "A day out" --music "Music\track.mp3" --grade cinematic --colour-correct
```

The tested optional model is `qwen2.5vl:3b`. Downloading it with Ollama is a separate, owner-approved setup step. Vision processing can take several minutes; it runs serially to limit VRAM use. It was able to describe synthetic test patterns, but also invented a conversation for a blank frame, so its descriptions and interest scores must be treated as suggestions.

`plan` prints the path to a new `Analysis\edit-...\timeline.json`. Use that path below:

```powershell
.\Scripts\vlog.ps1 render "Analysis\edit-...\timeline.json"
# Watch the preview in Previews before requesting a final render.
.\Scripts\vlog.ps1 render "Analysis\edit-...\timeline.json" --final --resolution 1080p
.\Scripts\vlog.ps1 render "Analysis\edit-...\timeline.json" --final --resolution 4k
```

A final export requires a successful preview for the exact timeline. Editing the JSON invalidates the preview receipt. The program cannot determine whether a person watched the preview. Outputs have unique names; FFmpeg refuses overwrites. Original source size and modification time are checked before rendering. Synthetic tests additionally compare SHA-256 hashes before and after the pipeline.

For CPU fallback, use `analyse --device cpu` and `render ... --encoder cpu`. `analyse --no-speech` skips transcription explicitly. There is no silent fallback to missing analysis.

## What the automatic edit does

- PySceneDetect finds shot boundaries. OpenCV saves up to six 320×180 samples per scene and calculates sharpness, exposure clipping, perceptual hashes and sparse motion instability.
- Faster Whisper generates segment and word timestamps with voice activity detection. Full transcript segments are preserved across scene boundaries; a long conversation can exceed the requested target duration.
- Audio analysis reports mono RMS/peak dBFS, clipping and near-silent sample fractions. These are diagnostics, not speech-quality or noise classifiers.
- Selection favours speech and sharp footage, penalises quality flags, suppresses visually similar non-speech shots, and keeps chronological order. Embedded creation timestamps take precedence over filename order; absent or inconsistent camera clocks need review.
- Optional `understand` uses one middle frame per shot and the transcript to produce local model descriptions, topic tags and interest scores. These improve selection scores and topic overlap for B-roll. This is not a full narrative planner or an overlay B-roll editor. Model output may be wrong.
- Librosa detects music beats. Non-speech shot ends can shorten by up to 0.5 seconds to meet a beat. Dialogue is not shortened to match music.
- Rendering fits portrait/landscape sources into 16:9 without cropping, normalises frame rate to 30 fps, supplies silence for missing audio, applies optional restrained contrast/saturation grading, fades the programme in/out, adds a fading title and fading timed subtitles, ducks music, and applies single-pass loudness normalisation targeting −16 LUFS and −1.5 dBTP. `--colour-correct` applies conservative grey-world channel gains capped at ±8%; review scenes with intentionally coloured lighting. PCM intermediate audio avoids repeated AAC padding at cuts.
- NVENC performs H.264 encoding. Decode, scaling, filters and most analysis run on CPU. 4K export can upscale low-resolution footage; it cannot recover missing detail. This initial renderer encodes selected segments and the final composite in two passes and prioritises predictable behaviour over maximum speed.
- OTIO exports editable source trims and original audio plus a music track. Editor support varies. Render-only effects, titles, mixing and music looping are described in timeline metadata, not reconstructed as editor-native effects. JSON is the authoritative render timeline.

## Boundaries and privacy

The pipeline has no external video-processing API. Optional Ollama calls are pinned to `127.0.0.1`, ignore proxies, refuse redirects and reject models advertised as cloud-backed. Use only a trusted local Ollama server; the client cannot prove what a modified server does internally. Models are unloaded after each vision request to release GPU memory.

Blur, shake, repetition and interest are heuristics. Intentional camera movement, flat backgrounds, low-light scenes and repeated subjects can be misclassified. Sparse samples can miss brief events. Speaker diarisation, face identification, stabilisation, HDR/log conversion, calibrated colour matching, multicamera synchronisation, narrative generation and internal cross-dissolves are not implemented. Review camera colour formats before using the SDR renderer.

`Analysis` contains local paths, transcripts, thumbnails and audio derivatives. Treat it as private. `.gitignore` excludes media, analysis, outputs, models, machine configuration and virtual environments. Source publishing must use an explicit allowlist; never upload whole project folders.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe Scripts\smoke_test.py
```

The smoke test generates its own footage under `Analysis`, tests scene analysis, beat detection, silent portrait footage, subtitle/title rendering, OTIO round-trip, 480p preview and 1080p/4K NVENC exports, decodes all outputs and checks source hashes. It never writes to the real `Raw Videos` folder. Reports and generated fixtures remain local. See `VALIDATION.md` for actual results and untested areas.

References: [Faster Whisper](https://github.com/SYSTRAN/faster-whisper), [FFmpeg filters](https://ffmpeg.org/ffmpeg-filters.html), [Ollama vision](https://docs.ollama.com/capabilities/vision).
