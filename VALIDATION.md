# Validation record

Tested on 13 December 2026 on Windows, Ryzen 7 7840HS, 32 GB installed RAM, NVIDIA RTX 4060 Laptop GPU 8 GB, driver 617.42, Python 3.12.10 and FFmpeg 9.1 full build. Exact Python package versions are in `requirements-lock.txt`.

| Area | Observed result |
| --- | --- |
| Unit tests | 7 passed: invalid timeline rejection, preview gate, conversation preservation, scene overlap merging, duplicate hashes, subtitle offset/clipping and ASS control-text escaping |
| Dependency consistency | `pip check` passed |
| CUDA speech transcription | Faster Whisper small with `int8_float16` transcribed three generated spoken sentences; expected words and word/segment timestamps verified |
| Scene detection | Known synthetic visual cut detected as two scenes |
| Quality analysis | Flat white scene flagged; extracted frame metrics generated. Real-world blur/shake classification accuracy not measured |
| Audio diagnostics | Synthetic tone peak is below full scale; clips without audio correctly report no audio metrics |
| Local vision | `qwen2.5vl:3b` processed three synthetic scenes and returned structured annotations. Two described test patterns; a blank frame produced an unsupported conversation description. Semantic correctness is not established |
| Music beats | 22 beats detected in a 12-second generated pulse fixture |
| Rendering | Successful NVENC 854×480 preview, 1920×1080 and 3840×2160 H.264 MP4 exports, with audio; all decoded without FFmpeg errors |
| Effects | Synthetic render exercises grey-world correction, cinematic grade, boundary fades, animated title/subtitles, music ducking and loudness filter. One preview frame inspected for readable text placement |
| Silent/portrait sources | Included successfully in the same render |
| Editable timeline | OTIO written and read back; duration matches JSON. Import into a third-party editor not tested |
| Original protection | Synthetic source SHA-256 hashes unchanged after all exports |
| Real footage | Not tested: the user's Raw Videos directory was empty |

Latest complete synthetic test: `Analysis/smoke-d494caa2/report.json` (local only). GPU ASR result: `Analysis/asr-test.json` (local only).

The initial PyAV 19.1 dependency failed Faster Whisper's `metadata_errors` argument; pinning PyAV 16.0.1 resolved it. FFmpeg's automatic font discovery failed on Windows; explicit use of the installed Arial font resolved title rendering. The development sandbox stalled SciPy's native import; integration tests passed outside that sandbox.

The previously installed Ollama vision model returned HTTP 500. The separately approved `qwen2.5vl:3b` download completed and its local inference integration passed. No media was sent to an external inference service.

No real-world storytelling, semantic accuracy, perceptual audio quality, loudness compliance, thermal performance, processing-time throughput or long-duration synchronisation claim is made from these short synthetic tests. Internal cross-dissolves, stabilisation and HDR/log conversion remain future work.
