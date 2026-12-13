"""Validate CUDA transcription on the synthetic Windows speech fixture."""
import json
import vlog

vlog.gpu_dlls()
from faster_whisper import WhisperModel

model = WhisperModel(str(vlog.ROOT / 'models/whisper-small'), device='cuda',
                     compute_type='int8_float16', cpu_threads=8, local_files_only=True)
segments, info = model.transcribe(str(vlog.ROOT / 'Analysis/speech-fixture.wav'),
                                   word_timestamps=True, vad_filter=True)
result = [{'start': s.start, 'end': s.end, 'text': s.text,
           'words': [{'start': w.start, 'end': w.end, 'text': w.word} for w in s.words or []]}
          for s in segments]
text = ' '.join(s['text'] for s in result).lower()
assert 'city' in text and 'coffee' in text, text
assert result and all(s['end'] > s['start'] and s['words'] for s in result)
vlog.save(vlog.ROOT / 'Analysis/asr-test.json', {'device': 'cuda', 'compute_type': 'int8_float16',
                                              'status': 'passed', 'segments': result})
print(json.dumps(result, indent=2))
