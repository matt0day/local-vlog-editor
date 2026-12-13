"""Explicit setup download only. Run after obtaining the owner's approval."""
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
snapshot_download('Systran/faster-whisper-small', local_dir=root / 'models/whisper-small',
                  allow_patterns=['config.json', 'model.bin', 'tokenizer.json', 'vocabulary.*', 'preprocessor_config.json'])
print('Local small Whisper model ready.')
