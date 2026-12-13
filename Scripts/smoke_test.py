"""Synthetic integration test. Writes only under Analysis/smoke-*."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import uuid
import vlog

base = vlog.ROOT
work = base / 'Analysis' / ('smoke-' + uuid.uuid4().hex[:8])
work.mkdir(parents=True)
shutil.copyfile(base / 'local.json', work / 'local.json')
(work / 'Raw Videos').mkdir()
vlog.ROOT = work
source = work / 'Raw Videos/01 synthetic.mp4'
vlog.ff('-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=30:duration=3',
        '-f', 'lavfi', '-i', 'color=c=white:size=640x360:rate=30:duration=3',
        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=6',
        '-filter_complex', '[0:v][1:v]concat=n=2:v=1:a=0[v]', '-map', '[v]', '-map', '2:a',
        '-c:v', 'libx264', '-c:a', 'aac', source)
silent = work / 'Raw Videos/02 silent.mp4'
vlog.ff('-f', 'lavfi', '-i', 'testsrc=size=360x640:rate=24:duration=3',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', silent)
before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, silent)}
music = work / 'pulse.wav'
vlog.ff('-f', 'lavfi', '-i', r'aevalsrc=sin(2*PI*220*t)*exp(-25*mod(t\,0.5)):s=22050:d=12', music)
vlog.analyse(argparse.Namespace(no_speech=True, device='cpu'))
catalog = vlog.read(work / 'Analysis/catalog.json')
assert len(catalog['clips']) == 2
assert catalog['clips'][0]['audio_quality']['peak_dbfs'] < 0
assert catalog['clips'][1]['audio_quality'] is None
assert len(catalog['clips'][0]['shots']) >= 2, 'Scene change not found'
assert catalog['clips'][0]['shots'][1]['flags'], 'Flat scene should be flagged'
# Known fixture transcript tests subtitle timing and render without claiming ASR accuracy.
catalog['clips'][0]['shots'][0]['speech'] = [{'start': .3, 'end': 2.5, 'text': 'Synthetic subtitle test'}]
vlog.save(work / 'Analysis/catalog.json', catalog)
vlog.plan(argparse.Namespace(seconds=12, title='Synthetic test: 100% local', music=str(music), grade='cinematic', colour_correct=True))
timeline = next((work / 'Analysis').glob('edit-*/timeline.json'))
data = vlog.read(timeline)
assert data['beat_times'], 'No pulse beats detected'
assert any(not item['has_audio'] for item in data['items']), 'Silent-source branch not tested'
vlog.render(argparse.Namespace(timeline=str(timeline), final=False, resolution='1080p', encoder='nvenc'))
for resolution in ('1080p', '4k'):
    vlog.render(argparse.Namespace(timeline=str(timeline), final=True, resolution=resolution, encoder='nvenc'))
outputs = []
for path in list((work / 'Output').glob('*.mp4')) + list((work / 'Previews').glob('*.mp4')):
    info = vlog.probe(path)
    video = next(s for s in info['streams'] if s['codec_type'] == 'video')
    assert any(s['codec_type'] == 'audio' for s in info['streams'])
    vlog.ff('-v', 'error', '-i', path, '-f', 'null', '-')
    outputs.append({'path': str(path), 'width': video['width'], 'height': video['height']})
assert sorted((o['width'], o['height']) for o in outputs) == [(854, 480), (1920, 1080), (3840, 2160)]
import opentimelineio as otio
editable = otio.adapters.read_from_file(str(timeline.with_suffix('.otio')))
assert abs(editable.duration().to_seconds() - data['duration']) < .01
for path, digest in before.items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, 'Original changed'
report = {'status': 'passed', 'outputs': outputs, 'original_hashes_unchanged': True,
          'scene_count': len(catalog['clips'][0]['shots']), 'beats': len(data['beat_times']),
          'limitations': ['Synthetic footage only', 'ASR is a separate test', 'No semantic storytelling validation']}
vlog.save(work / 'report.json', report)
print(json.dumps(report, indent=2))
