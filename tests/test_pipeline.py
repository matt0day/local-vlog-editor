import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('vlog', Path(__file__).parents[1] / 'Scripts/vlog.py')
vlog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vlog)


class SelectionTests(unittest.TestCase):
    def test_subtitle_clipping_and_offset(self):
        data = {'items': [{'start': 10, 'end': 15, 'timeline_start': 3,
                          'speech': [{'start': 9, 'end': 12, 'text': 'Hello'}]}]}
        self.assertIn('00:00:03,000 --> 00:00:05,000', vlog.subtitles(data))

    def test_hash_similarity(self):
        self.assertTrue(vlog.similar('0'*64, '0'*60+'1'*4))
        self.assertFalse(vlog.similar('', ''))
        self.assertFalse(vlog.similar('0'*64, '1'*64))

    def test_bad_timeline_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'invalid source ranges'):
            vlog.validate_timeline({'items': [{'start': 3, 'end': 2, 'timeline_start': 0}], 'duration': -1})

    def test_subtitle_control_text_escaped(self):
        data = {'items': [{'start': 0, 'end': 2, 'timeline_start': 0,
                          'speech': [{'start': 0, 'end': 1, 'text': r'{\pos(0,0)}Hello'}]}]}
        result = vlog.animated_subtitles(data)
        self.assertNotIn(r'{\pos', result)
        self.assertIn(r'{\fad(80,80)}', result)

    def test_full_conversation_not_cut_to_target(self):
        clip = {'path': 'a.mp4', 'id': 'id', 'creation_time': '', 'duration': 20,
                'has_audio': True, 'shots': [{'start': 0, 'end': 20, 'flags': [],
                  'metrics': {'sample_count': 2, 'hash': '0'*64, 'blur': 200},
                  'speech': [{'start': 1, 'end': 18, 'text': 'A sentence'}]}]}
        result = vlog.choose([clip], 5)
        self.assertEqual(len(result), 1)
        self.assertGreaterEqual(result[0]['end'], 18)

    def test_overlapping_scene_dialogue_merged(self):
        shot = {'start': 0, 'end': 5, 'flags': [],
                'metrics': {'sample_count': 2, 'hash': '0'*64, 'blur': 200},
                'speech': [{'start': 1, 'end': 8, 'text': 'One thought'}]}
        second = copy.deepcopy(shot)
        second.update(start=5, end=10)
        clip = {'path': 'a.mp4', 'id': 'id', 'creation_time': '', 'duration': 10,
                'has_audio': True, 'shots': [shot, second]}
        result = vlog.choose([clip], 30)
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]['speech']), 1)

    def test_final_requires_preview(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'timeline.json'
            vlog.save(path, {'items': []})
            with self.assertRaisesRegex(RuntimeError, 'preview first'):
                vlog.render(argparse.Namespace(timeline=str(path), final=True))


if __name__ == '__main__':
    unittest.main()
