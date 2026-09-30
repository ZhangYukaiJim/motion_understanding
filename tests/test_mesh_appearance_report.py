from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def test_report_preserves_prompt_profiles_and_ignores_partial_prediction(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts/render_mesh_appearance_report.py'
    spec = importlib.util.spec_from_file_location('mesh_report', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    test_manifest = tmp_path / 'test.json'
    test_manifest.write_text(json.dumps({'action_labels': ['clapping']}))
    for profile, prediction in [('direct', 'clapping'), ('fewshot', None)]:
        folder = tmp_path / 'benchmark' / 'checkpoint' / 'test' / profile / 'gray'
        folder.mkdir(parents=True)
        row = {'sequence_id': 'clip', 'condition': 'gray', 'action': 'clapping',
               'parsed_label': prediction, 'video': 'preview/video.webm'}
        (folder / 'predictions.jsonl').write_text(json.dumps(row) + '\n{"sequence_id":')
    module.report({'output_root': str(tmp_path), 'data': {'test_manifest': str(test_manifest)}})
    data = json.loads((tmp_path / 'report/data.json').read_text())
    assert len(data['media']) == 2
    by_profile = {row['profile']: row for row in data['media']}
    assert by_profile['direct']['prediction'] == 'clapping'
    assert by_profile['fewshot']['prediction'] is None
    assert {row['checkpoint'] for row in data['media']} == {'checkpoint'}
    assert data['pipeline']['state'] == 'pending'
    assert len(data['prompts']) == 3
