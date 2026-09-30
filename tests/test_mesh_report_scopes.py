import importlib.util
import json
from pathlib import Path


def test_report_keeps_full_test_and_demo_results_separate(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts/render_mesh_appearance_report.py'
    spec = importlib.util.spec_from_file_location('mesh_report_scopes', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / 'test.json'
    source.write_text(json.dumps({'action_labels': ['clapping']}))
    (tmp_path / 'active_demo.json').write_text(json.dumps({'name': 'demo60', 'clips': 60}))
    (tmp_path / 'active_evaluation.json').write_text(json.dumps({'scope': 'test', 'clips': 3291, 'profiles': ['direct']}))
    for scope in ('demo60', 'test'):
        folder = tmp_path / 'benchmark/checkpoint' / scope / 'direct/gray'
        folder.mkdir(parents=True)
        row = {'sequence_id': 'clip', 'condition': 'gray', 'action': 'clapping',
               'parsed_label': 'clapping', 'video': 'preview/video.webm'}
        (folder / 'predictions.jsonl').write_text(json.dumps(row) + '\n')
    module.report({'output_root': str(tmp_path), 'data': {'test_manifest': str(source)}})
    data = json.loads((tmp_path / 'report/data.json').read_text())
    assert {row['scope'] for row in data['media']} == {'test', 'demo60'}
    assert len(data['media']) == 2
    assert data['active_demo']['clips'] == 60
    assert data['active_evaluation']['clips'] == 3291
