import importlib
import json
from pathlib import Path

import pytest
import torch

from motion_understanding.utils.mesh_experiment import file_hash, fingerprint


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('evaluate_mesh_phase1_full48')
    folder = tmp_path/'phase1/trial'
    folder.mkdir(parents=True)
    tiny = {'clips': [{'id': 'first'}, {'id': 'second'}], 'action_labels': ['a', 'b']}
    contract = {'kind': 'per_clip', 'seed': 1, 'steps': 200}
    payload = {'global_step': 200, 'hyper_parameters': {
        'clip_ids': ['first', 'second'], 'labels': ['a', 'b'], 'kind': 'per_clip',
        'contract_id': fingerprint(contract)}}
    (folder/'contract.json').write_text(json.dumps(contract))
    torch.save(payload, folder/'final.ckpt')
    (folder/'COMPLETED.json').write_text(json.dumps({'checkpoint_sha256': file_hash(folder/'final.ckpt')}))
    return module, tmp_path, folder, tiny, payload


def test_original_checkpoint_verified_without_expanding_training_labels(fixture):
    module, root, _, tiny, _ = fixture
    payload, metadata = module.verified_checkpoint(root, tiny, 'per_clip', 1, 200, 'trial')
    assert payload['hyper_parameters']['labels'] == ['a', 'b']
    assert metadata['training_labels'] == ['a', 'b']
    full = {'clips': tiny['clips'], 'action_labels': ['a', 'b', 'c']}
    assert module.verification_manifest(full, tiny)['action_labels'] == ['a', 'b', 'c']


@pytest.mark.parametrize('change', ['clip_order', 'labels', 'step', 'kind', 'fingerprint', 'hash', 'seed'])
def test_checkpoint_mutation_rejected(fixture, change):
    module, root, folder, tiny, payload = fixture
    hp = payload['hyper_parameters']
    if change == 'clip_order':
        hp['clip_ids'].reverse()
    elif change == 'labels':
        hp['labels'].append('c')
    elif change == 'step':
        payload['global_step'] = 199
    elif change == 'kind':
        hp['kind'] = 'shared'
    elif change == 'fingerprint':
        hp['contract_id'] = 'wrong'
    elif change == 'hash':
        payload['irrelevant_but_changed'] = True
    elif change == 'seed':
        contract = json.loads((folder/'contract.json').read_text())
        contract['seed'] = 0
        (folder/'contract.json').write_text(json.dumps(contract))
    torch.save(payload, folder/'final.ckpt')
    with pytest.raises(ValueError):
        module.verified_checkpoint(root, tiny, 'per_clip', 1, 200, 'trial')
