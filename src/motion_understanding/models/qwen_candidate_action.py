"""Auxiliary candidate likelihoods; the v1 free-generation protocol stays unchanged."""
from contextlib import contextmanager
import json

import torch
import torch.nn.functional as F

from motion_understanding.models.frozen_qwen_action import FrozenQwenAction


CANDIDATE_FORMAT = 'json_label_evidence_v1'
CANDIDATE_EVIDENCE = 'The body motion supports this action.'


def candidate_answer_text(label):
    """Return the fixed JSON target used only by candidate likelihood scoring."""
    if not isinstance(label, str) or not label:
        raise ValueError('Candidate labels must be non-empty strings')
    return json.dumps({'label': label, 'evidence': CANDIDATE_EVIDENCE},
                      ensure_ascii=False, separators=(',', ':'))


def token_log_likelihood(logits, targets):
    if logits.shape[:2] != targets.shape or targets.numel() == 0:
        raise ValueError('Candidate tokens are not causally aligned')
    values = F.log_softmax(logits.float(), dim=-1).gather(-1, targets[..., None]).squeeze(-1)
    return values.mean(), values.sum(), values


@contextmanager
def evaluation_checkpoint_state(layers):
    states = [layer.training for layer in layers]
    try:
        for layer in layers:
            layer.training = False
        yield
    finally:
        for layer, state in zip(layers, states):
            layer.training = state


class QwenCandidateAction(FrozenQwenAction):
    def answer_score(self, prefix, label, answer_text=None):
        target_text = label if answer_text is None else answer_text
        answer = self.processor.tokenizer.encode(target_text, add_special_tokens=False)
        eos = self.processor.tokenizer.eos_token_id
        if eos is None:
            raise ValueError('Candidate scoring requires an EOS token')
        answer.append(eos)
        target = torch.tensor([answer], device=self.device)
        length = prefix['input_ids'].shape[1]
        inputs = {**prefix, 'input_ids': torch.cat([prefix['input_ids'], target], dim=1),
                  'attention_mask': torch.cat([prefix['attention_mask'], torch.ones_like(target)], dim=1),
                  'mm_token_type_ids': torch.cat([prefix['mm_token_type_ids'], torch.zeros_like(target)], dim=1)}
        positions = torch.arange(length - 1, length + len(answer) - 1, device=self.device)
        output = self.model(**inputs, logits_to_keep=positions, use_cache=False, return_dict=True)
        mean, total, tokens = token_log_likelihood(output.logits, target)
        if not torch.isfinite(tokens).all():
            raise FloatingPointError('Nonfinite candidate token scores')
        return mean, total, tokens, answer

    @torch.no_grad()
    def score_candidates(self, images, prompt, labels):
        if len(labels) < 2 or len(set(labels)) != len(labels):
            raise ValueError('Candidate labels must be unique and contain at least two entries')
        with evaluation_checkpoint_state(self.checkpoint_layers):
            prefix = self.inputs(images, prompt)
            result = []
            for label in labels:
                answer_text = candidate_answer_text(label)
                mean, total, tokens, ids = self.answer_score(prefix, label, answer_text)
                result.append({'label': label, 'mean_log_likelihood': float(mean), 'sum_log_likelihood': float(total),
                               'token_log_likelihoods': tokens[0].tolist(), 'token_ids_including_eos': ids,
                               'answer_text': answer_text})
        ranked = sorted(result, key=lambda row: row['mean_log_likelihood'], reverse=True)
        return {'prediction': ranked[0]['label'], 'margin': ranked[0]['mean_log_likelihood'] - ranked[1]['mean_log_likelihood'],
                'scores': result, 'ranking': [row['label'] for row in ranked], 'normalization': 'mean_including_eos',
                'answer_encoding': f'{CANDIDATE_FORMAT}_then_eos', 'calibrated_probabilities': False}
