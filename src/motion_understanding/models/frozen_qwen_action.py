"""Frozen local Qwen with input-image gradients; intentionally not an nn.Module.

The frozen host is external to Lightning's state dict. Only the appearance model
is registered/optimized/checkpointed; the host is rebuilt from pinned metadata.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F


MESH_CONTEXT = ('These are chronological video frames of human meshes on a black background. '
                'Surface colors are synthetic, not clothing or objects. No objects or scene background are visible. ')


def action_prompt(labels):
    return (MESH_CONTEXT + 'Identify the action from body motion and interactions. '
            'Choose one exact action name from this list:\n' + '\n'.join('- ' + x for x in labels)
            + '\nReturn only the exact action name, with no explanation.')


def selected_answer_loss(logits, targets):
    if logits.shape[:2] != targets.shape:
        raise ValueError('Answer logits and targets are not causally aligned')
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())


class FrozenQwenAction:
    def __init__(self, settings, device='cuda:0'):
        from transformers import AutoConfig, AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
        self.settings = dict(settings)
        self.device = torch.device(device)
        path = Path(settings['path'])
        manifest = json.loads((path / 'download_manifest.json').read_text())
        if manifest['revision'] != settings['revision'] or manifest['repo'] != settings['repo_id']:
            raise ValueError('Qwen checkpoint identity mismatch')
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        kwargs = {'dtype': torch.bfloat16, 'device_map': {'': str(self.device)},
                  'attn_implementation': 'sdpa', 'local_files_only': True, 'trust_remote_code': False}
        self.weight_offload = bool(settings.get('inference_weight_offload', False))
        if self.weight_offload:
            if not settings.get('experimental_offload_audit', False):
                raise ValueError('Offload parity failed; this path is restricted to explicit numerical audits')
            if settings['precision'] != 'bf16' or settings['checkpoint_activations']:
                raise ValueError('Weight offload is inference-only and requires BF16 without checkpointing')
            kwargs['device_map'] = {'model.visual': str(self.device),
                'model.language_model.embed_tokens': 'cpu', 'lm_head': 'cpu',
                'model.language_model.layers': str(self.device), 'model.language_model.norm': str(self.device),
                'model.language_model.rotary_emb': str(self.device)}
            count = AutoConfig.from_pretrained(path, local_files_only=True).text_config.num_hidden_layers
            offloaded = settings.get('inference_offload_layers', 4)
            if not isinstance(offloaded, int) or not 0 <= offloaded < count:
                raise ValueError('Invalid inference decoder offload count')
            kwargs['device_map'].update({f'model.language_model.layers.{i}': 'cpu'
                                        for i in range(count - offloaded, count)})
        if settings['precision'] == 'nf4':
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=['visual', 'lm_head'])
        elif settings['precision'] != 'bf16':
            raise ValueError('Precision must explicitly be bf16 or nf4')
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(path, **kwargs)
        self.model.requires_grad_(False)
        self.model.eval()
        self.model.config.use_cache = False
        self.checkpoint_layers = []
        if settings['checkpoint_activations']:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            from transformers.modeling_layers import GradientCheckpointingLayer
            for module in self.model.modules():
                if isinstance(module, GradientCheckpointingLayer):
                    module.training = True
                    self.checkpoint_layers.append(module)
        self.assert_frozen()

    def assert_frozen(self):
        if any(p.requires_grad or p.grad is not None for p in self.model.parameters()):
            raise RuntimeError('Qwen weights must remain frozen and gradient-free')

    def inputs(self, images, prompt):
        if images.ndim != 4 or images.shape[1] != 3 or not torch.isfinite(images).all():
            raise ValueError('Expected finite RGB frames [T,3,H,W]')
        message = [{'role': 'user', 'content': [{'type': 'image'} for _ in images] + [{'type': 'text', 'text': prompt}]}]
        text = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.processor(text=[text], images=list(images.unbind(0)), return_tensors='pt',
            do_rescale=False, input_data_format='channels_first', min_pixels=self.settings['min_pixels'],
            max_pixels=self.settings['max_pixels'], return_mm_token_type_ids=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items() if isinstance(value, torch.Tensor)}
        if images.requires_grad and not inputs['pixel_values'].requires_grad:
            raise RuntimeError('Qwen image processor detached rendered pixels')
        if len(inputs['image_grid_thw']) != len(images):
            raise ValueError('Incorrect image grid count')
        return inputs

    def loss(self, images, label, labels):
        if getattr(self, 'weight_offload', False) and torch.is_grad_enabled():
            raise RuntimeError('Inference-only weight offload must not enter appearance training')
        if label not in labels:
            raise ValueError('Target is outside the supplied training labels')
        inputs = self.inputs(images, action_prompt(labels))
        prefix_length = inputs['input_ids'].shape[1]
        answer = self.processor.tokenizer.encode(label, add_special_tokens=False)
        answer.append(self.processor.tokenizer.eos_token_id)
        targets = torch.tensor([answer], device=self.device)
        inputs['input_ids'] = torch.cat([inputs['input_ids'], targets], 1)
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
        inputs['mm_token_type_ids'] = torch.cat([inputs['mm_token_type_ids'], torch.zeros_like(targets)], 1)
        positions = torch.arange(prefix_length - 1, prefix_length + len(answer) - 1, device=self.device)
        output = self.model(**inputs, logits_to_keep=positions, use_cache=False, return_dict=True)
        loss = selected_answer_loss(output.logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite Qwen action loss')
        return loss

    @torch.no_grad()
    def generate(self, images, prompt, max_new_tokens=32):
        inputs = self.inputs(images, prompt)
        for layer in self.checkpoint_layers:
            layer.training = False
        try:
            result = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
            return self.processor.tokenizer.decode(result[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        finally:
            for layer in self.checkpoint_layers:
                layer.training = True
