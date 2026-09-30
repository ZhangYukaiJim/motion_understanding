"""Frozen, pooled Qwen foreground features for training-only RGB distillation."""
from collections import defaultdict
import json
from pathlib import Path

import torch

from motion_understanding.data.mesh_rgb_teacher import foreground_weights, pool_foreground


class QwenForegroundFeatures:
    """External frozen host, excluded from Lightning appearance checkpoints."""

    def __init__(self, settings, device='cuda:0', *, vision=None, processor=None):
        from transformers import AutoProcessor

        self.settings = dict(settings)
        self.device = torch.device(device)
        path = Path(settings['path'])
        manifest = json.loads((path/'download_manifest.json').read_text())
        if manifest['revision'] != settings['revision'] or manifest['repo'] != settings['repo_id']:
            raise ValueError('Feature teacher checkpoint identity mismatch')
        if settings['precision'] != 'bf16':
            raise ValueError('This feature comparison preserves the pinned BF16 backbone')
        self.processor = processor or AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.vision = vision if vision is not None else self.load_vision(path).to(self.device)
        self.assert_frozen()

    @staticmethod
    def load_vision(path):
        from safetensors import safe_open
        from transformers import Qwen3_5Config
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        path = Path(path)
        config = Qwen3_5Config.from_pretrained(path, local_files_only=True).vision_config
        config._attn_implementation = 'sdpa'
        with torch.device('meta'):
            vision = Qwen3_5VisionModel(config)
        index = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        shards = defaultdict(list)
        for name, shard in index.items():
            if name.startswith('model.visual.'):
                shards[shard].append(name)
        state = {}
        for shard, names in shards.items():
            with safe_open(path/shard, framework='pt', device='cpu') as handle:
                for name in names:
                    state[name.removeprefix('model.visual.')] = handle.get_tensor(name).to(torch.bfloat16)
        vision.load_state_dict(state, strict=True, assign=True)
        # Rotary frequencies are a nonpersistent buffer, not in safetensors.
        head_dim = config.hidden_size//config.num_heads
        vision.rotary_pos_emb.inv_freq = 1.0/(
            vision.rotary_pos_emb.theta**(torch.arange(0, head_dim//2, 2).float()/(head_dim//2)))
        if any(tensor.is_meta for tensor in list(vision.parameters())+list(vision.buffers())):
            raise ValueError('Standalone vision loader left unresolved meta tensors')
        vision.requires_grad_(False)
        vision.eval()
        return vision

    @classmethod
    def from_host(cls, host):
        if getattr(host, 'weight_offload', False):
            raise ValueError('Experimental CPU weight offload is not an approved feature backend')
        return cls(host.settings, host.device, vision=host.model.model.visual, processor=host.processor)

    def assert_frozen(self):
        if any(parameter.requires_grad or parameter.grad is not None for parameter in self.vision.parameters()):
            raise RuntimeError('Feature teacher weights must remain frozen and gradient-free')

    def features(self, images, foreground):
        if images.ndim != 4 or images.shape[1] != 3 or foreground.shape != images[:, :1].shape:
            raise ValueError('Expected aligned images and silhouette coverage')
        if not torch.isfinite(images).all():
            raise ValueError('Nonfinite teacher or mesh image')
        values = self.processor.image_processor(images=list(images.unbind(0)), return_tensors='pt',
            do_rescale=False, input_data_format='channels_first',
            min_pixels=self.settings['min_pixels'], max_pixels=self.settings['max_pixels'])
        pixels = values['pixel_values'].to(self.device)
        grid = values['image_grid_thw'].to(self.device)
        if images.requires_grad and not pixels.requires_grad:
            raise RuntimeError('Feature preprocessing detached rendered images')
        weights = foreground_weights(foreground, grid, self.vision.spatial_merge_size)
        output = self.vision(pixels, grid_thw=grid, return_dict=True).pooler_output
        return (*pool_foreground(output, weights), grid)
