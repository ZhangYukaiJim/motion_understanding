"""Controlled static-appearance objective comparison, with a frozen RGB teacher."""
import time

import torch

from motion_understanding.data.mesh_rgb_teacher import foreground_feature_loss, raster_foreground
from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule
from motion_understanding.rendering.fixed_mesh import render_colors


class MeshDistillationModule(MeshOverfitModule):
    def __init__(self, vertices, faces, host, feature_host, labels, clip_ids, config,
                 contract_id, run_root, deadline=float('inf')):
        super().__init__(vertices, faces, host, labels, clip_ids, config, 'shared',
                         contract_id, run_root, deadline)
        self.feature_host = feature_host
        self.components = []
        self.objective = config['objective']
        if self.objective not in ('nll', 'feature', 'combined'):
            raise ValueError('Unknown controlled appearance objective')
        if self.objective != 'nll' and feature_host is None:
            raise ValueError('Feature objective requires a frozen feature host')
        if self.objective != 'feature' and not hasattr(host, 'loss'):
            raise ValueError('NLL objective requires the frozen language host')

    def training_step(self, batch, batch_idx):
        if time.monotonic() >= self.deadline:
            raise TimeoutError('Distillation training wall-time cap reached')
        colors = self.appearance()
        images = render_colors(colors, batch['cache'])
        zero = images.sum()*0
        nll, feature = zero, zero
        visible = 0
        if self.objective != 'feature':
            nll = self.host.loss(images, batch['record']['action'], self.labels)
        if self.objective != 'nll':
            prediction, valid, grid = self.feature_host.features(images, raster_foreground(batch['cache']))
            target = batch['teacher']
            if not torch.equal(grid, target['grid']) or not torch.equal(valid, target['valid']):
                raise ValueError('RGB/mesh teacher grids or frame visibility changed')
            visible = int(valid.sum())
            if visible:
                feature = foreground_feature_loss(prediction, target['embedding'], valid)
        smooth, gray = self.appearance.regularization(colors)
        settings = self.config['training']
        weighted_feature = settings['feature_weight']*feature
        loss = nll+weighted_feature+settings['smoothness_weight']*smooth+settings['gray_weight']*gray
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite appearance objective')
        self.window.append(float(loss.detach()))
        self.components.append({'nll': float(nll.detach()), 'feature': float(feature.detach()),
            'weighted_feature': float(weighted_feature.detach()), 'smoothness': float(smooth.detach()),
            'gray_prior': float(gray.detach()), 'visible_frames': visible})
        return loss

    def on_before_optimizer_step(self, optimizer):
        gradients = [parameter.grad for parameter in self.appearance.parameters() if parameter.grad is not None]
        if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
            raise FloatingPointError('Missing/nonfinite appearance gradients')
        self.host.assert_frozen()
        if self.feature_host is not None:
            self.feature_host.assert_frozen()
        self.last_metrics = {key: sum(row[key] for row in self.components)/len(self.components)
                             for key in self.components[0]}
        self.last_metrics.update(loss=sum(self.window)/len(self.window),
            contributing_microbatches=len(self.window),
            gradient_norm=float(torch.stack([value.float().norm() for value in gradients]).norm()))
        self.log_dict(self.last_metrics, on_step=True, on_epoch=False, batch_size=len(self.window))
        self.window.clear()
        self.components.clear()
