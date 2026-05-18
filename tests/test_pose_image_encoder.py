from __future__ import annotations

import torch

from motion_understanding.models import PoseImageEncoder, PoseImageEncoderConfig


def test_pose_image_encoder_shape():
    model = PoseImageEncoder(PoseImageEncoderConfig(num_tokens=16, token_dim=32, pose_input_dim=204))
    scene = torch.randn(2, 3, 224, 224)
    pose = torch.randn(2, 204)
    output = model(scene, pose)
    assert output.shape == (2, 16, 32)
