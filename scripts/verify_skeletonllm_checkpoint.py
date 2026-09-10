"""Verify rasterizer activation checkpointing preserves outputs and input gradients."""

import argparse
import json
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from skeletonllm.model.skeletonllm_chat.draction import (
        DifferentiableSkeletonRenderer,
    )

    torch.manual_seed(42)
    renderer = DifferentiableSkeletonRenderer(
        num_gaussians=3,
        num_joints=3,
        H=32,
        W=32,
        feature_dim=3,
        metadata_dim=10,
        use_gsplat=False,
        bone_pairs=[(0, 1), (1, 2)],
    )
    means = torch.tensor(
        [[[-0.1, 0, 2], [0, 0.1, 2], [0.1, -0.1, 2.1]]], dtype=torch.float32
    )
    covariance = torch.eye(3)[None, None].repeat(1, 3, 1, 1) * 0.02
    colors = torch.rand(1, 3, 3)
    opacities = torch.ones(1, 3) * 0.7
    intrinsic = torch.tensor([[[25.0, 0, 16], [0, 25.0, 16], [0, 0, 1.0]]])
    camera = torch.eye(4)[None]
    values = []
    for method in (renderer._rasterize_impl, renderer._vectorized_rasterize):
        tensors = [
            t.clone().requires_grad_() for t in (means, covariance, colors, opacities)
        ]
        out = method(*tensors, intrinsic, camera, 32, 32)
        grads = torch.autograd.grad(out.square().mean(), tensors)
        values.append((out.detach(), grads))
    torch.testing.assert_close(values[0][0], values[1][0], rtol=0, atol=0)
    diffs = []
    for a, b in zip(values[0][1], values[1][1]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        diffs.append((a - b).abs().max().item())
    result = {
        "state": "passed",
        "max_output_difference": (values[0][0] - values[1][0]).abs().max().item(),
        "max_gradient_differences": diffs,
        "device": "cpu",
        "resolution": 32,
        "gaussians": 3,
    }
    from transformers import Qwen2Config, Qwen2ForCausalLM

    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=67,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    ).eval()
    model.requires_grad_(False)
    embeddings = torch.randn(1, 8, 16)
    labels = torch.tensor([[-100, -100, -100, -100, -100, 3, 8, 17]])
    inputs = embeddings.clone().requires_grad_()
    full = model(inputs_embeds=inputs, labels=labels)
    full.loss.backward()
    full_gradient = inputs.grad.clone()
    inputs = embeddings.clone().requires_grad_()
    hidden = model.model(inputs_embeds=inputs).last_hidden_state
    supervised = labels[..., 1:] != -100
    logits = model.lm_head(hidden[..., :-1, :][supervised]).float()
    selected_loss = torch.nn.functional.cross_entropy(
        logits, labels[..., 1:][supervised]
    )
    selected_loss.backward()
    torch.testing.assert_close(full.loss, selected_loss, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(full_gradient, inputs.grad, rtol=1e-5, atol=1e-7)
    result["supervised_projection_loss_difference"] = (
        (full.loss - selected_loss).abs().item()
    )
    result["supervised_projection_gradient_difference"] = (
        (full_gradient - inputs.grad).abs().max().item()
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
