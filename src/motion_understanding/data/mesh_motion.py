"""Track association and time-aware motion derived from immutable MHR fits."""
from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment


def associate_tracks(skeleton, frame_index, pose_boxes, image_size, padding=.08, tolerance=1.):
    """Match cached MHR boxes to original NTU boxes, without assuming array order."""
    pose_boxes = np.asarray(pose_boxes, np.float32).reshape(-1, 4)
    tracks = np.full(len(pose_boxes), -1, dtype=np.int64)
    if not len(pose_boxes):
        return tracks, {'state': 'no_people', 'unmatched': 0}
    if not np.isfinite(pose_boxes).all():
        return tracks, {'state': 'nonfinite_boxes', 'unmatched': len(tracks)}
    boxes, identities = [], []
    for i in range(skeleton.valid_bodies.shape[1]):
        single = replace(skeleton, positions_3d=skeleton.positions_3d[:, i:i+1],
                         color_xy=skeleton.color_xy[:, i:i+1], tracking_state=skeleton.tracking_state[:, i:i+1],
                         body_ids=skeleton.body_ids[:, i:i+1], valid_bodies=skeleton.valid_bodies[:, i:i+1])
        candidate = single.bboxes_xyxy(frame_index, image_size=image_size, padding_fraction=padding)
        if len(candidate):
            boxes.append(candidate[0])
            identities.append(int(single.body_ids[frame_index, 0]))
    if not boxes or len(set(identities)) != len(identities):
        return tracks, {'state': 'missing_or_duplicate_tracks', 'unmatched': len(tracks)}
    cost = np.max(np.abs(pose_boxes[:, None] - np.asarray(boxes)[None]), axis=-1)
    rows, cols = linear_sum_assignment(cost)
    errors = []
    for row, col in zip(rows, cols):
        # Ambiguous nearly identical boxes cannot establish person identity.
        if cost[row, col] <= tolerance and (cost[row] <= tolerance).sum() == 1 and (cost[:, col] <= tolerance).sum() == 1:
            tracks[row] = identities[col]
            errors.append(float(cost[row, col]))
    return tracks, {'state': 'ok' if (tracks >= 0).all() else 'unmatched_boxes',
                    'unmatched': int((tracks < 0).sum()), 'max_box_error': max(errors, default=None)}


def vertex_speeds(world_frames, track_frames, timestamps):
    """Backward differences in fitted camera coordinates; invalid pairs stay invalid."""
    times = np.asarray(timestamps, np.float64)
    if len(world_frames) != len(times) or len(track_frames) != len(times) or not len(times):
        raise ValueError('Geometry, tracks and timestamps must agree')
    if not np.isfinite(times).all() or (np.diff(times) < 0).any():
        raise ValueError('Expected finite nondecreasing timestamps')
    speeds, validity = [], []
    for i, (world, tracks) in enumerate(zip(world_frames, track_frames)):
        world = np.asarray(world, np.float32)
        tracks = np.asarray(tracks, np.int64)
        if world.ndim != 3 or world.shape[-1] != 3 or len(world) != len(tracks) or not np.isfinite(world).all():
            raise ValueError('Invalid frame geometry or tracks')
        if len(set(tracks[tracks >= 0].tolist())) != int((tracks >= 0).sum()):
            raise ValueError('Duplicate person identity within a frame')
        value = np.zeros(world.shape[:2], np.float32)
        valid = np.zeros(len(world), bool)
        if i and times[i] > times[i-1]:
            previous = {int(track): j for j, track in enumerate(track_frames[i-1]) if track >= 0}
            for j, track in enumerate(tracks):
                if track >= 0 and int(track) in previous:
                    delta = world[j] - world_frames[i-1][previous[int(track)]]
                    value[j] = np.linalg.norm(delta, axis=-1) / (times[i] - times[i-1])
                    valid[j] = True
        speeds.append(value)
        validity.append(valid)
    return speeds, validity


def speed_rgb(speeds, valid, gray, scale):
    """Global train-only scale; invalid track/time pairs are neutral Gray."""
    import torch
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Training speed scale must be positive and finite')
    values = torch.as_tensor(speeds, device=gray.device, dtype=gray.dtype)
    mask = torch.as_tensor(valid, device=gray.device, dtype=torch.bool)
    if mask.shape != values.shape[:-1] or not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid speed values or visibility mask')
    level = (values / scale).clamp(0, 1)[..., None]
    cold, warm = gray.new_tensor([.15, .52, .94]), gray.new_tensor([.95, .30, .12])
    colors = cold * (1 - level) + warm * level
    return torch.where(mask[..., None, None], colors, gray.expand_as(colors))
