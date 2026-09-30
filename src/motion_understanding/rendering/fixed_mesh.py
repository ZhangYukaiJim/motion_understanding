"""Cache geometry with nvdiffrast; differentiate only torch color interpolation."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def render_colors(colors, cache):
    ids = cache['vertex_ids'].long()
    weights = cache['weights'].to(colors.dtype)
    shade = cache['shade'].to(colors.dtype)
    if ids.shape[-1] != 3 or ids.shape != weights.shape:
        raise ValueError('Invalid raster interpolation shape')
    rgb = (colors[ids] * weights[..., None]).sum(-2) * shade[..., None]
    if 'pixel_indices' in cache:
        shape = tuple(int(v) for v in cache['shape'])
        indices = cache['pixel_indices'].long()
        image = colors.new_zeros((int(np.prod(shape)), 3)).index_copy(0, indices, rgb)
        image = image.reshape(*shape, 3).permute(0, 3, 1, 2)
    else:
        rgb = rgb * cache['valid'].bool()[..., None]
        image = rgb.permute(0, 3, 1, 2)
    factor = int(cache['supersample'])
    if factor > 1:
        image = F.avg_pool2d(image, factor)
    return image.clamp(0, 1)


def vertex_normals(vertices, faces):
    normals = torch.zeros_like(vertices)
    triangles = vertices[faces.long()]
    face_normals = torch.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=-1)
    for column in range(3):
        normals.index_add_(0, faces[:, column].long(), face_normals)
    return F.normalize(normals, dim=-1)


class FixedMeshRasterizer:
    def __init__(self, faces, settings, device='cuda:0'):
        import nvdiffrast.torch as dr
        self.dr = dr
        self.device = torch.device(device)
        self.faces = torch.as_tensor(faces, dtype=torch.int32, device=device)
        self.settings = settings
        self.context = dr.RasterizeCudaContext(device=self.device)

    @torch.no_grad()
    def frame(self, vertices, intrinsic, source_size, *, preserve_instances=False):
        cfg = self.settings
        height, width = cfg['height'] * cfg['supersample'], cfg['width'] * cfg['supersample']
        count = vertices.shape[1] if len(vertices) else 0
        shape = (height, width)
        empty = {'vertex_ids': np.zeros((*shape, 3), np.int32),
                 'weights': np.zeros((*shape, 3), np.float16),
                 'shade': np.zeros(shape, np.float16), 'valid': np.zeros(shape, bool)}
        if preserve_instances:
            empty['instance_ids'] = np.zeros(shape, np.int32)
        if not len(vertices):
            return empty
        v = torch.as_tensor(vertices, dtype=torch.float32, device=self.device)
        if v.ndim != 3 or v.shape[-1] != 3 or not torch.isfinite(v).all():
            raise ValueError('Invalid posed vertices')
        if intrinsic is None:
            raise ValueError('Nonempty mesh requires camera intrinsics')
        k = torch.as_tensor(intrinsic, dtype=torch.float32, device=self.device)
        source_w, source_h = source_size
        # Camera coordinates use +y downward and +z forward; nvdiffrast is bottom-up.
        flat = v.reshape(-1, 3)
        x, y, z = flat.unbind(-1)
        near, far = cfg['znear'], cfg['zfar']
        clip = torch.stack([2 * (k[0, 0] * x + k[0, 2] * z) / source_w - z,
                            z - 2 * (k[1, 1] * y + k[1, 2] * z) / source_h,
                            (far + near) / (far - near) * z - 2 * far * near / (far - near), z], -1)
        all_faces = torch.cat([self.faces + person * count for person in range(len(v))])
        rast, _ = self.dr.rasterize(self.context, clip[None].contiguous(), all_faces, (height, width))
        rast = rast[0].flip(0)
        triangle_ids = rast[..., 3].long() - 1
        valid = triangle_ids >= 0
        selected_faces = all_faces[triangle_ids.clamp_min(0)].long()
        weights = torch.stack([rast[..., 0], rast[..., 1], 1 - rast[..., 0] - rast[..., 1]], -1)
        normals = vertex_normals(flat, all_faces)
        pixel_normals = F.normalize((normals[selected_faces] * weights[..., None]).sum(-2), dim=-1)
        shade = cfg['ambient'] + cfg['diffuse'] * pixel_normals[..., 2].abs()
        result = {'vertex_ids': (selected_faces % count).cpu().numpy().astype(np.int32),
                'weights': weights.cpu().numpy().astype(np.float16),
                'shade': shade.cpu().numpy().astype(np.float16), 'valid': valid.cpu().numpy()}
        if preserve_instances:
            result['instance_ids'] = (selected_faces[..., 0] // count).cpu().numpy().astype(np.int32)
        return result
