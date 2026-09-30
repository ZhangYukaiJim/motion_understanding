"""Build a static HTML demo for the Phase 1 per-clip color diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from motion_understanding.models.diagnostic_mesh_colors import PerClipSurfaceColors
from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.rendering.fixed_mesh import render_colors


ROUND = Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1')
BASELINE = Path('/data/yzhanghe/ntu_mesh_static_qwen35_v1')
DEFAULT_OUTPUT = ROUND / 'phase1_demo'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text())


def load_records(path: Path):
    return {row['sequence_id']: row for row in map(json.loads, path.read_text().splitlines())}


def load_appearance(path: Path, kind: str, vertices, faces, gray, clip_count: int, bins: int):
    if kind == 'per_clip':
        model = PerClipSurfaceColors(vertices, clip_count, gray, bins=bins)
    else:
        model = StaticMeshAppearance(vertices, faces, hidden_dim=64, gray=gray)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    state = {key.removeprefix('appearance.'): value for key, value in payload['state_dict'].items()
             if key.startswith('appearance.')}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, int(payload.get('global_step', 200))


def colors_for(model, kind: str, clip_index: int, vertices: int):
    with torch.no_grad():
        if kind == 'per_clip':
            return model(clip_index)
        return model()


def encode_video(images: np.ndarray, output: Path, fps: float = 3.0):
    # OpenCV's VP90 writer is already used by the existing demo tooling.
    height, width = images.shape[1:3]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'VP90'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f'Unable to create WebM video: {output}')
    try:
        for image in images:
            writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def contact_sheet(gray: np.ndarray, learned: np.ndarray, output: Path, title: str):
    indices = np.linspace(0, len(gray) - 1, 4).round().astype(int).tolist()
    h, w = gray.shape[1:3]
    canvas = Image.new('RGB', (w * 2, h * 2 + 44), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill='black')
    for col, name, frames in ((0, 'Gray', gray), (1, 'Per-clip learned color', learned)):
        draw.text((col * w + 10, 28), name, fill='black')
        for row, index in enumerate(indices):
            canvas.paste(Image.fromarray(frames[index]), (col * w, 44 + row * (h // 2)))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phase 1 Overfit Diagnostic</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7faf8;color:#1f2926;font:14px system-ui,sans-serif}
main{max-width:1480px;margin:auto;padding:24px}h1{font-size:26px;margin:0 0 8px}h2{font-size:18px;margin:0}
.muted{color:#566861}.warning{border-left:4px solid #b86427;background:#fff3e8;padding:12px 14px;line-height:1.5;margin:18px 0}
section{padding:22px 0;border-bottom:1px solid #d8e1dc}.heading{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:12px}
.badges{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.badge{background:#e7efeb;border:1px solid #cbd9d2;padding:5px 9px;border-radius:4px}
.tools{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0}.tools label{display:inline-flex;align-items:center;gap:6px;min-height:34px}
select,button{font:inherit;border:1px solid #aebdb5;background:#fff;border-radius:4px;min-height:36px}select{padding:6px 10px;min-width:280px}button{width:38px;cursor:pointer}button:hover{background:#e6eee9}
.videos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.video-card{min-width:0}.video-card video{display:block;width:100%;aspect-ratio:1.8;background:#111}.video-card figcaption{display:flex;justify-content:space-between;gap:8px;padding-top:8px;flex-wrap:wrap}.video-card figcaption span{color:#5a6b64}
.grid{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(300px,.7fr);gap:22px}.panel{border:1px solid #d7e0db;background:#fff;border-radius:6px;padding:14px}.panel h3{margin:0 0 10px;font-size:15px}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px 8px;border-bottom:1px solid #e0e7e3;vertical-align:top}th{background:#edf3f0;font-weight:600;white-space:nowrap}
.scroll{overflow:auto}.correct{color:#167044;font-weight:600}.wrong{color:#a2392e;font-weight:600}.empty{padding:20px;color:#65766f}
.curve{width:100%;height:180px;background:#fff;border:1px solid #d7e0db;border-radius:6px}.legend{display:flex;gap:18px;font-size:12px;color:#586b62;margin-top:8px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}.blue{background:#246bce}.orange{background:#c76a24}
pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.45;font-size:13px}.footer{font-size:12px;margin-top:20px}
@media(max-width:850px){main{padding:16px}.videos,.grid{grid-template-columns:1fr}h1{font-size:23px}}
</style></head>
<body><main>
<header><h1>Phase 1 Overfit Diagnostic</h1><div class="muted">Training-only per-clip surface-color lookup vs neutral gray mesh</div>
<div class="badges"><span class="badge">Qwen3.5-9B frozen BF16</span><span class="badge">16 clips / 8 actions</span><span class="badge">200 optimizer steps</span><span class="badge">12 rendered frames</span></div></header>
<div class="warning"><strong>Diagnostic scope:</strong> the learned color map is identity-conditioned on the training clip. It is intentionally an overfit capacity test, not a deployable or generalization model. The learned colors cannot be applied to unseen clips.</div>
<section><div class="heading"><h2>Gray vs learned color</h2><span id="clipMeta" class="muted"></span></div>
<div class="tools"><label><input type="checkbox" value="gray" checked> Gray</label><label><input type="checkbox" value="per_clip_seed1" checked> Per-clip learned · seed 1</label><label><input type="checkbox" value="per_clip_seed0"> Per-clip learned · seed 0</label><label><input type="checkbox" value="shared_seed0"> Shared MLP control</label>
<select id="clip"></select><button id="play" title="Play selected videos together" aria-label="Play selected videos together">&#9654;</button><button id="pause" title="Pause selected videos" aria-label="Pause selected videos">&#10074;&#10074;</button><button id="reload" title="Reload data" aria-label="Reload data">&#8635;</button></div>
<div id="videos" class="videos"></div><div id="empty" class="empty"></div></section>
<section><div class="grid"><div class="panel"><h3>Selected clip predictions</h3><div class="scroll"><table><thead><tr><th>Condition</th><th>Direct output</th><th>Candidate output</th><th>Target</th></tr></thead><tbody id="predictions"></tbody></table></div></div><div class="panel"><h3>Clip metadata</h3><pre id="metadata"></pre></div></div></section>
<section><div class="heading"><h2>Matched training-only accuracy</h2><span class="muted">Same 16 clips and prompt</span></div><div class="scroll"><table><thead><tr><th>Condition</th><th>Direct</th><th>Candidate likelihood</th><th>Matched NLL</th><th>Changed vs Gray</th></tr></thead><tbody id="metrics"></tbody></table></div></section>
<section><div class="heading"><h2>Seed 1 learning curve</h2><span class="muted">Fixed-set Direct probe at complete optimizer steps</span></div><svg id="curve" class="curve" viewBox="0 0 900 180" role="img" aria-label="Training curve"></svg><div class="legend"><span><i class="dot blue"></i>Direct accuracy</span><span><i class="dot orange"></i>matched raw-target NLL, normalized</span></div></section>
<section><details><summary>What this experiment tests</summary><p class="muted">The per-clip lookup gives each training clip an independent low-resolution color table. If the frozen VLM cannot use rendered colors, this model should not be able to memorize the fixed set. It is a capacity and gradient-path diagnostic only; it does not test whether a shared appearance model generalizes.</p><p class="muted">Seed 0 and seed 1 are traversal-order repeats. The shared MLP is included as a control because it has no clip identity.</p></details></section>
<p class="muted footer">Source: <code>ntu_mesh_appearance_v2/round1/phase1/matched8_v1</code>. No official test clips are included.</p>
</main>
<script>
const $=id=>document.getElementById(id);let data,videoKey;
const names={gray:'Gray',per_clip_seed0:'Per-clip learned · seed 0',per_clip_seed1:'Per-clip learned · seed 1',shared_seed0:'Shared MLP control'};
const fmt=(x,n=3)=>Number.isFinite(x)?Number(x).toFixed(n):'-';
function selected(){return [...document.querySelectorAll('input[type=checkbox]:checked')].map(x=>x.value)}
function currentClip(){return data.clips.find(x=>x.id===$('clip').value)||data.clips[0]}
function renderVideos(){const clip=currentClip();if(!clip)return;const key=JSON.stringify([clip.id,selected()]);if(key===videoKey)return;videoKey=key;$('videos').replaceChildren();const items=selected().map(c=>data.media[c]?.[clip.id]).filter(Boolean);$('play').disabled=$('pause').disabled=!items.length;$('empty').textContent=items.length?'':'Select at least one condition';items.forEach(item=>{const figure=document.createElement('figure');figure.className='video-card';const video=document.createElement('video');video.src=item.video;video.controls=true;video.muted=true;video.playsInline=true;video.preload='metadata';const caption=document.createElement('figcaption');const title=document.createElement('strong');title.textContent=names[item.condition];const note=document.createElement('span');note.textContent=item.kind==='per_clip'?`identity-conditioned · seed ${item.seed}`:'shared coordinate MLP';caption.append(title,note);figure.append(video,caption);$('videos').append(figure)})}
function predictionRows(){const clip=currentClip();$('predictions').replaceChildren();selected().forEach(condition=>{const p=data.predictions[condition]?.[clip.id];if(!p)return;const tr=document.createElement('tr');const target=clip.action;const direct=p.parsed_label||'unparsed';const candidate=p.candidate_prediction||'unparsed';tr.innerHTML=`<td>${names[condition]}</td><td class="${direct===target?'correct':'wrong'}">${direct}</td><td>${candidate}</td><td>${target}</td>`;$('predictions').append(tr)});$('metadata').textContent=JSON.stringify({id:clip.id,action:clip.action,subject:clip.subject,camera:clip.camera,setup:clip.setup,repeat:clip.repeat},null,2);$('clipMeta').textContent=`${clip.action} · ${clip.id}`}
function metrics(){ $('metrics').replaceChildren();Object.entries(data.metrics).forEach(([condition,m])=>{const tr=document.createElement('tr');tr.innerHTML=`<td>${names[condition]}</td><td>${m.direct.correct}/${m.direct.total} (${(100*m.direct.accuracy).toFixed(2)}%)</td><td>${m.candidate.correct}/${m.candidate.total} (${(100*m.candidate.accuracy).toFixed(2)}%)</td><td>${fmt(m.nll,4)}</td><td>${m.changed_vs_gray==null?'-':m.changed_vs_gray}</td>`;$('metrics').append(tr)})}
function curve(){const svg=$('curve');const points=data.curve;if(!points.length)return;const w=900,h=180,pad=24;const xs=i=>pad+i*(w-2*pad)/(points.length-1||1);const ys=v=>h-pad-v*(h-2*pad);const path=(key,scale=1)=>points.map((p,i)=>`${i?'L':'M'}${xs(i).toFixed(1)},${ys(Math.max(0,Math.min(1,p[key]*scale))).toFixed(1)}`).join(' ');svg.innerHTML=`<line x1="24" y1="156" x2="876" y2="156" stroke="#bdc9c2"/><line x1="24" y1="24" x2="24" y2="156" stroke="#bdc9c2"/><path d="${path('accuracy')}" fill="none" stroke="#246bce" stroke-width="3"/><path d="${path('nll_norm')}" fill="none" stroke="#c76a24" stroke-width="3"/>${points.map((p,i)=>`<circle cx="${xs(i)}" cy="${ys(p.accuracy)}" r="3" fill="#246bce"><title>step ${p.step}: ${(100*p.accuracy).toFixed(1)}%</title></circle>`).join('')}`}
function populate(){const old=$('clip').value;$('clip').replaceChildren();data.clips.forEach(c=>$('clip').add(new Option(`${c.action} · ${c.id}`,c.id)));if(data.clips.some(c=>c.id===old))$('clip').value=old;renderVideos();predictionRows();metrics();curve()}
async function load(){const r=await fetch('data.json',{cache:'no-store'});data=await r.json();populate()}
$('clip').onchange=()=>{videoKey=null;renderVideos();predictionRows()};document.querySelectorAll('input[type=checkbox]').forEach(x=>x.onchange=()=>{videoKey=null;renderVideos();predictionRows()});$('reload').onclick=load;$('pause').onclick=()=>document.querySelectorAll('video').forEach(v=>v.pause());$('play').onclick=async()=>{const vs=[...document.querySelectorAll('video')];vs.forEach(v=>v.currentTime=0);await Promise.all(vs.map(v=>v.play()))};load();
</script></body></html>'''


def build(args):
    output = args.output.resolve()
    media_root = output / 'media'
    media_root.mkdir(parents=True, exist_ok=True)
    manifest = load_json(ROUND / 'manifests/tiny.json')
    clips = manifest['clips']
    clip_index = {row['id']: index for index, row in enumerate(clips)}
    with np.load(BASELINE / 'topology.npz') as topology:
        vertices = topology['vertices'].copy()
        faces = topology['faces'].copy()
    config = load_json(ROUND / 'config.json')
    gray = tuple(config['appearance']['gray'])
    bins = int(config['training']['grid_bins'])

    checkpoints = {
        'per_clip_seed0': (ROUND / 'phase1/per_clip_seed0_steps200/final.ckpt', 'per_clip', 0),
        'per_clip_seed1': (ROUND / 'phase1/per_clip_seed1_steps200_curves_v2/final.ckpt', 'per_clip', 1),
        'shared_seed0': (ROUND / 'phase1/shared_seed0_steps200/final.ckpt', 'shared', 0),
    }
    models = {}
    for name, (path, kind, seed) in checkpoints.items():
        models[name] = (*load_appearance(path, kind, vertices, faces, gray, len(clips), bins), kind, seed, path)

    summary = load_json(ROUND / 'phase1/matched8_v1/summary.json')
    prediction_paths = {
        'gray': ROUND / 'phase1/matched8_v1/gray/gray/predictions.jsonl',
        'per_clip_seed0': ROUND / 'phase1/matched8_v1/per_clip_seed0_steps200/per_clip_seed0_steps200/predictions.jsonl',
        'per_clip_seed1': ROUND / 'phase1/matched8_v1/per_clip_seed1_steps200_curves_v2/per_clip_seed1_steps200_curves_v2/predictions.jsonl',
        'shared_seed0': ROUND / 'phase1/matched8_v1/shared_seed0_steps200/shared_seed0_steps200/predictions.jsonl',
    }
    predictions = {name: load_records(path) for name, path in prediction_paths.items()}
    media = {name: {} for name in ['gray', *checkpoints]}
    for index, clip in enumerate(clips):
        clip_id = clip['id']
        with np.load(BASELINE / 'raster' / f'{clip_id}.npz', allow_pickle=False) as arrays:
            cache = {key: torch.from_numpy(arrays[key].copy()) for key in arrays.files}
        with torch.no_grad():
            gray_colors = torch.tensor(gray, dtype=torch.float32).expand(len(vertices), 3)
            rendered = {'gray': render_colors(gray_colors, cache)}
            for name, (model, step, kind, seed, path) in models.items():
                rendered[name] = render_colors(colors_for(model, kind, index, len(vertices)), cache)
        for condition, tensor in rendered.items():
            frames = tensor.permute(0, 2, 3, 1).clamp(0, 1).mul(255).round().byte().numpy()
            folder = media_root / condition
            folder.mkdir(parents=True, exist_ok=True)
            video_path = folder / f'{clip_id}.webm'
            encode_video(frames, video_path)
            media[condition][clip_id] = {
                'video': f'media/{condition}/{clip_id}.webm',
                'condition': condition,
                'kind': 'gray' if condition == 'gray' else models[condition][2],
                'seed': None if condition == 'gray' else models[condition][3],
                'step': None if condition == 'gray' else models[condition][1],
                'frames': int(len(frames)),
                'video_sha256': sha256(video_path),
            }
        contact_sheet(rendered['gray'].permute(0, 2, 3, 1).mul(255).round().byte().numpy(),
                      rendered['per_clip_seed1'].permute(0, 2, 3, 1).mul(255).round().byte().numpy(),
                      output / 'contact_sheets' / f'{clip_id}.png', f'{clip["action"]} · {clip_id}')

    metrics = {}
    summary_names = {
        'gray': 'gray',
        'per_clip_seed0': 'per_clip_seed0_steps200',
        'per_clip_seed1': 'per_clip_seed1_steps200_curves_v2',
        'shared_seed0': 'shared_seed0_steps200',
    }
    for condition in ['gray', *checkpoints]:
        summary_name = summary_names[condition]
        source = summary['conditions'][summary_name]
        paired = summary.get('paired_vs_gray', {}).get(summary_name)
        metrics[condition] = {
            'direct': source['free_generation'],
            'candidate': source['candidate_likelihood'],
            'nll': source.get('matched_mean_target_nll'),
            'changed_vs_gray': None if condition == 'gray' else paired.get('parsed_label', paired).get('changed_predictions'),
            'incorrect_to_correct': None if condition == 'gray' else paired.get('parsed_label', paired).get('incorrect_to_correct'),
            'correct_to_incorrect': None if condition == 'gray' else paired.get('parsed_label', paired).get('correct_to_incorrect'),
        }
    curve = []
    curves_root = ROUND / 'phase1/per_clip_seed1_steps200_curves_v2/curves'
    for path in sorted(curves_root.glob('step*/summary.json')):
        step = int(path.parent.name.removeprefix('step'))
        item = load_json(path)['conditions']['learned']
        curve.append({'step': step, 'accuracy': item['free_generation']['accuracy'],
                      'nll': item.get('matched_mean_target_nll'),
                      'nll_norm': 0.0})
    nlls = [item['nll'] for item in curve if item['nll'] is not None]
    if nlls:
        lo, hi = min(nlls), max(nlls)
        for item in curve:
            item['nll_norm'] = 0.5 if hi == lo else (item['nll'] - lo) / (hi - lo)
    data = {
        'title': 'Phase 1 Overfit Diagnostic',
        'scope': 'training_only_identity_conditioned_diagnostic',
        'clips': clips,
        'media': media,
        'predictions': predictions,
        'metrics': metrics,
        'curve': curve,
        'source': {
            'round_root': str(ROUND),
            'manifest_sha256': sha256(ROUND / 'manifests/tiny.json'),
            'baseline_root': str(BASELINE),
            'checkpoints': {name: {'path': str(path), 'sha256': sha256(path), 'seed': seed, 'kind': kind, 'step': 200}
                            for name, (path, kind, seed) in checkpoints.items()},
        },
    }
    (output / 'data.json').write_text(json.dumps(data, indent=2) + '\n')
    (output / 'index.html').write_text(HTML)
    print(json.dumps({'output': str(output), 'clips': len(clips), 'conditions': list(media),
                      'videos': sum(len(items) for items in media.values())}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args)


if __name__ == '__main__':
    main()
