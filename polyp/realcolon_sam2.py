"""Track each polyp through full-procedure REAL-Colon videos with SAM2.

A polyp leaves the field of view many times during a colonoscopy (tens to hundreds of
ground-truth tracklets per polyp). Two conditions are compared:

  baseline : one ground-truth box on the polyp's first frame, then propagate to the end
  reprompt : additionally re-prompt with the ground-truth box every time the polyp
             reappears after more than REPROMPT_GAP frames (1 s) out of view

Each polyp is evaluated on [first GT frame, last GT frame + MARGIN] sampled every STRIDE
frames. SAM2 keeps every frame of a video in memory, so the window is processed in
chunks of CHUNK frames; the last mask of a chunk is passed to the next chunk as a mask
prompt. If that mask is empty the object is considered lost and the following chunks
get no prediction until the next prompt (this makes baseline a lower bound).

Frames are fed at native resolution (e.g. 1352x1080), so boxes are never rescaled.

Output: {out}/{video}/{uid}_{cond}.csv with columns
        frame, gt_visible, gt_box, pred_box, iou, conf, prompt

Other experiments (polyp/experiments/*) reuse run_video() with their own conditions.
"""
import argparse, glob, json, os, re, shutil, tarfile, time
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

STRIDE, MARGIN, CHUNK, REPROMPT_GAP = 2, 30, 600, 30
FIGSHARE = 'https://api.figshare.com/v2/articles/22202866'
TEST_VIDEOS = ['001-006', '002-003', '003-013']


# ---------------------------------------------------------------- data
def figshare_files():
    import requests
    return {f['name']: f for f in requests.get(FIGSHARE, timeout=60).json()['files']}


def download(name, dst, files):
    import requests
    path = os.path.join(dst, name)
    if os.path.exists(path) and os.path.getsize(path) == files[name]['size']:
        return path
    print('downloading', name, round(files[name]['size'] / 1e9, 2), 'GB', flush=True)
    with requests.get(files[name]['download_url'], stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(path + '.part', 'wb') as f:
            for b in r.iter_content(1 << 24):
                f.write(b)
    os.replace(path + '.part', path)
    return path


def parse_annotations(tar_path):
    """{video}_annotations.tar.gz -> DataFrame(frame, unique_id, x1, y1, x2, y2), frame size (w, h)"""
    rows, size = [], None
    with tarfile.open(tar_path, 'r:gz') as tar:
        for m in tar:
            if not m.name.endswith('.xml'):
                continue
            root = ET.parse(tar.extractfile(m)).getroot()
            fr = int(re.search(r'_(\d+)\.xml$', m.name).group(1))
            if size is None:
                size = (int(root.find('size/width').text), int(root.find('size/height').text))
            for o in root.findall('object'):
                b = o.find('bndbox')
                rows.append((fr, o.find('unique_id').text,
                             *(int(float(b.find(k).text)) for k in ('xmin', 'ymin', 'xmax', 'ymax'))))
    df = pd.DataFrame(rows, columns=['frame', 'unique_id', 'x1', 'y1', 'x2', 'y2']).sort_values('frame')
    return df.reset_index(drop=True), size


def plan(gt):
    """Per polyp: evaluated frames (every STRIDE) and re-prompt frames (first frame of each reappearance)."""
    out = {}
    for uid, g in gt.groupby('unique_id'):
        fr = np.sort(g['frame'].unique())
        first, last = int(fr[0]), int(fr[-1])
        frames = list(range(first, last + MARGIN + 1, STRIDE))
        fs = set(fr.tolist())
        sampled_vis = [f for f in frames if f in fs]
        starts = [first] + [int(b) for a, b in zip(fr[:-1], fr[1:]) if b - a > REPROMPT_GAP]
        reprompt = sorted({next((f for f in sampled_vis if f >= s), None) for s in starts} - {None})
        out[uid] = {'frames': frames, 'reprompt': reprompt,
                    'tracklets': 1 + int(np.sum(np.diff(fr) > 1)), 'reappear': len(starts) - 1,
                    'gt_frames': len(fr)}
    return out


def extract_frames(tar_path, need, dst):
    """Stream through a frames tar once and keep only the frames we need."""
    os.makedirs(dst, exist_ok=True)
    have = {int(re.search(r'_(\d+)\.jpg$', p).group(1)) for p in glob.glob(f'{dst}/*.jpg')}
    todo = set(need) - have
    if not todo:
        return
    print(f'  extracting {len(todo)} frames', flush=True)
    with tarfile.open(tar_path, 'r|gz') as tar:
        for m in tar:
            mm = re.search(r'_(\d+)\.jpg$', m.name)
            if mm and int(mm.group(1)) in todo:
                with open(f'{dst}/{os.path.basename(m.name)}', 'wb') as f:
                    f.write(tar.extractfile(m).read())
                todo.discard(int(mm.group(1)))
                if not todo:
                    break


# ---------------------------------------------------------------- metrics
def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def mask_box(m):
    ys, xs = np.where(m)
    return None if len(xs) == 0 else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def logits_to_pred(logits):
    import torch
    lg = logits[0, 0].float()
    m = (lg > 0).cpu().numpy()
    prob = torch.sigmoid(lg)
    conf = float(prob[lg > 0].mean()) if m.any() else float(prob.max())
    return m, conf


def link_chunk(frame_dir, video, chunk, work):
    d = os.path.join(work, 'chunk')
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for i, f in enumerate(chunk):
        os.symlink(os.path.abspath(f'{frame_dir}/{video}_{f}.jpg'), f'{d}/{i:06d}.jpg')
    return d


def autocast(use_cuda):
    import contextlib
    import torch
    from polyp.amp import amp_dtype
    return torch.autocast('cuda', dtype=amp_dtype()) if use_cuda else contextlib.nullcontext()


# ---------------------------------------------------------------- tracking
def track(predictor, frame_dir, video, frames, prompts, work, chunk_size=CHUNK, use_cuda=True):
    """frames: sorted original frame ids. prompts: {frame: box}. Returns {frame: (pred_box, conf)}."""
    import torch
    res, carry = {}, None                      # carry = last mask of the previous chunk
    for c0 in range(0, len(frames), chunk_size):
        chunk = frames[c0:c0 + chunk_size]
        cset = set(chunk)
        p_here = {f: b for f, b in prompts.items() if f in cset}
        if carry is None and not p_here:       # lost (or before the first prompt) and nothing new here
            for f in chunk:
                res[f] = (None, 0.0)
            continue
        d = link_chunk(frame_dir, video, chunk, work)
        idx = {f: i for i, f in enumerate(chunk)}
        last = None
        with torch.inference_mode(), autocast(use_cuda):
            st = predictor.init_state(video_path=d, offload_video_to_cpu=True)
            if carry is not None and chunk[0] not in p_here:
                predictor.add_new_mask(st, frame_idx=0, obj_id=1, mask=carry)
            for f, b in p_here.items():
                predictor.add_new_points_or_box(st, frame_idx=idx[f], obj_id=1, box=np.array(b, np.float32))
            for fi, _, logits in predictor.propagate_in_video(st):
                m, conf = logits_to_pred(logits)
                res[chunk[fi]] = (mask_box(m), conf)
                if fi == len(chunk) - 1:
                    last = m
            predictor.reset_state(st)
            del st
        carry = last if (last is not None and last.any()) else None
        for f in chunk:                        # frames before the first prompt in this chunk
            res.setdefault(f, (None, 0.0))
        if use_cuda:
            torch.cuda.empty_cache()
    return res


def cond_baseline(c):
    rp = c['plan']['reprompt']
    prompts = {rp[0]: c['boxes'][rp[0]]}
    return track(c['predictor'], c['frame_dir'], c['video'], c['frames'], prompts, c['work']), prompts


def cond_reprompt(c):
    prompts = {f: c['boxes'][f] for f in c['plan']['reprompt']}
    return track(c['predictor'], c['frame_dir'], c['video'], c['frames'], prompts, c['work']), prompts


CONDITIONS = {'baseline': cond_baseline, 'reprompt': cond_reprompt}


# ---------------------------------------------------------------- driver
def load_video(video, a, files):
    out_dir = os.path.join(a.out, video)
    os.makedirs(out_dir, exist_ok=True)
    gtp, metap = os.path.join(out_dir, 'gt.csv'), os.path.join(out_dir, 'meta.json')
    if os.path.exists(gtp) and os.path.exists(metap):
        gt, size = pd.read_csv(gtp), tuple(json.load(open(metap))['size'])
    else:
        gt, size = parse_annotations(download(f'{video}_annotations.tar.gz', a.cache, files))
        gt.to_csv(gtp, index=False)
    pl = plan(gt)
    json.dump({'video': video, 'size': size, 'stride': STRIDE, 'margin': MARGIN, 'chunk': CHUNK, 'reprompt_gap': REPROMPT_GAP,
               'polyps': {u: {'reprompt_frames': p['reprompt'], 'tracklets': p['tracklets'], 'reappear': p['reappear'],
                              'gt_frames': p['gt_frames'], 'n_frames': len(p['frames'])} for u, p in pl.items()}},
              open(metap, 'w'), indent=1)
    return out_dir, gt, pl


def ensure_frames(video, a, files, pl):
    frame_dir = os.path.join(a.cache, f'{video}_frames')
    need = sorted({f for p in pl.values() for f in p['frames']})
    if len(glob.glob(f'{frame_dir}/*.jpg')) < len(need) * 0.95:
        tar = download(f'{video}_frames.tar.gz', a.cache, files)
        extract_frames(tar, need, frame_dir)
        if a.delete_tar:
            os.remove(tar)
    return frame_dir


def run_video(video, predictor, a, files, conditions, per_video=None, per_polyp=None):
    """Run every condition for every polyp of a video; skip results that already exist.
    conditions: {name: fn(ctx) -> (res, prompts)}. per_video / per_polyp: optional hooks that add keys to ctx."""
    out_dir, gt, pl = load_video(video, a, files)
    todo = [(u, c) for u in pl for c in conditions if not os.path.exists(os.path.join(out_dir, f'{u}_{c}.csv'))]
    if not todo:
        print(video, 'done', flush=True)
        return
    frame_dir = ensure_frames(video, a, files, pl)
    ctx = {'predictor': predictor, 'video': video, 'frame_dir': frame_dir, 'work': a.cache, 'out_dir': out_dir, 'plan_all': pl, 'args': a}
    if per_video:
        ctx.update(per_video(ctx) or {})
    for uid, p in pl.items():
        names = [c for c in conditions if (uid, c) in set(todo)]
        if not names:
            continue
        g = gt[gt.unique_id == uid]
        boxes = {int(r.frame): [int(r.x1), int(r.y1), int(r.x2), int(r.y2)] for r in g.itertuples()}
        frames = [f for f in p['frames'] if os.path.exists(f'{frame_dir}/{video}_{f}.jpg')]
        c = dict(ctx, uid=uid, plan=p, boxes=boxes, frames=frames)
        if per_polyp:
            c.update(per_polyp(c) or {})
        for name in names:
            t0 = time.time()
            res, prompts = conditions[name](c)
            rows = []
            for f in frames:
                pb, conf = res.get(f, (None, 0.0))
                gb = boxes.get(f)
                rows.append({'frame': f, 'gt_visible': gb is not None, 'gt_box': json.dumps(gb), 'pred_box': json.dumps(pb),
                             'iou': box_iou(pb, gb) if gb is not None else np.nan, 'conf': conf, 'prompt': f in prompts})
            df = pd.DataFrame(rows)
            path = os.path.join(out_dir, f'{uid}_{name}.csv')
            df.to_csv(path + '.part', index=False)
            os.replace(path + '.part', path)
            vis = df[df.gt_visible]
            print(f'{video} {uid} {name}: {len(frames)} frames {time.time()-t0:.0f}s  prompts {len(prompts)}  '
                  f'success@0.5 {(vis.iou >= .5).mean():.3f}  mean IoU {vis.iou.mean():.3f}', flush=True)


def build_predictor(ckpt, cfg='configs/sam2.1/sam2.1_hiera_l.yaml'):
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor(cfg, ckpt, device='cuda')


def base_args(desc=None):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument('--videos', nargs='+', default=TEST_VIDEOS)
    ap.add_argument('--out', default='results/realcolon')
    ap.add_argument('--cache', default='/content/realcolon')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--cfg', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    ap.add_argument('--delete_tar', action='store_true')
    return ap


if __name__ == '__main__':
    ap = base_args(__doc__.splitlines()[0])
    ap.add_argument('--conds', nargs='+', default=list(CONDITIONS), choices=list(CONDITIONS))
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    files = figshare_files()
    pred = build_predictor(a.ckpt, a.cfg)
    for v in a.videos:
        run_video(v, pred, a, files, {c: CONDITIONS[c] for c in a.conds})
