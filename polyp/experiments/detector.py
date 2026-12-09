"""No ground truth at test time: a polyp detector supplies the SAM2 prompts.

`reprompt` uses ground-truth boxes at the first appearance and at every reappearance, so it
is an upper bound. Here a YOLO11 detector replaces the ground truth:

  train : REAL-Colon videos disjoint from the test videos (6 train, 1 val, all four centres).
          Frames with a polyp every POS_EVERY frames, all frames every NEG_EVERY frames,
          resized to IMG, YOLO format.
  detect: every evaluated frame of the test videos -> {out}/{video}/det.csv (top-5 boxes).

Conditions (no ground truth used for prompting):
  det_only          : top detection per frame, no tracking
  det_reprompt      : a detection is *confirmed* when VOTE_K of the last VOTE_N frames have a
                      detection at the same place (IoU > 0.3). Prompt SAM2 at the first
                      confirmed frame and whenever detections come back after a gap of more
                      than GAP sampled frames - the `reprompt` rule with detections instead of GT
  det_reprompt_conf : det_reprompt plus a prompt when SAM2 has been lost (empty mask or
                      confidence < LOST_CONF) for LOST_RUN frames and a detection is confirmed

python -m polyp.experiments.detector train --out results/det --data /content/det_data
python -m polyp.experiments.detector track --out results/realcolon --det results/det/yolo/train/weights/best.pt --ckpt ...
"""
import argparse, io, json, os, re, sys, tarfile
import numpy as np
import pandas as pd

from polyp import realcolon_sam2 as R

TRAIN = ['001-011', '001-008', '002-001', '002-002', '003-010', '004-008']
VAL = ['001-013']
POS_EVERY, NEG_EVERY, IMG = 5, 30, 640
TAU, VOTE_K, VOTE_N = 0.4, 3, 5
GAP = R.REPROMPT_GAP // R.STRIDE
LOST_RUN, LOST_CONF = 5, 0.5


# ---------------------------------------------------------------- training data
def build_split(videos, split, root, cache, files, delete_tar=True):
    from PIL import Image
    img_d, lab_d = f'{root}/images/{split}', f'{root}/labels/{split}'
    os.makedirs(img_d, exist_ok=True)
    os.makedirs(lab_d, exist_ok=True)
    done_p = f'{root}/{split}_done.json'
    done = json.load(open(done_p)) if os.path.exists(done_p) else []
    for v in videos:
        if v in done:
            continue
        gt, _ = R.parse_annotations(R.download(f'{v}_annotations.tar.gz', cache, files))
        by_f = {f: g[['x1', 'y1', 'x2', 'y2']].values for f, g in gt.groupby('frame')}
        tar = R.download(f'{v}_frames.tar.gz', cache, files)
        n = npos = 0
        with tarfile.open(tar, 'r|gz') as t:
            for m in t:
                mm = re.search(r'_(\d+)\.jpg$', m.name)
                if not mm:
                    continue
                f = int(mm.group(1))
                if not ((f in by_f and f % POS_EVERY == 0) or f % NEG_EVERY == 0):
                    continue
                im = Image.open(io.BytesIO(t.extractfile(m).read())).convert('RGB')
                w, h = im.size
                s = IMG / max(w, h)
                im.resize((round(w * s), round(h * s))).save(f'{img_d}/{v}_{f}.jpg', quality=90)
                lines = []
                for x1, y1, x2, y2 in by_f.get(f, []):
                    x1, x2 = np.clip([x1, x2], 0, w)
                    y1, y2 = np.clip([y1, y2], 0, h)
                    if x2 - x1 > 2 and y2 - y1 > 2:
                        lines.append(f'0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}')
                open(f'{lab_d}/{v}_{f}.txt', 'w').write('\n'.join(lines))
                n += 1
                npos += bool(lines)
        if delete_tar:
            os.remove(tar)
        done.append(v)
        json.dump(done, open(done_p, 'w'))
        print(f'[data] {split} {v}: {n} images ({npos} with polyp)', flush=True)


def train(a):
    from ultralytics import YOLO
    proj = os.path.join(a.out, 'yolo')
    best, last, flag = f'{proj}/train/weights/best.pt', f'{proj}/train/weights/last.pt', f'{proj}/train/DONE'
    if os.path.exists(flag) and os.path.exists(best):
        print('[train] already done', best, flush=True)
        return best
    yaml = f'{a.data}/data.yaml'
    open(yaml, 'w').write(f'path: {a.data}\ntrain: images/train\nval: images/val\nnames:\n  0: polyp\n')
    if os.path.exists(last):
        YOLO(last).train(resume=True)
    else:
        YOLO(a.model).train(data=yaml, imgsz=IMG, epochs=a.epochs, batch=a.bs, workers=a.workers, project=proj, name='train',
                            exist_ok=True, patience=8, seed=0, plots=True, cos_lr=True)
    open(flag, 'w').write('ok')
    return best


# ---------------------------------------------------------------- detection
def detect(weights, frame_dir, video, frames, out_csv, batch=32):
    import torch
    from ultralytics import YOLO
    model = YOLO(weights)
    rows = []
    for i in range(0, len(frames), batch):
        fs = frames[i:i + batch]
        rs = model.predict([f'{frame_dir}/{video}_{f}.jpg' for f in fs], conf=0.05, imgsz=IMG, verbose=False,
                           half=torch.cuda.is_available())
        for f, r in zip(fs, rs):
            xy, sc = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            o = np.argsort(-sc)[:5]
            rows.append({'frame': f, 'det': json.dumps([[round(float(v), 1) for v in xy[j]] + [round(float(sc[j]), 3)] for j in o])})
    pd.DataFrame(rows).to_csv(out_csv + '.part', index=False)
    os.replace(out_csv + '.part', out_csv)


def load_det(path):
    return {int(r.frame): json.loads(r.det) for r in pd.read_csv(path).itertuples()}


# ---------------------------------------------------------------- detections -> prompts
def top(dets, f, tau=TAU):
    d = dets.get(f, [])
    return d[0] if d and d[0][4] >= tau else None


def confirmed(dets, frames, i, tau=TAU, k=VOTE_K, n=VOTE_N):
    b = top(dets, frames[i], tau)
    if b is None:
        return None
    votes = 1 + sum(any(x[4] >= tau and R.box_iou(x[:4], b[:4]) > .3 for x in dets.get(frames[j], []))
                    for j in range(max(0, i - n + 1), i))
    return b if votes >= k else None


def det_prompts(dets, frames, gap=GAP):
    prompts, armed, last_seen = {}, True, -10 ** 9
    for i, f in enumerate(frames):
        if top(dets, f) is not None:
            if i - last_seen > gap:
                armed = True
            last_seen = i
        c = confirmed(dets, frames, i)
        if c is not None and armed:
            prompts[f] = [int(round(v)) for v in c[:4]]
            armed = False
    return prompts


def lost_prompts(dets, frames, res, prompts, gap=GAP):
    out, run, cool = dict(prompts), 0, -10 ** 9
    for i, f in enumerate(frames):
        pb, cf = res.get(f, (None, 0.0))
        run = run + 1 if (pb is None or cf < LOST_CONF) else 0
        c = confirmed(dets, frames, i)
        if c is not None and run >= LOST_RUN and i - cool > gap and f not in out:
            out[f] = [int(round(v)) for v in c[:4]]
            cool, run = i, 0
    return out


def det_only(dets, frames):
    out = {}
    for f in frames:
        b = top(dets, f)
        out[f] = ([int(round(v)) for v in b[:4]], float(b[4])) if b else (None, 0.0)
    return out


# ---------------------------------------------------------------- conditions
def per_video_detect(ctx):
    a, dp = ctx['args'], os.path.join(ctx['out_dir'], 'det.csv')
    if not os.path.exists(dp):
        frames = sorted({f for p in ctx['plan_all'].values() for f in p['frames']
                         if os.path.exists(f"{ctx['frame_dir']}/{ctx['video']}_{f}.jpg")})
        detect(a.det, ctx['frame_dir'], ctx['video'], frames, dp)
    return {'dets': load_det(dp)}


def cond_det_only(c):
    return det_only(c['dets'], c['frames']), {}


def cond_det_reprompt(c):
    prompts = det_prompts(c['dets'], c['frames'])
    return R.track(c['predictor'], c['frame_dir'], c['video'], c['frames'], prompts, c['work']), prompts


def cond_det_reprompt_conf(c):
    first = os.path.join(c['out_dir'], f"{c['uid']}_det_reprompt.csv")
    if os.path.exists(first):
        d0 = pd.read_csv(first)
        r0 = {int(x.frame): (json.loads(x.pred_box) if isinstance(x.pred_box, str) else None, x.conf) for x in d0.itertuples()}
        p0 = det_prompts(c['dets'], c['frames'])
    else:
        r0, p0 = cond_det_reprompt(c)
    prompts = lost_prompts(c['dets'], c['frames'], r0, p0)
    return R.track(c['predictor'], c['frame_dir'], c['video'], c['frames'], prompts, c['work']), prompts


CONDITIONS = {'det_only': cond_det_only, 'det_reprompt': cond_det_reprompt, 'det_reprompt_conf': cond_det_reprompt_conf}


def main_train(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/det')
    ap.add_argument('--cache', default='/content/realcolon')
    ap.add_argument('--data', default='/content/det_data')
    ap.add_argument('--model', default='yolo11s.pt')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    if not os.path.exists(os.path.join(a.out, 'yolo', 'train', 'DONE')):
        files = R.figshare_files()
        build_split(TRAIN, 'train', a.data, a.cache, files)
        build_split(VAL, 'val', a.data, a.cache, files)
    print('[train] weights:', train(a), flush=True)


def main_track(argv):
    ap = R.base_args()
    ap.add_argument('--det', required=True)
    ap.add_argument('--conds', nargs='+', default=list(CONDITIONS), choices=list(CONDITIONS))
    a = ap.parse_args(argv)
    os.makedirs(a.cache, exist_ok=True)
    files = R.figshare_files()
    pred = R.build_predictor(a.ckpt, a.cfg) if set(a.conds) - {'det_only'} else None
    for v in a.videos:
        R.run_video(v, pred, a, files, {c: CONDITIONS[c] for c in a.conds}, per_video=per_video_detect)


if __name__ == '__main__':
    {'train': main_train, 'track': main_track}[sys.argv[1]](sys.argv[2:])
