"""Motion blur / defocus: keep blurry frames out of SAM2's memory.

reprompt_sharp: same ground-truth prompts as `reprompt`, but frames whose sharpness
(variance of the Laplacian on a 1/4-scale grayscale image) is in the bottom SHARP_Q of the
polyp's window are not given to SAM2. A skipped frame reuses the prediction of the last
tracked frame. Evaluation is still on every frame.

Also writes {uid}_sharp.csv (sharpness per frame) used by analyze.py for the blur breakdown.

python -m polyp.experiments.blur_skip --out results/realcolon --ckpt sam2.1_hiera_base_plus.pt --cfg configs/sam2.1/sam2.1_hiera_b+.yaml
"""
import os
import numpy as np
import pandas as pd

from polyp import realcolon_sam2 as R

SHARP_Q = 0.25


def sharpness(path):
    import cv2
    g = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return float(cv2.Laplacian(g, cv2.CV_64F).var()) if g is not None else np.nan


def load_sharpness(c):
    p = os.path.join(c['out_dir'], f"{c['uid']}_sharp.csv")
    if os.path.exists(p):
        return {'sharp': dict(pd.read_csv(p)[['frame', 'sharp']].itertuples(index=False))}
    s = {f: sharpness(f"{c['frame_dir']}/{c['video']}_{f}.jpg") for f in c['frames']}
    pd.DataFrame({'frame': list(s), 'sharp': list(s.values())}).to_csv(p, index=False)
    return {'sharp': s}


def blurry_frames(frames, sharp, prompts, q=SHARP_Q):
    """Bottom-q sharpness frames of the window. Prompt frames are never skipped."""
    v = np.array([sharp.get(f, np.nan) for f in frames], float)
    if np.isnan(v).all():
        return set()
    th = np.nanquantile(v, q)
    return {f for f, s in zip(frames, v) if s < th and f not in prompts}


def track_skip(predictor, frame_dir, video, frames, prompts, work, skip, **kw):
    kept = [f for f in frames if f not in skip]
    r = R.track(predictor, frame_dir, video, kept, prompts, work, **kw)
    out, last = {}, (None, 0.0)
    for f in frames:
        if f in r:
            last = r[f]
        out[f] = r.get(f, last)
    return out


def cond_reprompt_sharp(c):
    prompts = {f: c['boxes'][f] for f in c['plan']['reprompt']}
    skip = blurry_frames(c['frames'], c['sharp'], prompts)
    return track_skip(c['predictor'], c['frame_dir'], c['video'], c['frames'], prompts, c['work'], skip), prompts


if __name__ == '__main__':
    a = R.base_args(__doc__.splitlines()[0]).parse_args()
    os.makedirs(a.cache, exist_ok=True)
    files = R.figshare_files()
    pred = R.build_predictor(a.ckpt, a.cfg)
    for v in a.videos:
        R.run_video(v, pred, a, files, {'reprompt_sharp': cond_reprompt_sharp}, per_polyp=load_sharpness)
