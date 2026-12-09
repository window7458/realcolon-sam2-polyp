"""SAMURAI (Yang et al., 2024): SAM2 with Kalman-filter motion modelling for mask and memory selection.

reprompt_samurai: same ground-truth prompts as `reprompt`. SAMURAI's motion state is
initialised from the first box, so tracking restarts at every prompt: a segment runs from
one prompt to the next. Long segments are chunked; the next chunk starts from the box of
the previous chunk's last predicted mask (the model's own output, not ground truth).

Needs SAMURAI's sam2 package instead of the official one (same module name):
  pip uninstall -y SAM-2 && git clone https://github.com/yangchris11/samurai && pip install -e samurai/sam2

python -m polyp.experiments.samurai --out results/realcolon --ckpt sam2.1_hiera_base_plus.pt --cfg configs/samurai/sam2.1_hiera_b+.yaml
"""
import os
import numpy as np

from polyp import realcolon_sam2 as R


def track_segments(predictor, frame_dir, video, frames, prompts, work, chunk_size=R.CHUNK, use_cuda=True):
    import torch
    res = {f: (None, 0.0) for f in frames}
    ps = sorted(f for f in prompts if f in set(frames))
    pos = {f: i for i, f in enumerate(frames)}
    for k, p0 in enumerate(ps):
        seg = frames[pos[p0]:(pos[ps[k + 1]] if k + 1 < len(ps) else len(frames))]
        box = prompts[p0]
        for c0 in range(0, len(seg), chunk_size):
            if box is None:
                break
            chunk = seg[c0:c0 + chunk_size]
            d = R.link_chunk(frame_dir, video, chunk, work)
            last = None
            with torch.inference_mode(), R.autocast(use_cuda):
                st = predictor.init_state(video_path=d, offload_video_to_cpu=True)
                predictor.add_new_points_or_box(st, frame_idx=0, obj_id=1, box=np.array(box, np.float32))
                for fi, _, logits in predictor.propagate_in_video(st):
                    m, conf = R.logits_to_pred(logits)
                    res[chunk[fi]] = (R.mask_box(m), conf)
                    if fi == len(chunk) - 1:
                        last = m
                predictor.reset_state(st)
                del st
            box = R.mask_box(last) if last is not None else None
            if use_cuda:
                torch.cuda.empty_cache()
    return res


def cond_reprompt_samurai(c):
    prompts = {f: c['boxes'][f] for f in c['plan']['reprompt']}
    return track_segments(c['predictor'], c['frame_dir'], c['video'], c['frames'], prompts, c['work']), prompts


if __name__ == '__main__':
    a = R.base_args(__doc__.splitlines()[0]).parse_args()
    os.makedirs(a.cache, exist_ok=True)
    files = R.figshare_files()
    pred = R.build_predictor(a.ckpt, a.cfg)
    for v in a.videos:
        R.run_video(v, pred, a, files, {'reprompt_samurai': cond_reprompt_samurai})
