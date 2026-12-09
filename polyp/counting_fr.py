"""Polyp counting metrics on our tracking results, following the REAL-Colon counting papers:

  [TPC]  Parolari et al., "Towards Polyp Counting In Full-Procedure Colonoscopy Videos", ISBI 2025
  [TASC] Parolari et al., "Temporally-Aware Supervised Contrastive Learning for Polyp Counting", MICCAI 2025

Tracklet (as in both papers): consecutive GT frames of one polyp whose boxes overlap with
IoU >= 0.1 between consecutive frames.
Fragmentation rate FR = |clusters| / |polyps|, computed per video and macro-averaged over
videos (lower is better, 1 = every polyp counted once).

How a tracking run becomes clusters: a polyp's GT tracklet is *linked* to the polyp's track
when the prediction overlaps the GT box (IoU >= LINK_IOU) on at least LINK_FRAC of the
tracklet's evaluated frames. All linked tracklets form one cluster; every unlinked tracklet
is its own cluster (it would be counted as a new polyp).
False association: another polyp's tracklet inside the window linked to this track.
FPR = false associations / all candidate (other-polyp) tracklets.

python -m polyp.counting_fr --realcolon results/realcolon --out results
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

from polyp.realcolon_sam2 import box_iou

LINK_IOU, LINK_FRAC = 0.1, 0.5
ORACLE = {'baseline', 'reprompt', 'reprompt_sharp', 'reprompt_samurai'}
PAPERS = [  # reported numbers (test split / LOOCV), GT tracklets as input in both papers
    ('TPC (ISBI 2025) - no re-identification', 56.33, None, '9 test videos'),
    ('TPC (ISBI 2025) - Intrator et al. SFE', 24.60, 0.1276, '9 test videos'),
    ('TPC (ISBI 2025) - ours (MVE + AP)', 6.30, 0.0431, '9 test videos'),
    ('TASC (MICCAI 2025) - no clustering', 20.74, 0.0, 'LOOCV, 19 videos'),
    ('TASC (MICCAI 2025) - TPC', 5.10, 0.0249, 'LOOCV, 19 videos'),
    ('TASC (MICCAI 2025) - ours', 2.32, 0.0225, 'LOOCV, 19 videos'),
]


def tracklets(g):
    """GT rows of one polyp -> list of (start, end, {frame: box})"""
    g = g.sort_values('frame')
    out, cur, prev = [], None, None
    for r in g.itertuples():
        b = [r.x1, r.y1, r.x2, r.y2]
        if cur is not None and r.frame == prev[0] + 1 and box_iou(b, prev[1]) >= 0.1:
            cur[r.frame] = b
        else:
            if cur:
                out.append(cur)
            cur = {r.frame: b}
        prev = (r.frame, b)
    if cur:
        out.append(cur)
    return [(min(t), max(t), t) for t in out]


def linked(tr, pred, sampled):
    s, e, boxes = tr
    fs = [f for f in sampled if s <= f <= e]
    if not fs:                                   # shorter than the sampling stride: nearest evaluated frame
        near = min(sampled, key=lambda f: abs(f - s)) if sampled else None
        if near is None or abs(near - s) > 2:
            return False
        return box_iou(pred.get(near), boxes[s]) >= LINK_IOU
    hits = [box_iou(pred.get(f), boxes[f]) >= LINK_IOU for f in fs if f in boxes]
    return bool(hits) and np.mean(hits) >= LINK_FRAC


def video_fr(vdir, cond):
    gt = pd.read_csv(os.path.join(vdir, 'gt.csv'))
    trk = {u: tracklets(g) for u, g in gt.groupby('unique_id')}
    clusters, n_polyps, fa, cand, noreid = 0, 0, 0, 0, 0
    for uid, trs in trk.items():
        p = os.path.join(vdir, f'{uid}_{cond}.csv')
        if not os.path.exists(p):
            return None
        df = pd.read_csv(p)
        pred = {int(r.frame): (json.loads(r.pred_box) if isinstance(r.pred_box, str) else None) for r in df.itertuples()}
        sampled = sorted(pred)
        lk = [linked(t, pred, sampled) for t in trs]
        clusters += (1 if any(lk) else 0) + sum(not x for x in lk)
        n_polyps += 1
        noreid += len(trs)
        lo, hi = sampled[0], sampled[-1]
        for other, otrs in trk.items():
            if other == uid:
                continue
            for t in otrs:
                if t[0] <= hi and t[1] >= lo:
                    cand += 1
                    fa += linked(t, pred, sampled)
    return {'FR': clusters / n_polyps, 'noReID': noreid / n_polyps, 'fa': fa, 'cand': cand, 'polyps': n_polyps}


def main(a):
    vdirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.realcolon, '*', 'gt.csv')))
    conds = sorted({os.path.basename(p).split('_', 2)[2][:-4] for v in vdirs for p in glob.glob(os.path.join(v, '*_*_*.csv'))
                    if not p.endswith(('_sharp.csv',))})
    rows, per_video = [], []
    for cond in conds:
        rs = {os.path.basename(v): video_fr(v, cond) for v in vdirs}
        rs = {k: r for k, r in rs.items() if r}
        if len(rs) < len(vdirs):
            continue
        fa, cand = sum(r['fa'] for r in rs.values()), sum(r['cand'] for r in rs.values())
        rows.append({'method': f'ours: {cond}', 'GT prompts': cond in ORACLE, 'FR': np.mean([r['FR'] for r in rs.values()]),
                     'FR std': np.std([r['FR'] for r in rs.values()]), 'FPR': fa / cand if cand else np.nan,
                     'protocol': f'{len(rs)} test videos ({", ".join(rs)})'})
        for k, r in rs.items():
            per_video.append({'cond': cond, 'video': k, 'polyps': r['polyps'], 'FR': r['FR'], 'no-ReID FR': r['noReID']})
    if per_video:
        nr = pd.DataFrame(per_video).drop_duplicates('video')
        rows.insert(0, {'method': 'ours: no re-identification (GT tracklets)', 'GT prompts': True, 'FR': nr['no-ReID FR'].mean(),
                        'FR std': nr['no-ReID FR'].std(ddof=0), 'FPR': 0.0, 'protocol': f'{len(nr)} test videos'})
    paper = pd.DataFrame([{'method': m, 'GT prompts': True, 'FR': fr, 'FR std': np.nan, 'FPR': fpr, 'protocol': pr}
                          for m, fr, fpr, pr in PAPERS])
    t = pd.concat([pd.DataFrame(rows), paper], ignore_index=True)
    t['FR reduction vs no-ReID'] = np.nan
    if rows:
        t.loc[t.method.str.startswith('ours'), 'FR reduction vs no-ReID'] = rows[0]['FR'] / t.loc[t.method.str.startswith('ours'), 'FR']
    t.loc[t.method.str.startswith('TPC'), 'FR reduction vs no-ReID'] = 56.33 / t.loc[t.method.str.startswith('TPC'), 'FR']
    t.loc[t.method.str.startswith('TASC'), 'FR reduction vs no-ReID'] = 20.74 / t.loc[t.method.str.startswith('TASC'), 'FR']
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'table8_counting_fr.md'), 'w', encoding='utf-8') as f:
        f.write('## Fragmentation rate (FR, lower is better) vs. REAL-Colon polyp counting papers\n\n')
        f.write(t.to_markdown(index=False, floatfmt='.3f') + '\n\n')
        f.write('Paper numbers are copied from the papers (GT tracklets as input, different test videos); '
                'compare the reduction column rather than raw FR.\n\n## Per video\n\n')
        f.write(pd.DataFrame(per_video).to_markdown(index=False, floatfmt='.3f') + '\n')
    print(t.to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--realcolon', default='results/realcolon')
    ap.add_argument('--out', default='results')
    main(ap.parse_args())
