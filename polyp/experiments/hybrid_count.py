"""Polyp counting = SAM2 short-gap linking + appearance re-identification.

Same input as the counting papers (TPC, ISBI 2025; TASC, MICCAI 2025): the ground-truth
tracklets of a video (consecutive GT frames of one polyp with IoU >= 0.1). The task is to
group tracklets that belong to the same polyp.

  1. SAM2 links    : from the last box of every tracklet, SAM2 propagates HORIZON frames
                     forward; a later tracklet (of any polyp) that the propagated mask covers
                     (IoU >= 0.1 on >= half of its frames inside the horizon) is linked.
                     Linked tracklets are merged first (union-find).
  2. Re-ID         : ResNet-50 embedding trained with a supervised contrastive loss on polyp
                     crops from the detector's training videos (disjoint from val/test).
                     Tracklet embedding = mean of up to EMB_FRAMES crop embeddings.
  3. Clustering    : similarity S = a * cos(emb) + (1 - a) * exp(-|dt| / tau) between groups
                     (average over members), agglomerative merging while S > threshold.
                     a, tau, threshold are chosen on the validation video so that the pairwise
                     FPR is closest to 0.05 (as in the papers), then fixed for the test videos.

Metrics: FR = sum over polyps of #clusters containing that polyp / #polyps (macro-averaged over
videos); FPR = merged pairs of tracklets from different polyps / all such pairs.

python -m polyp.experiments.hybrid_count reid  --out results/count --det_data /content/det_data
python -m polyp.experiments.hybrid_count links --out results/count --ckpt ... --cfg ...
python -m polyp.experiments.hybrid_count eval  --out results/count
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

from polyp import realcolon_sam2 as R
from polyp.counting_fr import tracklets
from polyp.experiments import detector as D

VAL_VIDEO = '001-013'
HORIZON, CROP, EMB_FRAMES = 90, 128, 8
TARGET_FPR = 0.05


# ---------------------------------------------------------------- re-id training data / model
def build_crops(det_data, cache, out_npz, per_polyp=300, seed=0):
    """Crops of every training polyp from the detector training images (already resized to 640)."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    files = R.figshare_files()
    xs, ys, names = [], [], {}
    for v in D.TRAIN:
        gt, (w0, _) = R.parse_annotations(R.download(f'{v}_annotations.tar.gz', cache, files))
        imgs = {int(os.path.basename(p)[len(v) + 1:-4]): p for p in glob.glob(f'{det_data}/images/train/{v}_*.jpg')}
        for uid, g in gt.groupby('unique_id'):
            g = g[g.frame.isin(imgs)]
            if len(g) < 4:
                continue
            g = g.iloc[rng.permutation(len(g))[:per_polyp]]
            lab = names.setdefault(uid, len(names))
            for r in g.itertuples():
                im = Image.open(imgs[r.frame])
                s = im.size[0] / w0
                xs.append(np.asarray(crop(im, [r.x1 * s, r.y1 * s, r.x2 * s, r.y2 * s])))
                ys.append(lab)
    np.savez_compressed(out_npz, x=np.stack(xs), y=np.array(ys), names=np.array(list(names)))
    print(f'[reid] {len(xs)} crops, {len(names)} polyps', flush=True)


def crop(im, b, pad=0.25):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    c = im.crop((max(0, x1 - pad * w), max(0, y1 - pad * h), min(im.size[0], x2 + pad * w), min(im.size[1], y2 + pad * h)))
    return c.convert('RGB').resize((CROP, CROP))


def reid_model():
    import torch.nn as nn
    import torchvision
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Linear(512, 128))
    return m


def supcon(z, y, t=0.1):
    import torch
    z = torch.nn.functional.normalize(z, dim=1)
    s = z @ z.T / t
    eye = torch.eye(len(y), device=z.device, dtype=torch.bool)
    s = s.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None]) & ~eye
    logp = s - torch.logsumexp(s, dim=1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()


def train_reid(npz, out_pt, steps=3000, p=8, k=8, lr=1e-4):
    import torch
    import torchvision.transforms.v2 as T
    d = np.load(npz)
    x, y = torch.tensor(d['x']).permute(0, 3, 1, 2), torch.tensor(d['y'])
    by = {int(c): torch.where(y == c)[0] for c in y.unique()}
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = reid_model().to(dev)
    aug = T.Compose([T.RandomResizedCrop(CROP, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                     T.ColorJitter(0.3, 0.3, 0.2, 0.03), T.ToDtype(torch.float32, scale=True),
                     T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(0)
    from polyp.amp import amp_dtype
    for it in range(steps):
        cls = list(by)
        pick = [cls[i] for i in torch.randperm(len(cls), generator=g)[:p]]
        idx = torch.cat([by[c][torch.randint(len(by[c]), (k,), generator=g)] for c in pick])
        xb = torch.stack([aug(x[i]) for i in idx]).to(dev)
        with torch.autocast('cuda', dtype=amp_dtype(), enabled=dev == 'cuda'):
            z = m(xb).float()
        loss = supcon(z, y[idx].to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 200 == 0:
            print(f'[reid] step {it} loss {loss.item():.3f}', flush=True)
    torch.save(m.state_dict(), out_pt)


# ---------------------------------------------------------------- tracklets of a video
def video_tracklets(out_dir):
    gt = pd.read_csv(os.path.join(out_dir, 'gt.csv'))
    rows = []
    for uid, g in gt.groupby('unique_id'):
        for s, e, boxes in tracklets(g):
            rows.append({'uid': uid, 'start': s, 'end': e, 'boxes': boxes})
    rows.sort(key=lambda r: r['start'])
    return rows


def available(frame_dir, video):
    return sorted(int(os.path.basename(p)[len(video) + 1:-4]) for p in glob.glob(f'{frame_dir}/{video}_*.jpg'))


# ---------------------------------------------------------------- step 1: SAM2 links
def sam2_links(predictor, video, frame_dir, trs, work, horizon=HORIZON, use_cuda=True):
    import torch
    av = available(frame_dir, video)
    avs = set(av)
    links = []
    for i, t in enumerate(trs):
        src = [f for f in t['boxes'] if f in avs]
        if not src:
            continue
        f0 = max(src)
        frames = [f for f in av if f0 <= f <= t['end'] + horizon]
        if len(frames) < 2:
            continue
        d = R.link_chunk(frame_dir, video, frames, work)
        pred = {}
        with torch.inference_mode(), R.autocast(use_cuda):
            st = predictor.init_state(video_path=d, offload_video_to_cpu=True)
            predictor.add_new_points_or_box(st, frame_idx=0, obj_id=1, box=np.array(t['boxes'][f0], np.float32))
            for fi, _, logits in predictor.propagate_in_video(st):
                m, _ = R.logits_to_pred(logits)
                pred[frames[fi]] = R.mask_box(m)
            predictor.reset_state(st)
            del st
        for j in range(i + 1, len(trs)):
            u = trs[j]
            if u['start'] <= t['end'] or u['start'] > t['end'] + horizon:
                continue
            fs = [f for f in u['boxes'] if f in pred]
            if fs and np.mean([R.box_iou(pred[f], u['boxes'][f]) >= 0.1 for f in fs]) >= 0.5:
                links.append((i, j))
        if use_cuda:
            torch.cuda.empty_cache()
    return links


# ---------------------------------------------------------------- step 2: embeddings
def embed_tracklets(model, video, frame_dir, trs, dev):
    import torch
    from PIL import Image
    norm = (torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None])
    avs = set(available(frame_dir, video))
    emb = np.full((len(trs), 128), np.nan, np.float32)
    model.eval()
    for i, t in enumerate(trs):
        fs = [f for f in sorted(t['boxes']) if f in avs]
        if not fs:
            continue
        fs = [fs[k] for k in np.linspace(0, len(fs) - 1, min(EMB_FRAMES, len(fs))).round().astype(int)]
        xb = torch.stack([(torch.tensor(np.asarray(crop(Image.open(f'{frame_dir}/{video}_{f}.jpg'), t['boxes'][f])))
                           .permute(2, 0, 1).float() / 255 - norm[0]) / norm[1] for f in fs]).to(dev)
        with torch.no_grad():
            z = torch.nn.functional.normalize(model(xb).float(), dim=1).mean(0)
        emb[i] = torch.nn.functional.normalize(z, dim=0).cpu().numpy()
    return emb


# ---------------------------------------------------------------- step 3: clustering + metrics
def preclusters(trs, links, use_links=True):
    parent = list(range(len(trs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    if use_links:
        for i, j in links:
            parent[find(i)] = find(j)
    root = [find(i) for i in range(len(trs))]
    ids = {r: k for k, r in enumerate(dict.fromkeys(root))}
    return np.array([ids[r] for r in root])


def similarity(trs, emb, a, tau_min, fps=30):
    mid = np.array([(t['start'] + t['end']) / 2 for t in trs]) / fps / 60
    has = ~np.isnan(emb).any(1)
    e = np.nan_to_num(emb)
    V = np.where(has[:, None] & has[None], e @ e.T, 0.0)
    return a * V + (1 - a) * np.exp(-np.abs(mid[:, None] - mid[None]) / tau_min)


def cluster_tree(trs, emb, links, a, tau_min, use_links=True):
    """Average-linkage tree over SAM2-linked groups (group similarity = mean member similarity)."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform
    pre = preclusters(trs, links, use_links)
    G = pre.max() + 1
    if G < 2:
        return pre, None
    S = similarity(trs, emb, a, tau_min)
    onehot = np.eye(G)[pre]                                   # n x G
    tot = onehot.T @ S @ onehot
    cnt = onehot.sum(0)
    M = tot / np.outer(cnt, cnt)
    Dm = np.clip(1 - M, 0, None)
    np.fill_diagonal(Dm, 0)
    return pre, linkage(squareform((Dm + Dm.T) / 2, checks=False), method='average')


def labels_at(pre, Z, thr):
    from scipy.cluster.hierarchy import fcluster
    if Z is None:
        return pre
    g = fcluster(Z, t=1 - thr, criterion='distance')
    return g[pre]


def fr_fpr(trs, lab):
    uids = np.array([t['uid'] for t in trs])
    lab = np.asarray(lab)
    fr = np.mean([len(set(lab[uids == p])) for p in set(uids)])
    iu = np.triu_indices(len(trs), 1)
    neg = uids[iu[0]] != uids[iu[1]]
    merged = lab[iu[0]] == lab[iu[1]]
    return fr, (float((neg & merged).sum() / neg.sum()) if neg.any() else 0.0)


# ---------------------------------------------------------------- commands
def cmd_reid(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/count')
    ap.add_argument('--det_data', default='/content/det_data')
    ap.add_argument('--cache', default='/content/realcolon')
    ap.add_argument('--steps', type=int, default=3000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    npz, pt = os.path.join(a.out, 'reid_crops.npz'), os.path.join(a.out, 'reid_resnet50.pt')
    if os.path.exists(pt):
        print('[reid] already trained', pt)
        return
    if not os.path.exists(npz):
        if not os.path.isdir(f'{a.det_data}/images/train'):
            D.build_split(D.TRAIN, 'train', a.det_data, a.cache, R.figshare_files())
        build_crops(a.det_data, a.cache, npz)
    train_reid(npz, pt, steps=a.steps)


def cmd_links(argv):
    ap = R.base_args()
    ap.set_defaults(out='results/count', videos=[VAL_VIDEO] + R.TEST_VIDEOS)
    a = ap.parse_args(argv)
    import torch
    os.makedirs(a.cache, exist_ok=True)
    files = R.figshare_files()
    pred = R.build_predictor(a.ckpt, a.cfg)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    reid = reid_model()
    reid.load_state_dict(torch.load(os.path.join(a.out, 'reid_resnet50.pt'), map_location='cpu'))
    reid.to(dev)
    for v in a.videos:
        out_dir, gt, pl = R.load_video(v, a, files)
        lp, ep = os.path.join(out_dir, 'sam2_links.json'), os.path.join(out_dir, 'reid_emb.npy')
        if os.path.exists(lp) and os.path.exists(ep):
            print(v, 'done', flush=True)
            continue
        frame_dir = R.ensure_frames(v, a, files, pl)
        trs = video_tracklets(out_dir)
        if not os.path.exists(lp):
            json.dump(sam2_links(pred, v, frame_dir, trs, a.cache), open(lp, 'w'))
        np.save(ep, embed_tracklets(reid, v, frame_dir, trs, dev))
        print(f'{v}: {len(trs)} tracklets, {len(json.load(open(lp)))} SAM2 links', flush=True)


def load_eval(out, v):
    d = os.path.join(out, v)
    trs = video_tracklets(d)
    links = [tuple(x) for x in json.load(open(os.path.join(d, 'sam2_links.json')))]
    return trs, links, np.load(os.path.join(d, 'reid_emb.npy'))


def cmd_eval(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/count')
    ap.add_argument('--tables', default='results')
    a = ap.parse_args(argv)
    data = {v: load_eval(a.out, v) for v in [VAL_VIDEO] + R.TEST_VIDEOS}
    rows = []
    for name, ul, ur in [('SAM2 links only', True, False), ('re-ID only', False, True), ('SAM2 links + re-ID (hybrid)', True, True)]:
        if not ur:
            te = [(v, *fr_fpr(data[v][0], preclusters(data[v][0], data[v][1]))) for v in R.TEST_VIDEOS]
            best = None
        else:
            cands = []
            trs, links, emb = data[VAL_VIDEO]
            for al in (0.25, 0.5, 0.75, 1.0):
                for tau in (1, 3, 10):
                    pre, Z = cluster_tree(trs, emb, links, al, tau, ul)
                    for thr in np.linspace(0.0, 0.99, 100):
                        fr, fpr = fr_fpr(trs, labels_at(pre, Z, thr))
                        cands.append((abs(fpr - TARGET_FPR), fr, al, tau, round(float(thr), 3)))
            key = min((c[0], c[1]) for c in cands)                 # closest to the target FPR, then lowest FR
            tied = [c for c in cands if (c[0], c[1]) == key]
            al, tau = max(((c[2], c[3]) for c in tied), key=[(c[2], c[3]) for c in tied].count)
            thr = float(np.median([c[4] for c in tied if (c[2], c[3]) == (al, tau)]))   # middle of the tied range
            best = (al, tau, round(thr, 3))
            te = []
            for v in R.TEST_VIDEOS:
                trs, links, emb = data[v]
                pre, Z = cluster_tree(trs, emb, links, al, tau, ul)
                te.append((v, *fr_fpr(trs, labels_at(pre, Z, thr))))
        rows.append({'method': name, 'FR': np.mean([r[1] for r in te]), 'FR std': np.std([r[1] for r in te]),
                     'FPR': np.mean([r[2] for r in te]), 'alpha, tau(min), thr (from val)': best,
                     **{f'FR {r[0]}': r[1] for r in te}})
    nr = [len(data[v][0]) / len({t['uid'] for t in data[v][0]}) for v in R.TEST_VIDEOS]
    rows.insert(0, {'method': 'no re-identification', 'FR': np.mean(nr), 'FR std': np.std(nr), 'FPR': 0.0})
    t = pd.DataFrame(rows)
    t['reduction vs no-ReID'] = t.FR.iloc[0] / t.FR
    os.makedirs(a.tables, exist_ok=True)
    with open(os.path.join(a.tables, 'table9_hybrid_count.md'), 'w', encoding='utf-8') as f:
        f.write('## Polyp counting on GT tracklets: SAM2 short-gap links + re-ID (test videos '
                + ', '.join(R.TEST_VIDEOS) + f'; parameters tuned on {VAL_VIDEO} for FPR = {TARGET_FPR})\n\n')
        f.write(t.to_markdown(index=False, floatfmt='.3f') + '\n\nReference (papers, different test videos): '
                'TPC 56.33 -> 6.30 (8.9x), TASC 20.74 -> 2.32 (8.9x).\n')
    print(t.to_string())


if __name__ == '__main__':
    {'reid': cmd_reid, 'links': cmd_links, 'eval': cmd_eval}[sys.argv[1]](sys.argv[2:])
