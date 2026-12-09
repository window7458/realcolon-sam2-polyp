"""결과 → 표 (Markdown) · 그림 (PNG).

python -m polyp.analyze --realcolon results/realcolon --phases <phase_annotations 폴더> --out results
REAL-Colon
  table1  용종별 · 조건별 추적 성능: 보이는 프레임 중 IoU≥0.5 · ≥0.1 비율, 평균 IoU, 놓친 뒤 다시 찾은 비율, 안 보일 때 헛예측 비율
  table2  신뢰도로 실패를 알아챌 수 있나: 신뢰도-IoU 순위상관, 실패(IoU<0.1) 탐지 AUROC
  table3  해부학 구간(phase) 순도: 용종이 나타나는 프레임이 한 구간에 몰려 있나 (phase 주석이 있을 때)
  table4  구간 거르기: 틀린 예측 중 그 용종의 구간이 아닌 곳에서 나온 것(=걸러낼 수 있는 것) 비율
  table6  흐림별 성능: 선명도 4분위(용종마다)별 IoU≥0.5 비율 — 흔들림 · 흐림 대책(reprompt_sharp · reprompt_samurai)이 어디서 도움이 되나
  table7  처음 찾기 · 헛예측 · 오라클(reprompt) 대비 (검출기 조건)
  table8  counting 논문 지표(fragmentation rate) — polyp/counting_fr.py
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

CONDS = ('baseline', 'reprompt', 'reprompt_sharp', 'reprompt_samurai', 'det_only', 'det_reprompt', 'det_reprompt_conf')
ORACLE = ('baseline', 'reprompt', 'reprompt_sharp', 'reprompt_samurai')   # 정답 상자로 프롬프트 (det_* 는 정답 안 씀)
FPS = 30
COLORS = {'baseline': '#9aa5b8', 'reprompt': '#2f6fed', 'reprompt_sharp': '#1aa37a', 'reprompt_samurai': '#e07b2a',
          'det_only': '#c9c9c9', 'det_reprompt': '#8e44ad', 'det_reprompt_conf': '#d6336c'}


def auroc(score, label):
    """label 1 = 실패. score 가 클수록 실패라고 볼 때 AUROC (동점 평균 순위)."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    pos, neg = label.sum(), len(label) - label.sum()
    if pos == 0 or neg == 0:
        return np.nan
    r = pd.Series(score).rank().values
    return (r[label == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)


def load_realcolon(root):
    recs = []
    for meta in sorted(glob.glob(os.path.join(root, '*', 'meta.json'))):
        m = json.load(open(meta)); vdir = os.path.dirname(meta)
        for uid, info in m['polyps'].items():
            for cond in CONDS:
                p = os.path.join(vdir, f'{uid}_{cond}.csv')
                if os.path.exists(p):
                    df = pd.read_csv(p)
                    df['video'], df['uid'], df['cond'] = m['video'], uid, cond
                    df['pred'] = df.pred_box.apply(lambda s: s not in ('null', None) and not (isinstance(s, float)))
                    if 'prompt' not in df:
                        pf = set(info['reprompt_frames'][:1] if cond == 'baseline' else info['reprompt_frames'])
                        df['prompt'] = df.frame.isin(pf)
                    sp = os.path.join(vdir, f'{uid}_sharp.csv')
                    if 'sharp' not in df and os.path.exists(sp):               # 예전 조건 CSV 에는 선명도 열이 없음 → 따로 잰 파일에서
                        df = df.merge(pd.read_csv(sp), on='frame', how='left')
                    recs.append((m, uid, info, cond, df))
    return recs


def reacquire_rate(df):
    """GT 가 다시 나타난 구간(앞이 안 보임 → 보임) 중 그 구간 안에서 한 번이라도 IoU≥0.5 로 잡은 비율.
    프롬프트를 준 프레임 자체는 성공으로 안 센다 (11/30: 정답 상자를 준 프레임이 성공으로 세어져 부풀던 것)"""
    vis = df.gt_visible.values; ok = (df.iou.fillna(0).values >= .5) & ~df.prompt.fillna(False).astype(bool).values
    segs, cur = [], None
    for i, v in enumerate(vis):
        if v and (i == 0 or not vis[i - 1]):
            cur = [i]
        if v and cur is not None and i != cur[0]:
            cur.append(i)
        if (not v or i == len(vis) - 1) and cur is not None:
            segs.append(cur); cur = None
    segs = segs[1:]                                    # 첫 등장(프롬프트를 준 곳)은 뺀다
    return (np.mean([ok[s].any() for s in segs]) if segs else np.nan), len(segs)


def realcolon_tables(recs, phases_dir, out):
    rows, conf_rows = [], []
    for m, uid, info, cond, df in recs:
        vis, inv = df[df.gt_visible], df[~df.gt_visible]
        rr, nseg = reacquire_rate(df)
        rows.append({'video': m['video'], 'polyp': uid, 'cond': cond, 'frames': len(df), 'visible': len(vis),
                     'GT tracklets': info['tracklets'], 'reappear(>1s)': info['reappear'],
                     'success@0.5': (vis.iou >= .5).mean(), 'success@0.1': (vis.iou >= .1).mean(), 'mean IoU': vis.iou.mean(),
                     're-found': rr, 'false-pos (absent)': inv.pred.mean() if len(inv) else np.nan})
        fail = (df.gt_visible & (df.iou.fillna(0) < .1)) | (~df.gt_visible & df.pred)
        pp = df[df.pred]
        conf_rows.append({'video': m['video'], 'polyp': uid, 'cond': cond,
                          'spearman(conf, IoU) visible': vis[vis.pred][['conf', 'iou']].corr('spearman').iloc[0, 1] if vis.pred.sum() > 2 else np.nan,
                          'AUROC(1-conf → fail)': auroc(1 - pp.conf, fail[df.pred]),
                          'conf fail': pp.conf[fail[df.pred]].mean(), 'conf ok': pp.conf[~fail[df.pred]].mean(),
                          'n fail': int(fail[df.pred].sum()), 'n ok': int((~fail[df.pred]).sum())})
    t1 = pd.DataFrame(rows)
    allv = pd.concat([d for *_, d in recs])
    summ = []
    for cond, g in allv.groupby('cond'):
        vis = g[g.gt_visible]
        summ.append({'cond': cond, 'polyps': g.uid.nunique(), 'frames': len(g), 'visible': len(vis),
                     'success@0.5': (vis.iou >= .5).mean(), 'success@0.1': (vis.iou >= .1).mean(), 'mean IoU': vis.iou.mean(),
                     'false-pos (absent)': g[~g.gt_visible].pred.mean(),
                     're-found': t1[t1.cond == cond]['re-found'].mean()})
    t1s = pd.DataFrame(summ)
    t2 = pd.DataFrame(conf_rows)
    with open(os.path.join(out, 'table1_tracking.md'), 'w', encoding='utf-8') as f:
        f.write('## 전체 (프레임 합산)\n\n' + t1s.to_markdown(index=False, floatfmt='.3f') + '\n\n## 용종별\n\n' + t1.to_markdown(index=False, floatfmt='.3f') + '\n')
    pooled = []
    for cond, g in allv.groupby('cond'):
        fail = (g.gt_visible & (g.iou.fillna(0) < .1)) | (~g.gt_visible & g.pred)
        pp = g[g.pred]; fv = fail[g.pred]
        pooled.append({'cond': cond, 'AUROC(1-conf → fail)': auroc(1 - pp.conf, fv), 'conf fail': pp.conf[fv].mean(),
                       'conf ok': pp.conf[~fv].mean(), 'n fail': int(fv.sum()), 'n ok': int((~fv).sum())})
    with open(os.path.join(out, 'table2_confidence.md'), 'w', encoding='utf-8') as f:
        f.write('## 전체\n\n' + pd.DataFrame(pooled).to_markdown(index=False, floatfmt='.3f') + '\n\n## 용종별\n\n' + t2.to_markdown(index=False, floatfmt='.3f') + '\n')

    # 구간(phase)
    if phases_dir and os.path.isdir(phases_dir):
        t3, t4 = [], []
        for m, uid, info, cond, df in recs:
            pf = os.path.join(phases_dir, f'{m["video"]}.csv')
            if not os.path.exists(pf):
                continue
            ph = pd.read_csv(pf)
            ph['frame'] = ph.frame_filename.str.extract(r'_(\d+)\.jpg')[0].astype(int)
            phase = dict(zip(ph.frame, ph.GT))
            df = df.assign(phase=df.frame.map(phase))
            vp = df[df.gt_visible].phase.value_counts()
            dom = vp.index[0] if len(vp) else None
            if cond == 'baseline':
                t3.append({'video': m['video'], 'polyp': uid, 'dominant phase': dom, 'purity': vp.iloc[0] / vp.sum() if len(vp) else np.nan,
                           'n phases': len(vp)})
            wrong = df[df.pred & ((~df.gt_visible) | (df.iou.fillna(0) < .1))]
            right = df[df.gt_visible & (df.iou.fillna(0) >= .1)]
            t4.append({'video': m['video'], 'polyp': uid, 'cond': cond, 'phase': dom, 'wrong preds': len(wrong),
                       'filterable (other phase)': int((wrong.phase != dom).sum()),
                       'filterable %': (wrong.phase != dom).mean() if len(wrong) else np.nan,
                       'correct lost by filter': int((right.phase != dom).sum())})
        with open(os.path.join(out, 'table3_phase_purity.md'), 'w', encoding='utf-8') as f:
            f.write(pd.DataFrame(t3).to_markdown(index=False, floatfmt='.3f') + '\n')
        with open(os.path.join(out, 'table4_phase_filter.md'), 'w', encoding='utf-8') as f:
            f.write(pd.DataFrame(t4).to_markdown(index=False, floatfmt='.3f') + '\n')
    # 흐림별 (선명도 열이 있을 때): 용종마다 선명도 4분위 → 조건별 IoU≥0.5 비율
    if 'sharp' in allv and allv.sharp.notna().any():
        v = allv[allv.gt_visible & allv.sharp.notna()].copy()
        v['blur q'] = v.groupby('uid').sharp.transform(lambda s: pd.qcut(s.rank(method='first'), 4, labels=['Q1 가장 흐림', 'Q2', 'Q3', 'Q4 가장 선명']))
        t6 = v.pivot_table(index='blur q', columns='cond', values='iou', aggfunc=lambda s: (s >= .5).mean(), observed=False)
        t6 = t6[[c for c in CONDS if c in t6]]
        with open(os.path.join(out, 'table6_blur.md'), 'w', encoding='utf-8') as f:
            f.write('## 선명도 4분위별 IoU≥0.5 비율 (보이는 프레임, 용종마다 나눔)\n\n' + t6.to_markdown(floatfmt='.3f') + '\n')
    # 처음 찾기 · 헛검출 (정답 없이 쓰려면 중요): 용종마다 처음 IoU≥0.5 까지 걸린 시간(용종이 처음 보인 때부터), 찾은 용종 비율,
    # 용종이 안 보일 때 예측이 있는 시간 = 1분당 헛검출 초
    t7 = []
    for cond in [c for c in CONDS if (allv.cond == c).any()]:
        lat, found = [], []
        for (m, uid, info, c, df) in recs:
            if c != cond:
                continue
            f0 = df.frame[df.gt_visible].min()
            hit = df[(df.iou.fillna(0) >= .5)]
            found.append(len(hit) > 0)
            if len(hit):
                lat.append((hit.frame.min() - f0) / FPS)
        g = allv[allv.cond == cond]; inv = g[~g.gt_visible]
        t7.append({'cond': cond, '정답 상자 씀': cond in ORACLE, '찾은 용종': f'{sum(found)}/{len(found)}',
                   '처음 찾기까지 중앙값 (s)': np.median(lat) if lat else np.nan, '평균 (s)': np.mean(lat) if lat else np.nan,
                   'success@0.5': (g[g.gt_visible].iou >= .5).mean(),
                   '헛예측 (안 보일 때 예측 있는 비율)': inv.pred.mean() if len(inv) else np.nan})
    t7 = pd.DataFrame(t7)
    if 'reprompt' in set(t7.cond):
        t7['오라클 대비'] = t7['success@0.5'] / float(t7.loc[t7.cond == 'reprompt', 'success@0.5'].iloc[0])
    with open(os.path.join(out, 'table7_detection.md'), 'w', encoding='utf-8') as f:
        f.write('## 처음 찾기 · 헛예측 · 오라클(reprompt) 대비\n\n' + t7.to_markdown(index=False, floatfmt='.3f') + '\n')
    return t1, t1s, allv


def realcolon_figs(recs, t1, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 그림 1: 용종별 성공률 (baseline vs reprompt)
    piv = t1.pivot_table(index='polyp', columns='cond', values='success@0.5')
    piv = piv[[c for c in CONDS if c in piv]]
    ax = piv.plot.bar(figsize=(14, 4), color=[COLORS[c] for c in piv.columns], width=.85)
    ax.set_ylabel('IoU≥0.5 비율 (보이는 프레임)'); ax.set_title('SAM2 용종 추적: 조건별 용종마다 성공률')
    ax.set_ylim(0, 1); plt.tight_layout(); plt.savefig(os.path.join(out, 'fig1_success_per_polyp.png'), dpi=150); plt.close()
    # 그림 2: 가장 긴 용종 타임라인
    longest = max({r[1]: r[4] for r in recs}.items(), key=lambda kv: len(kv[1]))[0]
    cs = [c for c in CONDS if any(u == longest and c2 == c for _, u, _, c2, _ in recs)]
    fig, axs = plt.subplots(len(cs), 1, figsize=(14, 2 * len(cs)), sharex=True, squeeze=False); axs = axs[:, 0]
    for ax, cond in zip(axs, cs):
        df = next((d for m, u, i, c, d in recs if u == longest and c == cond), None)
        if df is None: continue
        ax.fill_between(df.frame, 0, df.gt_visible.astype(float), color='#ffd27a', alpha=.6, step='mid', label='용종 보임 (GT)')
        ax.plot(df.frame, df.iou.fillna(0), lw=.6, color='#2f6fed', label='IoU')
        ax.set_ylabel(cond); ax.set_ylim(0, 1.05)
    axs[0].legend(loc='upper right', fontsize=8); axs[1].set_xlabel(f'{longest} 프레임')
    plt.tight_layout(); plt.savefig(os.path.join(out, 'fig2_timeline.png'), dpi=150); plt.close()
    # 그림 3: 신뢰도 vs IoU
    allv = pd.concat([d for *_, d in recs]); v = allv[allv.gt_visible & allv.pred]
    cs = [c for c in CONDS if (v.cond == c).any()]
    fig, axs = plt.subplots(1, len(cs), figsize=(5 * len(cs), 4), sharey=True, squeeze=False); axs = axs[0]
    for ax, cond in zip(axs, cs):
        g = v[v.cond == cond].sample(min(5000, (v.cond == cond).sum()), random_state=0) if (v.cond == cond).any() else v.iloc[:0]
        ax.scatter(g.conf, g.iou, s=2, alpha=.3); ax.set_title(cond); ax.set_xlabel('SAM2 신뢰도 (마스크 평균 확률)')
    axs[0].set_ylabel('IoU'); plt.tight_layout(); plt.savefig(os.path.join(out, 'fig3_conf_vs_iou.png'), dpi=150); plt.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--realcolon', default='results/realcolon')
    ap.add_argument('--phases', default=None); ap.add_argument('--out', default='results')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    try:
        import matplotlib.font_manager as fm, matplotlib
        for f in fm.findSystemFonts():
            if 'Nanum' in f or 'Malgun' in f:
                fm.fontManager.addfont(f); matplotlib.rcParams['font.family'] = fm.FontProperties(fname=f).get_name(); break
    except Exception:
        pass
    recs = load_realcolon(a.realcolon)
    if recs:
        t1, t1s, _ = realcolon_tables(recs, a.phases, a.out)
        realcolon_figs(recs, t1, a.out)
        print(t1s.to_string())
    from polyp import counting_fr
    counting_fr.main(argparse.Namespace(realcolon=a.realcolon, out=a.out))
