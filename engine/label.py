import numpy as np
from shapely.geometry import Polygon, box
from shapely import affinity
from shapely.prepared import prep
H, GAP, CLR = 19.0, 3.0, 4.0
def text_strokes(G, t, h):
    out = []; x = 0
    for ch in t:
        g = G[ch]
        for s in g['strokes']: out.append(s * h + [x, 0])
        x += g['w'] * h + GAP
    return out, x - GAP
def material(p):
    outer = None; holes = []
    for L in p['loops']:
        if L['outer']: outer = Polygon(L['pts'])
        else: holes.append(Polygon(L['pts']))
    m = outer
    for h in holes: m = m.difference(h)
    return m
def place(p, G, text, clr=CLR, ks=(1, .75, .55, .4)):
    m = material(p).buffer(-clr)
    c = material(p).centroid
    for k in ks:
        h = H * k; st, w = text_strokes(G, text, h)
        for rot in (0, 90):
            bw, bh = (w, h) if rot == 0 else (h, w)
            if m.is_empty: continue
            x0, y0, x1, y1 = m.bounds; best = None
            xs = np.arange(x0, x1 - bw + 1e-9, 2.0); ys = np.arange(y0, y1 - bh + 1e-9, 2.0)
            if len(xs) and len(ys):
                X, Y = np.meshgrid(xs, ys); X = X.ravel(); Y = Y.ravel()
                order = np.argsort((X + bw / 2 - c.x) ** 2 + (Y + bh / 2 - c.y) ** 2)
                pm = prep(m)
                for k in order:                    # nearest to the centre first; first fit wins
                    if pm.contains(box(X[k], Y[k], X[k] + bw, Y[k] + bh)): best = (0, X[k], Y[k]); break
            if best:
                _, x, y = best; out = []
                for s in st:
                    q = s if rot == 0 else np.c_[h - s[:, 1], s[:, 0]]
                    out.append(q + [x, y])
                return out, h, rot
    if clr == CLR: return place(p, G, text, 2.0, (.35, .3))   # very thin parts: smaller text, 2 mm clear
    return None, None, None
