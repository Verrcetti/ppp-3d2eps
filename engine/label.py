import numpy as np, math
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
    """upright text (p['lab_dir'] = letter-up direction in part coords), nearest the part centre, CLR clear of edges/holes"""
    m = material(p).buffer(-clr); c = material(p).centroid
    if p.get('kerf'):                                   # keep letters off the grooves
        from shapely.geometry import LineString as _LS
        from shapely.ops import unary_union as _uu
        m = m.difference(_uu([_LS(k) for k in p['kerf']]).buffer(2.0))
    ld = p.get('lab_dir', np.array([0, 1.])); base = math.atan2(ld[1], ld[0]) - math.pi / 2
    if m.is_empty: return None, None, None
    pm = prep(m); x0, y0, x1, y1 = m.bounds
    for k in ks:
        h = H * k; st, w = text_strokes(G, text, h)
        for th in (base, base + math.pi / 2, base - math.pi / 2):        # upright first; sideways only if it cannot fit
            ca, sa = math.cos(th), math.sin(th)
            R = lambda P: np.c_[P[:, 0] * ca - P[:, 1] * sa, P[:, 0] * sa + P[:, 1] * ca]
            bx = R(np.array([[0, 0], [w, 0], [w, h], [0, h]], float)); bc = bx.mean(0)
            xs = np.arange(x0, x1 + 1e-9, 2.0); ys = np.arange(y0, y1 + 1e-9, 2.0)
            if not len(xs) or not len(ys): continue
            X, Y = np.meshgrid(xs, ys); X = X.ravel(); Y = Y.ravel()
            order = np.argsort((X - c.x) ** 2 + (Y - c.y) ** 2)
            for kk in order:
                off = np.array([X[kk], Y[kk]]) - bc
                if pm.contains(Polygon(bx + off)):
                    return [R(s) + off for s in st], h, round(math.degrees(th)) % 360
    if clr == CLR: return place(p, G, text, 2.0, (.35, .3))
    return None, None, None
