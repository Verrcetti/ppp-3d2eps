"""STEP solids -> flat CNC parts (company standard), using stepread only (works in Pyodide).
part = dict(name, color, th, chamfer, cham_outer, loops=[{outer, pts, edges}], cham=[{pts, outer}], area, area2d, size, flat)"""
import numpy as np, math
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
import stepread

def _area3(loop_pts, o, U, V):
    q = np.c_[(loop_pts - o) @ U, (loop_pts - o) @ V]; return abs(stepread.poly_area(q))

def face_area(F):
    s = F['surf']
    if s['type'] != 'PLANE': return None
    n = s['n']; U = np.cross(n, [1, 0, 0]);
    if np.linalg.norm(U) < .1: U = np.cross(n, [0, 1, 0])
    U /= np.linalg.norm(U); V = np.cross(n, U); o = s['o']; a = 0
    for L in F['loops']:
        P = np.vstack([e[0][:-1] for e in L['edges']])
        a += _area3(P, o, U, V) * (1 if L['outer'] else -1)
    return a

def body_part(M, body, side=1):
    """side=+1: look at the widest face from outside, -1: from the other side (show face choice). Chamfer parts ignore it."""
    F = [M.face(('#', f)) for f in body['face_ids']]
    for f in F: f['area'] = face_area(f)
    PL = [f for f in F if f['surf']['type'] == 'PLANE']
    wide = max(PL, key=lambda f: f['area']); n = wide['surf']['n']; d0 = n @ wide['surf']['o']
    opp = [f for f in PL if f['surf']['n'] @ n < -0.999]
    if not opp: raise ValueError('หาผิวด้านหลังไม่เจอ')
    dist = lambda f: abs(d0 - n @ f['surf']['o'])
    th = dist(max(opp, key=lambda f: f['area']))          # thickness = to the biggest opposite face (not the farthest)
    narrow_all = [f for f in opp if abs(dist(f) - th) < 1e-3]
    narrow = max(narrow_all, key=lambda f: f['area'])
    # flat body = every vertex lies between the two big faces
    allv = np.vstack([e[0] for f in F for L in f['loops'] for e in L['edges']])
    h = d0 - allv @ n
    flat = bool(h.min() > -0.02 and h.max() < th + 0.02) and th <= 30      # a board is never thicker than 30 mm
    thick_warn = None
    if not flat and th <= 30 and h.min() > -0.02 and h.max() < th + 1.0:
        # wedge-shaped board (faces not quite parallel, a model problem): no real curved skin -> treat as flat, warn
        npl = [f for f in F if f['surf']['type'] != 'PLANE']
        skin_np = [f for f in npl if float(np.linalg.norm(np.ptp(np.vstack([e[0] for L in f['loops'] for e in L['edges']]), 0))) > max(60.0, 6 * th)]
        if not skin_np:
            thick_warn = (round(float(th), 2), round(float(h.max()), 2)); th = float(h.max()); flat = True
    if not flat:
        return curved_part(M, body, F, _skin_thickness(PL, F))
    tilted = any((f['surf']['type'] == 'PLANE' and 0.05 < abs(f['surf']['n'] @ n) < 0.95) or f['surf']['type'] == 'CONICAL' for f in F)
    is_ch = (wide['area'] - sum(f['area'] for f in narrow_all) > 20) and tilted
    up = -n if is_ch else side * n
    # frame: U along the longest straight edge of the outer loop
    best = None
    for L in wide['loops']:
        if not L['outer']: continue
        for pts, info, eid in L['edges']:
            if info[0] == 'line' and (best is None or np.linalg.norm(pts[-1] - pts[0]) > np.linalg.norm(best[1] - best[0])): best = (pts[0], pts[-1])
    U = best[1] - best[0] if best is not None else np.cross(up, [1, 0, 0])
    U = U - (U @ up) * up; U /= np.linalg.norm(U); V = np.cross(up, U)
    to2 = lambda P: np.c_[P @ U, P @ V]
    loops = []
    for L in wide['loops']:
        es = []; pts = []
        for p3, info, eid in L['edges']:
            q = to2(p3)
            if info[0] == 'arc':
                es.append(('arc', q, to2(info[1][None])[0], info[5]))
            elif info[0] == 'line': es.append(('line', q))
            else: es.append(('poly', q))
            pts.append(q if not pts else q[1:])
        loops.append(dict(outer=L['outer'], pts=np.vstack(pts), edges=es))
    cham = []
    if is_ch:
        nb = []
        for f in narrow_all:
            for L in f['loops']:
                for p3, info, eid in L['edges']: nb.append(LineString(to2(p3)))
        NB = unary_union(nb)
        for L in loops:
            for ed in L['edges']:
                ls = LineString(ed[1]); k = max(2, int(ls.length / 0.5) + 1)
                sm = np.array([ls.interpolate(i / (k - 1), normalized=True).coords[0] for i in range(k)])
                flag = np.array([NB.distance(Point(p)) > 0.05 for p in sm]); i = 0
                while i < k:
                    if flag[i]:
                        j = i
                        while j + 1 < k and flag[j + 1]: j += 1
                        run = sm[i:j + 1]
                        if len(run) >= 2 and LineString(run).length > th: cham.append(dict(pts=run, outer=L['outer']))
                        i = j + 1
                    else: i += 1
    allp = np.vstack([L['pts'] for L in loops]); mn = allp.min(0)
    for L in loops:
        L['pts'] = L['pts'] - mn
        L['edges'] = [(e[0], e[1] - mn) + ((e[2] - mn, e[3]) if e[0] == 'arc' else ()) for e in L['edges']]
    for c in cham: c['pts'] = c['pts'] - mn
    a2 = sum(abs(stepread.poly_area(L['pts'])) * (1 if L['outer'] else -1) for L in loops)
    # colour: body colour, else colour of the widest face
    col = body['color'] or body['fcol'].get(wide['id'])
    # letter 'up' (company standard): part top as in the model (+Y); flat-lying parts: towards the back (-Z)
    Y = np.array([0, 1., 0]); dirm = Y if abs(up @ Y) < 0.9 else np.array([0, 0, -1.])
    ld = np.array([dirm @ U, dirm @ V]); ld = ld / (np.linalg.norm(ld) or 1)
    return dict(name=body['name'], color=col, n=n, up=up, centroid=allv.mean(0), lab_dir=ld, th=round(th, 2), chamfer=is_ch, cham=cham, loops=loops,
                cham_outer=any(c['outer'] for c in cham), area=wide['area'], area2d=a2,
                size=(allp.max(0) - mn).round(3).tolist(), flat=flat, thick_warn=thick_warn)

def read(text):
    M = stepread.Model(text); out = []; errs = []
    for b in M.solids():
        try: out.append(body_part(M, b))
        except Exception as e: errs.append((b['name'], str(e)))
    return out, errs


def curved_part(M, body, F, th):
    """bent body -> unrolled outer skin with kerf grooves (inner side up, side locked)"""
    import unroll
    u = unroll.unroll(M, body, th)
    loops = [dict(outer=(k == 0), pts=L, edges=[('poly', L)]) for k, L in enumerate(u['loops'])]
    col = body['color']
    if not col:
        big = max((f for f in F if f['surf']['type'] == 'PLANE'), key=lambda f: f['area'] or 0)
        col = body['fcol'].get(big['id'])
    allv = np.vstack([e[0] for f in F for L in f['loops'] for e in L['edges']])
    return dict(name=body['name'], color=col, th=round(th, 2), chamfer=False, cham=[], cham_outer=False, loops=loops,
                kerf=u['kerf'], bends=len(u['bends']), area=u['area'], area2d=u['area'], size=u['size'], flat=True, curved=True,
                n=u['axis'], up=u['axis'], centroid=allv.mean(0), lab_dir=u['lab_dir'], len_err=u['len_err'], skin_inner=u.get('skin_inner', False))

def _skin_thickness(PL, F=None):
    """thickness of a bent board: closest pair of opposite parallel planes of real size (never > 30 mm);
    a strip curved along its whole length has only its end caps flat -> measure between the curved skins"""
    big = sum(f['area'] for f in PL); best = None
    for i, f in enumerate(PL):
        for g in PL[i + 1:]:
            if f['surf']['n'] @ g['surf']['n'] > -0.999 or min(f['area'], g['area']) < 0.02 * big: continue
            d = abs(f['surf']['n'] @ (f['surf']['o'] - g['surf']['o']))
            if 0.3 < d <= 30 and (best is None or d < best): best = d
    if best is None and F:
        pts = lambda f: np.vstack([e[0] for L in f['loops'] for e in L['edges']])
        NP = [(f, pts(f)) for f in F if f['surf']['type'] != 'PLANE']
        NP = sorted(NP, key=lambda x: -float(np.linalg.norm(np.ptp(x[1], 0))))[:4]
        for i, (f, A) in enumerate(NP):
            for g, Bp in NP[i + 1:]:
                a = A[::max(1, len(A) // 200)]; b = Bp[::max(1, len(Bp) // 3000)]
                d = float(np.median(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(1)))
                if 0.3 < d <= 30 and (best is None or d < best): best = d
        if best is not None: best = round(best, 2)
    if best is None: raise ValueError('หาความหนาไม่เจอ')
    return best
