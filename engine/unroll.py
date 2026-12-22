"""Unroll single-direction bent bodies (ruled along one axis a) from STEP: outer skin -> flat part with kerf grooves.
Company standard: unroll the OUTER skin (its length is kept when kerf-bent), grooves 10 mm apart only in the bends,
mirror so the INNER side is up (grooves are cut from inside), side locked.
The cross-section may differ along a (e.g. fingers bent at different places): the part is cut into slabs along a,
each slab gets its own profile, and the slabs are tied together through the faces they share."""
import numpy as np, math
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union, linemerge, substring
import stepread

KERF = 10.0
P_ = lambda p: Point(float(p[0]), float(p[1]))

def _surf(M, fid):
    return M.get(M.get(('#', fid))[1][2])

def _grid(M, t, v):
    if t == 'COMPLEX':
        b = v['B_SPLINE_SURFACE']; k = v['B_SPLINE_SURFACE_WITH_KNOTS']; w = v.get('RATIONAL_B_SPLINE_SURFACE')
        du, dv, grid = int(b[0]), int(b[1]), b[2]; um, vm, uk, vk = k[0], k[1], k[2], k[3]
        W = np.array(w[0], float) if w else None
    else:
        du, dv, grid = int(v[1]), int(v[2]), v[3]; um, vm, uk, vk = v[8], v[9], v[10], v[11]; W = None
    G = np.array([[M.pt(q) for q in row] for row in grid])
    return du, dv, G, (um, uk), (vm, vk), W

def _ruling(M, fid):
    t, v = _surf(M, fid)
    if t == 'CYLINDRICAL_SURFACE':
        o, x, y, z = M.axis2(v[1]); return z
    if t in ('B_SPLINE_SURFACE_WITH_KNOTS', 'COMPLEX'):
        G = _grid(M, t, v)[2]
        for H in (G, G.transpose(1, 0, 2)):
            d = H[:, -1] - H[:, 0]; L = np.linalg.norm(d, axis=1)
            if L.min() < 1e-6: continue
            u = d / L[:, None]
            if all(np.linalg.norm(np.cross(H[i] - H[i, 0], u[i]), axis=1).max() < 0.01 for i in range(len(H))) and np.abs(u @ u[0]).min() > 0.9999:
                return u[0]
    return None

def _bs_curve(C, deg, mult, knots, W=None, N=400):
    U = []
    for m, k in zip(mult, knots): U += [float(k)] * int(m)
    U = np.array(U); n = len(C) - 1
    W = np.ones(len(C)) if W is None else W
    Ch = np.c_[C * W[:, None], W]
    def ev(u):
        k = int(np.searchsorted(U, u, side='right') - 1); k = min(max(k, deg), n)
        d = [Ch[j + k - deg].copy() for j in range(deg + 1)]
        for r in range(1, deg + 1):
            for j in range(deg, r - 1, -1):
                i = j + k - deg; den = U[i + deg + 1 - r] - U[i]
                al = 0 if den == 0 else (u - U[i]) / den
                d[j] = (1 - al) * d[j - 1] + al * d[j]
        return d[deg][:-1] / d[deg][-1]
    return np.array([ev(u) for u in np.linspace(U[deg], U[n + 1], N + 1)])

def _section(M, f, fid, a, to2, P3):
    """2-D cross-section curve (perpendicular to a) of a face straight along a, clipped to the face"""
    q = to2(P3)
    if f['surf']['type'] == 'PLANE':
        d = np.cross(f['surf']['n'], a); d2 = to2(d[None])[0]; d2 /= (np.linalg.norm(d2) or 1)
        t = q @ d2; i, j = int(np.argmin(t)), int(np.argmax(t))
        if t[j] - t[i] < 1e-6: return None
        return LineString([q[i], q[j]])
    t, v = _surf(M, fid)
    if t == 'CYLINDRICAL_SURFACE':
        o, x, y, z = M.axis2(v[1]); r = v[2] * M.scale; c = to2(o[None])[0]
        ang = np.unwrap(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))
        a0, a1 = ang.min(), ang.max(); ts = np.linspace(a0, a1, max(8, int((a1 - a0) * r / 0.5) + 2))
        return LineString(np.c_[c[0] + r * np.cos(ts), c[1] + r * np.sin(ts)])
    du, dv, G, (um, uk), (vm, vk), W = _grid(M, t, v)
    r = _ruling(M, fid)
    if abs((G[0, -1] - G[0, 0]) @ r) > abs((G[-1, 0] - G[0, 0]) @ r):     # rows run along a -> section over u
        C = G[:, 0]; Wc = W[:, 0] if W is not None else None; crv = _bs_curve(C, du, um, uk, Wc)
    else:
        C = G[0, :]; Wc = W[0, :] if W is not None else None; crv = _bs_curve(C, dv, vm, vk, Wc)
    L = LineString(to2(crv))
    s = [L.project(P_(p)) for p in q]
    return substring(L, min(s), max(s))

def unroll(M, body, th):
    F = [M.face(('#', f)) for f in body['face_ids']]
    byid = {f['id']: f for f in F}
    E3 = {f['id']: np.vstack([e[0] for L in f['loops'] for e in L['edges']]) for f in F}
    # 1. bend direction: rulings of long non-planar faces
    votes = []
    for f in F:
        if f['surf']['type'] == 'PLANE': continue
        r = _ruling(M, f['id'])
        if r is None: continue
        ext = float(np.ptp(E3[f['id']] @ r))
        if ext > 2 * th: votes.append((ext, r))
    if not votes: raise ValueError('หาแนวพับไม่เจอ — ไม่ใช่ชิ้นโค้งทางเดียว')
    a = max(votes, key=lambda v: v[0])[1]; a = a / np.linalg.norm(a)
    if any(abs(r @ a) < 0.999 for _, r in votes): raise ValueError('ชิ้นโค้งหลายทิศ — คลี่ไม่ได้')
    U = np.cross(a, [1, 0, 0])
    if np.linalg.norm(U) < .1: U = np.cross(a, [0, 1, 0])
    U /= np.linalg.norm(U); V = np.cross(a, U)
    to2 = lambda P: np.c_[P @ U, P @ V]
    owners = {}
    for f in F:
        for L in f['loops']:
            for pts, info, eid in L['edges']: owners.setdefault(eid, []).append(f['id'])
    # 2. faces straight along a, with their cross-section and x-range
    sec = {}
    for f in F:
        if f['surf']['type'] == 'PLANE':
            if abs(f['surf']['n'] @ a) > 1e-3: continue
        else:
            r = _ruling(M, f['id'])
            if r is None or abs(r @ a) < 0.999: continue
        c = _section(M, f, f['id'], a, to2, E3[f['id']])
        if c is None or c.length < 0.05: continue
        x = E3[f['id']] @ a
        sec[f['id']] = dict(c=c, x0=float(x.min()), x1=float(x.max()), plane=f['surf']['type'] == 'PLANE')
    # 3. slabs along a: chains of long cross-sections; every face on a chain gets a position s along the unrolled skin
    xs = sorted(set(round(v, 4) for s in sec.values() for v in (s['x0'], s['x1'])))
    slabs = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        if x1 - x0 < 1e-3: continue
        xm = (x0 + x1) / 2
        here = [fid for fid, s in sec.items() if s['x0'] <= xm <= s['x1']]
        long_ = [fid for fid in here if sec[fid]['c'].length > 1.5 * th or not sec[fid]['plane']]
        if not long_: continue
        net = linemerge(unary_union([sec[f]['c'] for f in long_]))
        chains = []
        for c in getattr(net, 'geoms', [net]):
            c = _extend(c, [sec[f]['c'] for f in here if sec[f]['plane']], th)
            cb = c.buffer(0.05)
            on = [fid for fid in here if sec[fid]['c'].difference(cb).length < 0.1]
            chains.append(dict(c=c, on=on, bend=any(not sec[f]['plane'] for f in on)))
        slabs.append(chains)
    if not slabs: raise ValueError('หาผิวนอกไม่เจอ')
    # seed: the longest chain that has a bend; outer = longer one of the pair th apart
    allc = [c for ch in slabs for c in ch]
    bent = [c for c in allc if c['bend']]
    if not bent: raise ValueError('หาส่วนโค้งไม่เจอ')
    c0 = max(bent, key=lambda c: c['c'].length)
    sib = [c for ch in slabs if c0 in ch for c in ch if c is not c0 and abs(c['c'].distance(c0['c']) - th) < 0.3]
    seed = c0 if not sib or c0['c'].length >= sib[0]['c'].length else sib[0]
    # outer skin = the larger radius of a bend, never just the longer chain (22/12/2569: a strip with tenons at
    # its ends had its inner face run unbroken, so the inner skin R60 was unrolled instead of the outer R66)
    def crad(fid):
        f = byid[fid]
        if f['surf']['type'] != 'CYLINDRICAL': return None
        try: return float(M.get(M.get(('#', fid))[1][2])[1][2])
        except Exception: return None
    def coaxial(f1, f2):
        s1, s2 = byid[f1]['surf'], byid[f2]['surf']
        if abs(abs(s1['axis'] @ s2['axis']) - 1) > 1e-4: return False
        d = s2['o'] - s1['o']; return np.linalg.norm(d - (d @ s1['axis']) * s1['axis']) < 0.05
    cyl = [f['id'] for f in F if crad(f['id']) is not None]
    def partner(fid):                                 # the face of the same bend one thickness further out
        r = crad(fid)
        return next((g for g in cyl if abs(crad(g) - (r + th)) < 0.2 and coaxial(fid, g)), None)
    inner = [(fid, partner(fid)) for fid in seed['on'] if fid in cyl]
    if inner and all(p is not None for _, p in inner):
        outer_ids = {p for _, p in inner}
        cand = [c for c in bent if outer_ids & set(c['on'])]
        if cand: seed = max(cand, key=lambda c: (len(outer_ids & set(c['on'])), c['c'].length))
    par = {}                                          # fid -> (s at section start, sign)
    def assign(ch, off, sign):
        for fid in ch['on']:
            if fid in par: continue
            c = sec[fid]['c']; sa = ch['c'].project(P_(c.coords[0])); sb = ch['c'].project(P_(c.coords[-1]))
            fs = 1 if sb >= sa else -1
            par[fid] = (off + sign * sa, sign * fs)
    assign(seed, 0.0, 1)
    # spread over the skin: neighbour across a straight edge along a, continuing smoothly (end faces are across)
    def tang(c, q):
        L = c.length; p = c.project(P_(q)); u0 = c.interpolate(max(0, p - 0.5)); u1 = c.interpolate(min(L, p + 0.5))
        d = np.array(u1.coords[0]) - np.array(u0.coords[0]); n = np.linalg.norm(d); return d / n if n else d
    def face_area(fid):
        rings = []
        for L in byid[fid]['loops']:
            pts = np.vstack([e[0] for e in L['edges']]); c = sec[fid]['c']; s0, sg = par[fid]
            m = np.array([(p @ a, s0 + sg * c.project(P_(qq))) for p, qq in zip(pts, to2(pts))])
            if len(m) >= 4: rings.append((L['outer'], Polygon(m).buffer(0)))
        if not rings: return None
        P = unary_union([r for o, r in rings if o])
        for o, r in rings:
            if not o: P = P.difference(r)
        return P.buffer(-0.05)
    covered = [None]
    for f in list(par):
        pf = face_area(f)
        if pf is not None: covered[0] = pf if covered[0] is None else covered[0].union(pf)
    queue = list(par)
    while queue:
        f = queue.pop()
        for L in byid[f]['loops']:
            for pts, info, eid in L['edges']:
                q2 = to2(pts)
                if np.ptp(q2[:, 0]) > 0.05 or np.ptp(q2[:, 1]) > 0.05: continue      # not a straight edge along a
                q = q2[0]
                for g in owners[eid]:
                    if g == f or g in par or g not in sec: continue
                    cf, cg = sec[f]['c'], sec[g]['c']; s0f, sgf = par[f]
                    tf = tang(cf, q) * sgf; tg = tang(cg, q); d = float(tf @ tg)
                    if abs(d) < 0.5: continue
                    sgg = 1 if d > 0 else -1
                    sq = s0f + sgf * cf.project(P_(q))
                    par[g] = (sq - sgg * cg.project(P_(q)), sgg)
                    pg = face_area(g)
                    if pg is not None and covered[0] is not None and pg.intersection(covered[0]).area > 1.0:
                        del par[g]; continue                # lands on skin already placed: a second layer, not the outer skin
                    if pg is not None: covered[0] = pg if covered[0] is None else covered[0].union(pg)
                    queue.append(g)
    skin = set(par)
    def fmap(fid, P3):
        c = sec[fid]['c']; s0, sg = par[fid]; q = to2(P3)
        return np.array([(p @ a, s0 + sg * c.project(P_(qq)), c.distance(P_(qq))) for p, qq in zip(P3, q)])
    # 5. outer-skin boundary edges (seams between two outer faces dropped) -> (x, s)
    segs = []; maxdev = 0.0; len_err = 0.0
    for fid in skin:
        for L in byid[fid]['loops']:
            for pts, info, eid in L['edges']:
                if sum(1 for o in owners[eid] if o in skin) > 1: continue
                m = fmap(fid, pts); maxdev = max(maxdev, m[:, 2].max())
                l3 = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum(); l2 = np.linalg.norm(np.diff(m[:, :2], axis=0), axis=1).sum()
                len_err = max(len_err, abs(l3 - l2)); segs.append(m[:, :2])
    if maxdev > 0.2: raise ValueError(f'ผิวนอกไม่ตรงโปรไฟล์ ({maxdev:.2f} มม.)')
    fpoly = {}                                      # mapped area of each bent outer face (grooves stay inside it)
    for fid in skin:
        if sec[fid]['plane']: continue
        rings = []
        for L in byid[fid]['loops']:
            pts = np.vstack([e[0] for e in L['edges']]); m = fmap(fid, pts)[:, :2]
            if len(m) >= 4: rings.append((L['outer'], Polygon(m).buffer(0)))
        if rings:
            P = unary_union([r for o, r in rings if o])
            for o, r in rings:
                if not o: P = P.difference(r)
            fpoly[fid] = P
    loops = _chain(segs)
    if not loops: raise ValueError('ต่อเส้นขอบไม่ครบ')
    bends = []                                       # (s0, s1, x0, x1) per bent outer face
    for fid in skin:
        if sec[fid]['plane']: continue
        s0, sg = par[fid]; Lc = sec[fid]['c'].length
        bends.append((min(s0, s0 + sg * Lc), max(s0, s0 + sg * Lc), sec[fid]['x0'], sec[fid]['x1'], fid))
    # 6. inner side up: view normal (a x skin direction) against the outward normal of the biggest flat outer face
    flat = [fid for fid in skin if sec[fid]['plane']]
    mirror = False; t3 = None
    if flat:
        fid = max(flat, key=lambda k: sec[k]['c'].length * (sec[k]['x1'] - sec[k]['x0']))
        c = sec[fid]['c']; d2 = (np.array(c.coords[-1]) - np.array(c.coords[0])) * par[fid][1]
        t3 = d2[0] * U + d2[1] * V; t3 /= np.linalg.norm(t3)
        mirror = bool(np.cross(a, t3) @ byid[fid]['surf']['n'] > 0)
    if mirror: loops = [np.c_[-L[:, 0], L[:, 1]] for L in loops]
    allp = np.vstack(loops); mn = allp.min(0); loops = [L - mn for L in loops]
    polys = sorted(loops, key=lambda L: -abs(stepread.poly_area(L)))
    mat = Polygon(polys[0]).buffer(0)
    for L in polys[1:]: mat = mat.difference(Polygon(L).buffer(0))
    # 7. kerf grooves: per bend (faces with the same s-range share one grid), across that bend's width only
    groups = []
    for s0, s1, x0, x1, fid in sorted(bends, key=lambda b: b[:4]):
        g = next((g for g in groups if s0 < g['s1'] - 0.5 and s1 > g['s0'] + 0.5), None)     # overlapping bends: one grid
        if g: g['x'].append((x0, x1)); g['f'].append(fid); g['s0'] = min(g['s0'], s0); g['s1'] = max(g['s1'], s1)
        else: groups.append(dict(s0=s0, s1=s1, x=[(x0, x1)], f=[fid]))
    skin_inner = any(partner(f) is not None for g in groups for f in g['f'] if f in cyl)   # still on an inner bend face -> length wrong
    kerf = []
    for g in groups:
        Lb = g['s1'] - g['s0']; k = int(Lb // KERF)
        if k < 1: continue
        m0 = g['s0'] + (Lb - (k - 1) * KERF) / 2
        area = unary_union([fpoly[f] for f in g['f'] if f in fpoly])
        if mirror: area = affine_mirror(area)
        from shapely import affinity
        area = affinity.translate(area, -mn[0], -mn[1]).buffer(0.01)
        for x0, x1 in _merge(g['x'], 0.05):
            if mirror: x0, x1 = -x1, -x0
            for j in range(k):
                y = m0 + j * KERF - mn[1]
                ln = LineString([(x0 - mn[0] - 0.01, y), (x1 - mn[0] + 0.01, y)]).intersection(mat).intersection(area)
                for gg in getattr(ln, 'geoms', [ln]):
                    if gg.geom_type == 'LineString' and gg.length > 0.5: kerf.append(np.array(gg.coords))
    bends = [(g['s0'], g['s1']) for g in groups]
    ld = np.array([0, 1.])
    if t3 is not None:
        Y = np.array([0, 1., 0]); ld = np.array([Y @ a, Y @ t3])
        if np.linalg.norm(ld) < 0.3: Z = np.array([0, 0, -1.]); ld = np.array([Z @ a, Z @ t3])
        if mirror: ld[0] = -ld[0]
        ld = ld / (np.linalg.norm(ld) or 1)
    return dict(loops=polys, kerf=kerf, bends=bends, axis=a, mirror=mirror, slabs=len(slabs), skin=len(skin),
                size=(allp.max(0) - mn).round(3).tolist(), area=mat.area, len_err=len_err, maxdev=maxdev, lab_dir=ld, skin_inner=skin_inner)

def _extend(PL, flats, th):
    """add short flat pieces that continue the outer skin past its ends (not end faces across the thickness)"""
    for _ in range(4):
        grown = False
        for end in (0, -1):
            pts = np.array(PL.coords); e = pts[end]; tdir = pts[end] - pts[1 if end == 0 else -2]; tdir /= (np.linalg.norm(tdir) or 1)
            for c in flats:
                cp = np.array(c.coords)
                for k, o in ((0, -1), (-1, 0)):
                    if np.linalg.norm(cp[k] - e) < 0.05:
                        d = cp[o] - cp[k]; L = np.linalg.norm(d)
                        if L > 0.05 and (d / L) @ tdir > 0.5 and abs(L - th) > 0.05:
                            new = np.vstack([cp[o][None], pts]) if end == 0 else np.vstack([pts, cp[o][None]])
                            PL = LineString(new); grown = True; break
                if grown: break
            if grown: break
        if not grown: break
    return PL

def _merge(iv, gap=0.5):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + gap: out[-1] = (out[-1][0], max(out[-1][1], b))
        else: out.append((a, b))
    return out

def _chain(segs, tol=0.05):
    segs = [s for s in segs if len(s) >= 2 and np.linalg.norm(np.diff(s, axis=0), axis=1).sum() > 1e-6]
    used = [False] * len(segs); loops = []
    for i in range(len(segs)):
        if used[i]: continue
        used[i] = True; cur = list(segs[i])
        for _ in range(len(segs)):
            if np.linalg.norm(cur[-1] - cur[0]) < tol and len(cur) > 2: break
            best = None
            for j in range(len(segs)):
                if used[j]: continue
                if np.linalg.norm(segs[j][0] - cur[-1]) < tol: best = (j, segs[j]); break
                if np.linalg.norm(segs[j][-1] - cur[-1]) < tol: best = (j, segs[j][::-1]); break
            if best is None: break
            used[best[0]] = True; cur += list(best[1][1:])
        cur = np.array(cur)
        if np.linalg.norm(cur[-1] - cur[0]) < tol: cur[-1] = cur[0]; loops.append(cur)
        else: return None
    return loops

def affine_mirror(g):
    from shapely import affinity
    return affinity.scale(g, xfact=-1, yfact=1, origin=(0, 0))
