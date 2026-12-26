"""parts -> a 'one set' EPS that PPP.Mass reads: every part in its own black frame (so Mass always repacks)."""
import numpy as np, math
import eps
PT = eps.PT

def arc_bez(ctr, r, a0, a1):
    """cubic beziers for an arc from a0 to a1 (radians, signed sweep)"""
    sw = a1 - a0; n = max(1, int(math.ceil(abs(sw) / (math.pi / 2) - 1e-9))); d = sw / n; out = []
    k = 4 / 3 * math.tan(d / 4)
    for i in range(n):
        t0 = a0 + i * d; t1 = t0 + d
        p0 = ctr + r * np.array([math.cos(t0), math.sin(t0)]); p3 = ctr + r * np.array([math.cos(t1), math.sin(t1)])
        p1 = p0 + k * r * np.array([-math.sin(t0), math.cos(t0)]); p2 = p3 - k * r * np.array([-math.sin(t1), math.cos(t1)])
        out.append(('c', *p1, *p2, *p3))
    return out

def edge_raw(e):
    q = e[1]
    if e[0] == 'line': return [('l', *q[-1])]
    if e[0] == 'arc':
        ctr, r = e[2], e[3]
        ang = lambda p: math.atan2(p[1] - ctr[1], p[0] - ctr[0])
        a0 = ang(q[0]); am = ang(q[len(q) // 2]); a1 = ang(q[-1])
        # sweep direction from the sampled middle point
        def sweep(a, b, ccw): d = (b - a) % (2 * math.pi); return d if ccw else d - 2 * math.pi
        full = np.linalg.norm(q[0] - q[-1]) < 1e-6
        ccw = (am - a0) % (2 * math.pi) < math.pi if not full else (np.cross(q[1] - ctr, q[2] - ctr) > 0)
        if full: return arc_bez(ctr, r, a0, a0 + (2 * math.pi if ccw else -2 * math.pi))
        s1 = sweep(a0, am, ccw); s = sweep(a0, a1, ccw)
        if ccw and s < s1: s += 2 * math.pi
        if not ccw and s > s1: s -= 2 * math.pi
        return arc_bez(ctr, r, a0, a0 + s)
    return [('l', *p) for p in q[1:]]

def loop_raw(L, dx, dy):
    q0 = L['edges'][0][1][0]
    raw = [('m', *q0)]
    for e in L['edges']: raw += edge_raw(e)
    raw.append(('z',))
    return [r if r[0] == 'z' else (r[0],) + tuple(v + (dx if i % 2 == 0 else dy) for i, v in enumerate(r[1:])) for r in raw]

def part_objs(p, dx, dy):
    """the part's lines (outline, holes, kerf, label, R45) placed at dx, dy: [(rgb 0-1, [raw paths])]"""
    objs = []
    c = p.get('out_color') or p['color']; col = tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    objs.append((col, [loop_raw(L, dx, dy) for L in p['loops']]))
    if p.get('kerf'):
        objs.append(((0x8F / 255, 0x68 / 255, 0x38 / 255), [[('m', *(q[0] + [dx, dy]))] + [('l', *(v + [dx, dy])) for v in q[1:]] for q in p['kerf']]))
    if p.get('lab'):
        objs.append(((0x65 / 255, 0, 0), [[('m', *(q[0] + [dx, dy]))] + [('l', *(v + [dx, dy])) for v in q[1:]] for q in p['lab']]))
    red = p.get('red')
    for c in p['cham']:
        q = c['pts'] + [dx, dy]
        objs.append(((0, 0, 0) if red else (1, 0, 0), [[('m', *q[0])] + [('l', *v) for v in q[1:]]]))
    return objs

def build(parts, name):
    objs = []; X = 0.0
    for p in parts:
        w, h = p['size']; fw, fh = max(w + 60, 160), max(h + 60, 160)
        dx, dy = X + 30, 30
        objs += part_objs(p, dx, dy)
        objs.append(((0, 0, 0), [[('m', X, 0), ('l', X + fw, 0), ('l', X + fw, fh), ('l', X, fh), ('z',)]]))
        X += fw + 300
    L = ['%!PS-Adobe-3.0 EPSF-3.0', '%%Creator: PPP.Mass (STEP)', f'%%Title: {name.encode("ascii","replace").decode()}',
         f'%%BoundingBox: 0 0 {int(X / PT) + 10} {int(3000 / PT)}', '%%EndComments', '%%BeginProlog',
         '/@rax {newpath} bind def /m {moveto} bind def /l {lineto} bind def /c {curveto} bind def',
         '/@c {closepath} bind def /S {stroke} bind def', '%%EndProlog', '%%Page: 1 1', '%%BeginPageSetup', '0.8 setlinewidth', '%%EndPageSetup']
    f = lambda v: f'{v / PT:.5f}'
    for col, paths in objs:
        L.append('@rax'); L.append(f'{col[0]:.4f} {col[1]:.4f} {col[2]:.4f} setrgbcolor')
        for raw in paths:
            for q in raw:
                if q[0] == 'm': L.append(f'{f(q[1])} {f(q[2])} m')
                elif q[0] == 'l': L.append(f'{f(q[1])} {f(q[2])} l')
                elif q[0] == 'c': L.append(' '.join(f(v) for v in q[1:]) + ' c')
                else: L.append('@c')
        L.append('S')
    L.append('showpage\n%%EOF\n')
    return '\n'.join(L).encode('latin-1')
