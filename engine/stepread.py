"""Pure-Python reader for the STEP (ISO 10303-21) subset SolidWorks writes for multi-body parts.
Runs unchanged in Pyodide. Gives every solid with its name, colour and planar faces as exact loops
(lines, circle arcs, sampled splines) — enough to make flat CNC parts. No OpenCASCADE needed."""
import re, math
import numpy as np

# ---------------------------------------------------------------- part 21 parser
_tok = re.compile(r"""\s*(?:(#\d+)|('(?:[^']|'')*')|(\.[A-Z_0-9]+\.)|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|([A-Z_][A-Z_0-9]*)|(\()|(\))|(,)|(\$)|(\*))""")

def _parse_args(s, i=0):
    """parse '( ... )' starting at s[i] == '('; returns (list, next index)"""
    out = []; assert s[i] == '('; i += 1
    while True:
        m = _tok.match(s, i)
        if not m: raise ValueError('bad STEP near: ' + s[i:i + 40])
        ref, st, en, num, kw, lp, rp, cm, dl, star = m.groups(); j = m.end()
        if rp: return out, j
        if cm: i = j; continue
        if ref: out.append(('#', int(ref[1:])))
        elif st is not None: out.append(_decode(st[1:-1].replace("''", "'")))
        elif en: out.append(en)
        elif num is not None: out.append(float(num))
        elif dl: out.append(None)
        elif star: out.append('*')
        elif lp: v, j = _parse_args(s, m.start(6)); out.append(v)
        elif kw:                                   # typed value like LENGTH_MEASURE(1.0)
            k = j
            while k < len(s) and s[k] == ' ': k += 1
            if k < len(s) and s[k] == '(':
                v, j = _parse_args(s, k); out.append((kw, v))
            else: out.append(kw)
        i = j

def _decode(t):
    """STEP string escapes: \\X2\\....\\X0\\ (UTF-16 hex) and \\X\\hh"""
    def x2(m):
        h = m.group(1); return ''.join(chr(int(h[k:k + 4], 16)) for k in range(0, len(h), 4))
    t = re.sub(r'\\X2\\([0-9A-Fa-f]+)\\X0\\', x2, t)
    t = re.sub(r'\\X\\([0-9A-Fa-f]{2})', lambda m: bytes([int(m.group(1), 16)]).decode('latin-1'), t)
    return t

def parse(text):
    data = text.split('DATA;', 1)[1].rsplit('ENDSEC;', 1)[0]
    ents = {}
    # entities end with ';' outside strings
    buf = []; instr = False; start = 0
    for k, ch in enumerate(data):
        if ch == "'": instr = not instr
        elif ch == ';' and not instr:
            stmt = data[start:k].strip(); start = k + 1
            if not stmt.startswith('#'): continue
            n, rhs = stmt.split('=', 1); n = int(n.strip()[1:]); rhs = rhs.strip()
            if rhs.startswith('('):                     # complex entity: ( A(..) B(..) )
                parts = {}; i = 1
                while True:
                    m = re.compile(r'\s*([A-Z_][A-Z_0-9]*)\s*').match(rhs, i)
                    if not m: break
                    j = m.end()
                    if j < len(rhs) and rhs[j] == '(':
                        v, i = _parse_args(rhs, j); parts[m.group(1)] = v
                    else: break
                ents[n] = ('COMPLEX', parts)
            else:
                m = re.match(r'([A-Z_][A-Z_0-9]*)\s*', rhs)
                v, _ = _parse_args(rhs, m.end()); ents[n] = (m.group(1), v)
    return ents

# ---------------------------------------------------------------- geometry helpers
class Model:
    def __init__(self, text):
        self.E = parse(text); self.scale = self._unit()
    def get(self, r): return self.E[r[1]] if isinstance(r, tuple) and r[0] == '#' else r
    def _unit(self):
        for t, v in self.E.values():
            if t == 'COMPLEX' and 'LENGTH_UNIT' in v:
                si = v.get('SI_UNIT')
                if si: return {'.MILLI.': 1.0, '.CENTI.': 10.0, None: 1000.0}.get(si[0], 1.0)
                cb = v.get('CONVERSION_BASED_UNIT')
                if cb and 'INCH' in str(cb[0]).upper(): return 25.4
        return 1.0
    def pt(self, r):
        t, v = self.get(r)
        if t == 'VERTEX_POINT': return self.pt(v[1])
        return np.array(v[1], float) * self.scale
    def dir(self, r):
        t, v = self.get(r); d = np.array(v[1], float); return d / np.linalg.norm(d)
    def axis2(self, r):
        t, v = self.get(r); o = self.pt(v[1])
        z = self.dir(v[2]) if v[2] is not None else np.array([0, 0, 1.])
        x = self.dir(v[3]) if len(v) > 3 and v[3] is not None else (np.array([1., 0, 0]) if abs(z[0]) < .9 else np.array([0, 1., 0]))
        x = x - (x @ z) * z; x /= np.linalg.norm(x); y = np.cross(z, x)
        return o, x, y, z

    # ---- curves: sample from point a to point b
    def curve_pts(self, cref, a, b, sense, tol=0.005):
        t, v = self.get(cref)
        if t in ('SURFACE_CURVE', 'SEAM_CURVE', 'INTERSECTION_CURVE'): return self.curve_pts(v[1], a, b, sense, tol)
        if t == 'LINE': return np.array([a, b]), ('line',)
        if t in ('CIRCLE', 'ELLIPSE'):
            o, x, y, z = self.axis2(v[1])
            r1 = v[2] * self.scale; r2 = (v[3] * self.scale) if t == 'ELLIPSE' else r1
            ang = lambda p: math.atan2((p - o) @ y / r2, (p - o) @ x / r1)
            a0, a1 = ang(a), ang(b)
            if np.linalg.norm(a - b) < 1e-7: sw = 2 * math.pi
            else: sw = (a1 - a0) % (2 * math.pi)
            if not sense: sw = sw - 2 * math.pi if sw > 0 else -2 * math.pi
            r = max(r1, r2); n = max(8, int(abs(sw) / (2 * math.acos(max(-1, 1 - tol / r))) + 1)) if r > tol else 8
            ts = a0 + sw * np.linspace(0, 1, n + 1)
            pts = o + np.outer(r1 * np.cos(ts), x) + np.outer(r2 * np.sin(ts), y)
            pts[0], pts[-1] = a, b
            info = ('arc', o, x, y, z if sense else -z, r1) if t == 'CIRCLE' else ('poly',)
            return pts, info
        if t == 'POLYLINE':
            P = np.array([self.pt(q) for q in v[1]]); return self._trim(P, a, b, sense), ('poly',)
        if t == 'TRIMMED_CURVE': return self.curve_pts(v[1], a, b, sense, tol)
        if t in ('B_SPLINE_CURVE_WITH_KNOTS', 'COMPLEX', 'BOUNDED_CURVE'):
            P = self._bspline(t, v, tol)
            return self._trim(P, a, b, sense), ('poly',)
        raise ValueError('ยังไม่รองรับเส้นชนิด ' + t)

    def _trim(self, P, a, b, sense):
        if not sense: P = P[::-1]
        if np.linalg.norm(a - b) < 1e-7:                # closed: rotate to start at a
            i = int(np.argmin(np.linalg.norm(P - a, axis=1)))
            Q = np.vstack([P[i:], P[1:i + 1]]) if np.linalg.norm(P[0] - P[-1]) < 1e-6 else np.vstack([P[i:], P[:i + 1]])
        else:
            i = int(np.argmin(np.linalg.norm(P - a, axis=1))); j = int(np.argmin(np.linalg.norm(P - b, axis=1)))
            Q = P[i:j + 1] if j >= i else np.vstack([P[i:], P[1:j + 1]])
        Q = Q.copy(); Q[0], Q[-1] = a, b; return Q

    def _bspline(self, t, v, tol):
        if t == 'COMPLEX':
            bc = v.get('B_SPLINE_CURVE'); kn = v.get('B_SPLINE_CURVE_WITH_KNOTS'); w = v.get('RATIONAL_B_SPLINE_CURVE')
            deg = int(bc[0]); cps = bc[1]; mult, knots = kn[0], kn[1]; W = np.array(w[0], float) if w else None
        else:
            deg = int(v[1]); cps = v[2]; mult, knots = v[6], v[7]; W = None
        C = np.array([self.pt(q) for q in cps]); U = []
        for m, k in zip(mult, knots): U += [float(k)] * int(m)
        U = np.array(U); n = len(C) - 1
        if W is None: W = np.ones(len(C))
        Ch = np.c_[C * W[:, None], W]
        def ev(u):
            k = int(np.searchsorted(U, u, side='right') - 1); k = min(max(k, deg), n)
            d = [Ch[j + k - deg].copy() for j in range(deg + 1)]
            for r in range(1, deg + 1):
                for j in range(deg, r - 1, -1):
                    i = j + k - deg; den = U[i + deg + 1 - r] - U[i]
                    al = 0 if den == 0 else (u - U[i]) / den
                    d[j] = (1 - al) * d[j - 1] + al * d[j]
            return d[deg][:3] / d[deg][3]
        span = np.linalg.norm(np.diff(C, axis=0), axis=1).sum()
        N = int(min(4000, max(64, span / 0.5)))
        us = np.linspace(U[deg], U[n + 1], N + 1)
        return np.array([ev(u) for u in us])

    # ---- surfaces
    def surface(self, sref):
        t, v = self.get(sref)
        if t == 'PLANE': o, x, y, z = self.axis2(v[1]); return dict(type='PLANE', o=o, n=z)
        if t in ('CYLINDRICAL_SURFACE', 'CONICAL_SURFACE'):
            o, x, y, z = self.axis2(v[1]); return dict(type=t.split('_')[0], o=o, axis=z)
        return dict(type=t)

    # ---- topology
    def faces_of(self, shell):
        t, v = self.get(shell); return v[1]
    def face(self, fref):
        t, v = self.get(fref)                 # ADVANCED_FACE(name, bounds, surface, same_sense)
        surf = self.surface(v[2]); same = v[3] == '.T.'
        if surf['type'] == 'PLANE' and not same: surf['n'] = -surf['n']
        loops = []
        for b in v[1]:
            bt, bv = self.get(b)               # FACE_OUTER_BOUND / FACE_BOUND (name, loop, orientation)
            lt, lv = self.get(bv[1])
            if lt == 'VERTEX_LOOP': continue
            edges = []
            for oe in lv[1]:
                ot, ov = self.get(oe)          # ORIENTED_EDGE(name, *, *, edge, orient)
                et, ev = self.get(ov[3])       # EDGE_CURVE(name, v1, v2, curve, same_sense)
                p1, p2 = self.pt(ev[1]), self.pt(ev[2])
                pts, info = self.curve_pts(ev[3], p1, p2, ev[4] == '.T.')
                if ov[4] == '.F.':
                    pts = pts[::-1]
                    if info[0] == 'arc': info = info[:4] + (-info[4],) + info[5:]
                edges.append((pts, info, ov[3][1]))
            loops.append(dict(outer=bt == 'FACE_OUTER_BOUND', edges=edges, flip=bv[2] == '.F.'))
        return dict(id=fref[1], surf=surf, loops=loops)

    # ---- colours (STYLED_ITEM -> ... -> COLOUR_RGB), keyed by item id
    def colours(self):
        out = {}
        for n, (t, v) in self.E.items():
            if t != 'STYLED_ITEM': continue
            item = v[2][1] if isinstance(v[2], tuple) else None
            rgb = self._find_rgb(v[1], 0)
            if item and rgb: out[item] = rgb
        return out
    def _find_rgb(self, x, d):
        if d > 40: return None
        if isinstance(x, list):
            for y in x:
                r = self._find_rgb(y, d + 1)
                if r: return r
            return None
        if isinstance(x, tuple) and x[0] == '#':
            t, v = self.get(x)
            if t == 'COLOUR_RGB':
                return '#%02X%02X%02X' % tuple(int(round(c * 255)) for c in v[1:4])
            if t == 'DRAUGHTING_PRE_DEFINED_COLOUR':
                return {'red': '#FF0000', 'green': '#00FF00', 'blue': '#0000FF', 'yellow': '#FFFF00', 'magenta': '#FF00FF',
                        'cyan': '#00FFFF', 'black': '#000000', 'white': '#FFFFFF'}.get(v[0])
            return self._find_rgb(v, d + 1)
        return None

    def solids(self):
        col = self.colours(); out = []
        for n, (t, v) in sorted(self.E.items()):
            if t == 'MANIFOLD_SOLID_BREP':
                out.append(dict(id=n, name=v[0] or f'body{len(out) + 1}', shell=v[1], color=col.get(n), face_ids=[f[1] for f in self.faces_of(v[1])], fcol=col))
        return out


def poly_area(P2):
    x, y = P2[:, 0], P2[:, 1]; return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
