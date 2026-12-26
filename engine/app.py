"""PPP.Mass entry points for the app (Pyodide worker)."""
import json, math, numpy as np
import mass, check_mass

_S = {}

def _j(o): return json.dumps(o, ensure_ascii=False, separators=(',', ':'))

def open_job(data, fname):
    try:
        J = mass.open_job(bytes(data), fname)
        if not J['mats']: return _j(dict(ok=False, error='ไม่พบชิ้นงานในไฟล์'))
        _S.clear(); _S['job'] = J
        mats = []
        for w, m in J['mats'].items():
            area = sum(p['area'] for p in m['parts'])
            mats.append(dict(wood=w, wood_txt=mass.WOODTXT(w), thick=m['thick'], sheets=len(m['sheets']), parts=len(m['parts']),
                             cham=sum(1 for p in m['parts'] if p['has_r45']), colors=sorted(m['colors']),
                             util=round(100 * area / (len(m['sheets']) * mass.SW * mass.SH), 1)))
        return _j(dict(ok=True, base=J['base'], mats=mats, notes=J['notes']))
    except ValueError as e:
        return _j(dict(ok=False, error=str(e)))

def set_orient(o):
    mass.ORIENT = o if o in ('v', 'h') else 'auto'
    return _j(dict(ok=True, orient=mass.ORIENT))

def table_row(n):
    J = _S['job']; P = mass.plan(J, int(n), full=False)
    tot = sum(p['nsheets'] for p in P)
    area = sum(sum(q['area'] for q in J['mats'][p['wood']]['parts']) * int(n) for p in P)
    return _j(dict(n=int(n), total=tot, util=round(100 * area / (tot * mass.SW * mass.SH), 1),
                   per=[dict(wood=p['wood'], nsheets=p['nsheets'], util=round(100 * p['util'], 1)) for p in P]))

def _pv(items, W, H):
    out = []
    for it in items:
        p = np.asarray(it['pts'])
        if len(p) > 300:                        # thin for the screen but keep both ends (striding dropped the last stretch)
            from shapely.geometry import LineString
            tol = 0.1
            while True:
                q = np.asarray(LineString(p).simplify(tol, preserve_topology=False).coords)
                if len(q) <= 300 or tol > 2: break
                tol *= 2
            p = q
        out.append(dict(c=it['rgb'] or '#000000', p=np.round(p, 1).ravel().tolist()))
    return dict(W=W, H=H, d=out)

def make(n):
    try:
        J = _S['job']; n = int(n)
        P = mass.plan(J, n, full=True)
        data, frames = mass.write_eps(J, P, n)
        R = check_mass.check(J, P, data, n)
        out = [_S['parts'][k] for k in _S.get('out', [])]
        if out:                                  # checked without them, saved with them (after the boards)
            data, frames = mass.write_eps(J, P, n, extra=[(p['size'][0], p['size'][1], toeps.part_objs(p, 0, 0)) for p in out])
            R['notes'] = list(R['notes']) + [f'แยกไว้นอกแผ่น {len(out)} ชิ้น (ยาวเกิน 2390 มม.): ' + ', '.join(((p.get('label') or '') + ' ' + p['name']).strip() for p in out)]
        _S['eps'] = data
        sheets = []; num = 0
        for p in P:
            for s in p['sheets']:
                num += 1
                items = mass.sheet_items(s)
                W, H = (s['src']['W'], s['src']['H']) if s['kind'] == 'orig' else (mass.SW, mass.SH)
                sheets.append(dict(no=num, wood=p['wood'], wood_txt=mass.WOODTXT(p['wood']), count=s['count'], cham=s['cham'],
                                   kind=s['kind'], util=round(100 * s['area'] / (W * H), 1),
                                   parts=(len(s['place']) if s['kind'] == 'new' else sum(1 for q in J['mats'][p['wood']]['parts'] if q['sheet'] == s['src']['index'])),
                                   pv=_pv(items, W, H)))
        mats = [dict(wood=p['wood'], wood_txt=mass.WOODTXT(p['wood']), nsheets=p['nsheets'], orig=p['orig'], kept=p['kept'],
                     util=round(100 * p['util'], 1), parts=p['nparts']) for p in P]
        return _j(dict(ok=not R['errors'], n=n, mats=mats, sheets=sheets, errors=R['errors'], notes=R['notes'],
                       total=sum(p['nsheets'] for p in P), size=len(data)))
    except ValueError as e:
        s = str(e)
        for k, nm in (_S.get('kname') or {}).items():
            if s.endswith(': ' + str(k)): s = s[:-len(str(k))] + nm
        return _j(dict(ok=False, error=s, errors=[s]))
    except Exception as e:                      # geometry library hiccup: report instead of crashing the worker
        msg = 'คำนวณไม่สำเร็จ (' + type(e).__name__ + ') — ลองจำนวนชุดอื่น หรือส่งไฟล์ให้ผู้ดูแลตรวจ'
        return _j(dict(ok=False, error=msg, errors=[msg]))

def last_eps():
    return _S.get('eps', b'')

# ================================================================ PPP.Flat: STEP -> one set -> (Mass engine)
import flat2, label as labelmod, toeps, dxfw, eps as epsmod, io, zipfile, os, re
_G = None
def _glyphs():
    global _G
    if _G is None:
        raw = json.load(open(os.path.join(os.path.dirname(__file__), 'glyphs.json')))
        _G = {k: dict(w=v['w'], strokes=[np.array(s).reshape(-1, 2) for s in v['s']]) for k, v in raw.items()}
    return _G

def _rgb(h): return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))

def _wood(p):
    w = epsmod.guess_wood(_rgb(p['color'])) if p['color'] else None
    return (w[0], w[1]) if w else (None, None)

def _thin_list(p, cap=200):
    from shapely.geometry import LineString
    p = np.asarray(p)
    if len(p) > cap:
        tol = 0.2
        while True:
            q = np.asarray(LineString(p).simplify(tol, preserve_topology=False).coords)
            if len(q) <= cap or tol > 4: break
            tol *= 2
        p = q
    return np.round(p, 1).ravel().tolist()

STD = {'MDF6': '#57D669', 'MDF4': '#0A7DB5', 'MDF9': '#FF0000', 'PLY9': '#FF8C00', 'PLY5': '#FF00FF', 'กระดาษอัด2.5': '#663333'}

def _fit(p):
    """does the part fit a 1219 x 2420 sheet with the standard clearances? ('ok'|'tight'|'big', text)"""
    try:
        loops = [np.asarray(L['pts'], float)[:, :2] for L in p['loops']]
        outer = max(loops, key=lambda q: np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
        ch = [np.asarray(c['pts'], float)[:, :2] for c in p['cham']]
        q = dict(outline=outer, cham=np.vstack(ch) if ch else None)
        f = mass.fits(q)
        if f == 'ok': return f, None
        W, H = mass.SW - 2 * mass.INSET, mass.SH - 2 * mass.INSET
        fp = min((mass.footprint(q, r) for r in (0, 90)), key=lambda t: max(t['w'] - W, t['h'] - H))
        L = max(np.ptp(outer[:, 0]), np.ptp(outer[:, 1])); need = max(fp['w'] + 2 * mass.INSET, fp['h'] + 2 * mass.INSET)
        over = need - mass.SH if fp['h'] > H else need - mass.SW
        ov = f'เกินแผ่นไป {over:.1f} มม.' if over >= 0.05 else 'เท่ากับแผ่นพอดี ไม่เหลือที่เผื่อเลย'
        if f == 'tight':
            return f, (f'ชิ้นยาว {L:.1f} มม. · เส้น R45 วิ่งเกือบสุดชิ้น ปลายเส้นต้องห่างขอบแผ่น 30 มม. ทั้งสองปลาย '
                       f'รวมต้องใช้ {need:.1f} มม. {ov}')
        return f, f'ชิ้นใหญ่เกินแผ่น 1219 × 2420 (รวมระยะขอบแล้วต้องใช้ {need:.0f} มม.) — จัดลงแผ่นไม่ได้'
    except Exception:
        return 'ok', None

def open_step(data, fname):
    try:
        text = bytes(data).decode('latin-1')
        if 'ISO-10303-21' not in text[:200]: return _j(dict(ok=False, error='ไฟล์นี้ไม่ใช่ STEP (.step / .stp)'))
        M = flat2.stepread.Model(text); bodies = M.solids(); parts, errs = [], []
        for b in bodies:
            try: q = flat2.body_part(M, b); q['_body'] = b; q['side'] = 1; parts.append(q)
            except Exception as e: errs.append((b['name'], str(e)))
        _S.clear(); _S['M'] = M; _S['name'] = re.sub(r'\.(step|stp)$', '', fname, flags=re.I)
        ok, skip = [], []
        for p in parts:
            if not p['flat']: skip.append(dict(name=p['name'], why='ชิ้นไม่แบน — คลี่ไม่ได้')); continue
            if not p['color']: p['color'] = '#808080'
            w, t = _wood(p); p['wood'], p['wthick'] = w, t; p['red'] = w == 'MDF9'
            ok.append(p)
        for n, e in errs: skip.append(dict(name=n, why='อ่านไม่ได้: ' + e))
        _S['parts'] = ok
        C = np.mean([p['centroid'] for p in ok], axis=0)
        for p in ok:                       # which side faces away from the model centre (show face 'outside')
            v = p['centroid'] - C; d = float(p['n'] @ v); L = float(np.linalg.norm(v)) or 1
            p['out_side'] = 1 if d >= 0 else -1; p['amb'] = (not p['chamfer']) and not p.get('curved') and abs(d) / L < 0.25
        rows = []; _S['fit'] = {}
        for i, p in enumerate(ok):
            fit, fitmsg = _fit(p); _S.setdefault('fit', {})[i] = fit
            warn = None
            if p['wood'] is None: warn = 'สีนี้ไม่อยู่ในมาตรฐาน — ไม่รู้ว่าเป็นไม้อะไร'
            elif p['wthick'] and abs(p['wthick'] - p['th']) > 0.6: warn = f'สีบอก {p["wood"]} ({p["wthick"]:g} มม.) แต่ชิ้นหนา {p["th"]:g} มม.'
            outline = [_thin_list(L['pts']) for L in p['loops']]
            rows.append(dict(i=i, name=p['name'], color=p['color'], wood=p['wood'], th=p['th'], r45=p['chamfer'], kerf=bool(p.get('curved')), out=p['out_side'], amb=p['amb'],
                             w=round(p['size'][0], 1), h=round(p['size'][1], 1), warn=warn, pv=outline, bad=p.get('thick_warn'), inner=bool(p.get('skin_inner')), fit=fit, fitmsg=fitmsg,
                             cham=[_thin_list(c['pts']) for c in p['cham']], kf=[_thin_list(k) for k in p.get('kerf', [])]))
        if not ok: return _j(dict(ok=False, error='ไม่พบชิ้นงานแบนในไฟล์', skip=skip))
        return _j(dict(ok=True, name=_S['name'], parts=rows, skip=skip))
    except Exception as e:
        return _j(dict(ok=False, error='อ่านไฟล์ STEP ไม่ได้ (' + type(e).__name__ + ': ' + str(e)[:120] + ')'))

def set_labels(js):
    """js: {"labels":[text or "" per part]} -> place labels, build the one-set EPS and open it as a Mass job"""
    try:
        q = json.loads(js); L = q['labels']; G = _glyphs(); miss = []
        sides = q.get('sides') or [1] * len(_S['parts']); usetext = q.get('text', True)
        for k, (p, sd) in enumerate(zip(_S['parts'], sides)):
            if not p['chamfer'] and not p.get('curved') and sd != p['side']:          # look at the part from its show face
                keep = {x: p[x] for x in ('_body', 'out_side', 'amb', 'wood', 'wthick', 'red', 'color')}
                np_ = flat2.body_part(_S['M'], p['_body'], sd); np_.update(keep); np_['side'] = sd
                _S['parts'][k] = np_
        woods = q.get('woods') or {}
        for p in _S['parts']:                      # chosen wood -> standard colour of that wood (company palette)
            w = woods.get(p['color'])
            p['out_color'] = STD.get(w, p['color']) if w else p['color']
            p['red'] = (w or p['wood']) == 'MDF9'
        for p, t in zip(_S['parts'], L):
            t = re.sub(r'[^A-Z0-9]', '', (t or '').upper()) if usetext else ''
            p['label'] = t; p['lab'] = None
            if t:
                s, h, rot = labelmod.place(p, G, t)
                if s is None: miss.append(p['name'])
                p['lab'] = s
        excl = set(q.get('excl') or []); _S['excl'] = excl           # parts the user left out (e.g. acrylic, cut elsewhere)
        # parts longer than a board allows (2420 - 15 - 15 = 2390, or wider than 1189) are not arranged: they go
        # outside the boards in the EPS and stay in the DXF zip (user 26/12/2569)
        _S['out'] = [k for k in range(len(_S['parts'])) if k not in excl and (_S.get('fit') or {}).get(k) == 'big']
        use = [k for k in range(len(_S['parts'])) if k not in excl and k not in _S['out']]
        if not use: return _j(dict(ok=False, error='ไม่มีชิ้นงานที่ลงแผ่นได้ — ต้องเลือกใช้อย่างน้อย 1 ชิ้น'))
        data = toeps.build([_S['parts'][k] for k in use], _S['name'])
        _S['one'] = data
        J = mass.open_job(data, _S['name'] + '.eps')
        relax = set(q.get('relax') or []); _S['kname'] = {}
        for m in J['mats'].values():
            for mp in m['parts']:
                f = int(str(mp['key']).split(':')[0]) - 1          # frame number in the EPS -> part index
                k = use[f] if 0 <= f < len(use) else -1
                if 0 <= k < len(_S['parts']):
                    _S['kname'][mp['key']] = _S['parts'][k]['name']
                    if k in relax: mp['relax'] = True
        for m in J['mats'].values(): m['sheets'] = m['sheets'] * 999       # one part per input frame: always repack
        _S['job'] = J
        mats = [dict(wood=w, wood_txt=mass.WOODTXT(w), thick=m['thick'], parts=len(m['parts']),
                     cham=sum(1 for p in m['parts'] if p['has_r45']), colors=sorted(m['colors'])) for w, m in J['mats'].items()]
        return _j(dict(ok=True, base=J['base'], mats=mats, nolabel=miss))
    except Exception as e:
        return _j(dict(ok=False, error='จัดเตรียมชิ้นงานไม่สำเร็จ (' + type(e).__name__ + ': ' + str(e)[:120] + ')'))

def dxf_zip():
    b = io.BytesIO(); z = zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED)
    aside = set(_S.get('excl') or ()) | set(_S.get('out') or ())
    for k, p in enumerate(_S['parts']):
        nm = re.sub(r'[^A-Za-z0-9 ._-]', '_', p['name'])
        fn = (p['label'] + ' ' if p.get('label') else '') + nm + (' R45' if p['chamfer'] else '') + ('_FLAT_KERF' if p.get('curved') else '') + '.dxf'
        z.writestr(('ไม่ได้จัดลงแผ่น/' if k in aside else '') + fn, dxfw.part_dxf(p))
    z.close(); return b.getvalue()

def one_set_eps(): return _S.get('one', b'')
