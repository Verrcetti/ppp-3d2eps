"""Minimal DXF R12 writer (LINE / ARC / CIRCLE on named layers) — the company standard for per-part DXF."""
import math, numpy as np
ACI = [(1, (255, 0, 0)), (2, (255, 255, 0)), (3, (0, 255, 0)), (4, (0, 255, 255)), (5, (0, 0, 255)), (6, (255, 0, 255)),
       (7, (0, 0, 0)), (8, (128, 128, 128)), (30, (255, 127, 0)), (14, (127, 0, 0)), (32, (165, 124, 82)), (94, (0, 127, 0)),
       (150, (0, 127, 255)), (210, (255, 0, 191)), (240, (255, 0, 63)), (50, (255, 255, 127)), (90, (63, 255, 63))]
def aci(hexc):
    c = tuple(int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return min(ACI, key=lambda a: sum((x - y) ** 2 for x, y in zip(a[1], c)))[0]
class DXF:
    def __init__(self): self.layers = {}; self.ents = []
    def layer(self, name, hexc): self.layers.setdefault(name, aci(hexc))
    def line(self, a, b, lay): self.ents.append(f"0\nLINE\n8\n{lay}\n10\n{a[0]:.6f}\n20\n{a[1]:.6f}\n30\n0.0\n11\n{b[0]:.6f}\n21\n{b[1]:.6f}\n31\n0.0")
    def circle(self, c, r, lay): self.ents.append(f"0\nCIRCLE\n8\n{lay}\n10\n{c[0]:.6f}\n20\n{c[1]:.6f}\n30\n0.0\n40\n{r:.6f}")
    def arc(self, c, r, a0, a1, lay): self.ents.append(f"0\nARC\n8\n{lay}\n10\n{c[0]:.6f}\n20\n{c[1]:.6f}\n30\n0.0\n40\n{r:.6f}\n50\n{a0:.8f}\n51\n{a1:.8f}")
    def text(self):
        lt = '\n'.join(f"0\nLAYER\n2\n{n}\n70\n0\n62\n{c}\n6\nCONTINUOUS" for n, c in self.layers.items())
        return ("0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n"
                f"0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n{len(self.layers)}\n{lt}\n0\nENDTAB\n0\nENDSEC\n"
                "0\nSECTION\n2\nBLOCKS\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n" + '\n'.join(self.ents) + "\n0\nENDSEC\n0\nEOF\n")

def part_dxf(p):
    d = DXF(); c = p.get('out_color') or p['color']; lay = 'C_' + c[1:]; d.layer(lay, c)
    for L in p['loops']:
        for e in L['edges']:
            q = e[1]
            if e[0] == 'line': d.line(q[0], q[-1], lay)
            elif e[0] == 'arc':
                c, r = e[2], e[3]
                if np.linalg.norm(q[0] - q[-1]) < 1e-6: d.circle(c, r, lay); continue
                ang = lambda v: math.degrees(math.atan2(v[1] - c[1], v[0] - c[0]))
                a0, am, a1 = ang(q[0]), ang(q[len(q) // 2]), ang(q[-1])
                ccw = (am - a0) % 360 < (a1 - a0) % 360
                d.arc(c, r, *((a0, a1) if ccw else (a1, a0)), lay)
            else:
                for a, b in zip(q[:-1], q[1:]): d.line(a, b, lay)
    if p.get('kerf'):
        d.layer('KERF', '#8F6838')
        for q in p['kerf']:
            for a, b in zip(q[:-1], q[1:]): d.line(a, b, 'KERF')
    if p.get('lab'):
        d.layer('LABEL', '#650000')
        for s in p['lab']:
            for a, b in zip(s[:-1], s[1:]): d.line(a, b, 'LABEL')
    if p['cham']:
        cl = 'CHAMFER_EDGE_BLACK' if p.get('red') else 'CHAMFER_EDGE'; d.layer(cl, '#000000' if p.get('red') else '#FF0000')
        for c in p['cham']:
            for a, b in zip(c['pts'][:-1], c['pts'][1:]): d.line(a, b, cl)
    return d.text()
