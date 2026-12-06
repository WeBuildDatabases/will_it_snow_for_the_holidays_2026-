"""US state and Canadian province outlines for the results-page map.
Source: Natural Earth 1:50m admin-1 states/provinces (public domain).
Writes site/borders.json: {code: [[ [lon,lat], ... ], ...]} (rings, rounded)."""
import json, sys
src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ne/adm1.geojson"
g = json.load(open(src))
out = {}
def ring(r, step):
    pts = [[round(x, 2), round(y, 2)] for x, y in r[::step]]
    return pts if len(pts) >= 3 else None
for f in g["features"]:
    p = f["properties"]
    if p.get("iso_a2") not in ("US", "CA"):
        continue
    code = (p.get("postal") or "").upper()
    if not code:
        continue
    geom = f["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    rings = []
    for poly in polys:
        outer = poly[0]
        step = 1 if len(outer) < 200 else 2
        r = ring(outer, step)
        if r:
            rings.append(r)
    out[code] = rings
json.dump(out, open("site/borders.json", "w"), separators=(",", ":"))
print(len(out), sorted(out))
