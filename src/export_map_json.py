"""Export the map data for the results page: one record per station.

Columns: id, name, region (US state / Canadian province code), lat, lon, elev,
p (chance of >= 1 inch of snow on 25 Dec), snow_now (latest report >= 25 mm).
Input: results/preview_map_2026.csv now; results/forecast_map_2026.csv after 21 Dec
(same columns, `p` from the TabPFN-4 forecast). Writes results/map_2026.json.
"""
import json, sys
from pathlib import Path
import pandas as pd

src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/preview_map_2026.csv")
m = pd.read_csv(src)
names = {}
for line in open("data/raw/ghcnd-stations.txt", encoding="latin-1"):
    names[line[0:11].strip()] = (line[38:40].strip(), line[41:71].strip().title(), line[31:37].strip())
recs = []
for r in m.itertuples():
    reg, name, elev = names.get(r.ID, ("", r.ID, ""))
    if not reg:
        continue
    recs.append({"id": r.ID, "n": name, "r": reg, "la": round(r.lat, 3), "lo": round(r.lon, 3),
                 "e": round(float(elev)) if elev not in ("", "-999.9") else None,
                 "p": round(float(r.p), 3), "k": int(round(r.p * r.n)), "c": int(r.n), "s": int((r.v or 0) >= 25) if pd.notna(r.v) else 0})
out = {"kind": "preview" if "preview" in src.name else "forecast", "stations": recs}
Path("results/map_2026.json").write_text(json.dumps(out, separators=(",", ":")))
print(len(recs), "stations;", len({x['r'] for x in recs}), "regions")
