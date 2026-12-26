"""Turn the user's rough times (whole seconds) into exact speech ranges.
A speech piece (from find_speaker's *_chunks.csv) is his if at least half of it falls inside the user's time
(widened 0.3 s before and to the end of the last second, because '19-19' means 'somewhere in second 19').
Pieces of his that are < 0.6 s apart are joined into one line.
Usage: snap_times.py chunks.csv "0-6,9-14,1:20-1:21,..." out_ranges.txt"""
import sys, csv
chunks_p, times, out_p = sys.argv[1:4]
def sec(t):
    p = t.strip().split(":"); return float(p[0]) * 60 + float(p[1]) if len(p) == 2 else float(p[0])
user = [(sec(a), sec(b)) for a, b in (x.split("-") for x in times.split(","))]
chunks = [(float(r["start"]), float(r["end"])) for r in csv.DictReader(open(chunks_p, encoding="utf-8"))]
his = []
for a, b in chunks:
    hit = next(((s, e) for s, e in user if min(b, e + 1.0) - max(a, s - 0.3) >= 0.5 * (b - a)), None)
    if hit: his.append([a, b])
    print(f"{a:7.2f}-{b:7.2f}  {'HIM' if hit else '-'}")
lines = []
for r in his:
    if lines and r[0] - lines[-1][1] < 0.6: lines[-1][1] = r[1]
    else: lines.append(r)
open(out_p, "w").write(",".join(f"{a:.2f}-{b:.2f}" for a, b in lines))
for s, e in user:
    got = [f"{a:.2f}-{b:.2f}" for a, b in lines if a < e + 1.5 and b > s - 0.5]
    print(f"your {int(s//60)}:{s%60:02.0f}-{int(e//60)}:{e%60:02.0f} -> " + (", ".join(got) or "NO SPEECH FOUND"))
