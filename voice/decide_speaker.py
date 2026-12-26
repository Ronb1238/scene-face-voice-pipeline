"""Decide which speech pieces are his: lips first (when his face is visible), voice otherwise.
Then join his pieces that are < 0.6 s apart into whole lines (smoother voice conversion).
Usage: decide_speaker.py mouth_check.csv out_ranges.txt"""
import sys, csv
inp, out = sys.argv[1:3]
rows = list(csv.DictReader(open(inp, encoding="utf-8")))
him = []
for r in rows:
    a, b, v = float(r["start"]), float(r["end"]), float(r["voice_score"])
    seen = float(r["him_seen"]); hl = float(r["him_lips"]) if r["him_lips"] else None
    ol = float(r["others_lips_max"]) if r["others_lips_max"] else 0.0
    if v >= 0.3: d, why = True, "voice very sure"
    elif seen >= 0.5 and hl is not None:
        if hl <= 0.006: d, why = False, "his lips still"
        elif ol > 1.3 * hl: d, why = False, "someone else's lips move more"
        elif hl >= 0.012: d, why = True, "his lips move"
        elif ol and ol < 0.7 * hl: d, why = True, "his lips move more than others"
        else: d, why = v > 0.1, "lips unclear, voice decides"
    else: d, why = v >= 0.15, "face not visible, voice decides"
    print(f"{int(a // 60)}:{a % 60:05.2f}-{int(b // 60)}:{b % 60:05.2f}  {'HIM ' if d else '----'}  {why}")
    if d: him.append([a, b])
lines = []
for r in him:
    if lines and r[0] - lines[-1][1] < 0.6: lines[-1][1] = r[1]
    else: lines.append(list(r))
open(out, "w").write(",".join(f"{a:.2f}-{b:.2f}" for a, b in lines))
print(f"{len(lines)} lines, {sum(b - a for a, b in lines):.1f} s")
