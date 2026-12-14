"""Parse val.py's log and compare S2T/T2S retrieval with Table I of the paper."""
import re
import sys

# Table I (SCA3D): RR@1, RR@5, NDCG@5
PAPER = {"S2T": (27.22, 55.56, 19.04), "T2S": (16.67, 38.90, 28.17)}
TOL = 3.0  # absolute points


def main(log_path):
    with open(log_path, encoding="utf-8") as f:
        text = f.read()
    got = {}
    for key, tag in (("S2T", "Image to text"), ("T2S", "Text to image")):
        hits = re.findall(tag + r": ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)", text)
        if not hits:
            print(f"[demo] no '{tag}' line in {log_path}")
            print("[demo] RESULT: FAIL")
            return 1
        vals = [float(v) for v in hits[-1]]
        got[key] = (vals[0], vals[1], vals[5])
    ok = True
    print("[demo] metric        ours    paper")
    for key, paper in PAPER.items():
        for name, ours, ref in zip(("RR@1", "RR@5", "NDCG@5"), got[key], paper):
            print(f"[demo] {key} {name:7s} {ours:7.2f} {ref:7.2f}")
            ok &= abs(ours - ref) <= TOL
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'} (tolerance {TOL} points)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
