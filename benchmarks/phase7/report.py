"""Summarize P7 JSON. Never include game text in tracked results."""
import csv
from math import ceil
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parents[2]/"outputs/phase7"
REVS = ("b7a7342","e40365e","89bb211")
DATA = Path(__file__).with_name("data")
DATA.mkdir(exist_ok=True)
partial = "--partial" in sys.argv


def quant(values,p):
    return round(sorted(values)[ceil(p*len(values))-1],4) if values else ""


def write(file,columns,rows):
    with (DATA/file).open("w",encoding="utf8",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(columns.split())
        w.writerows(rows)


def main():
    names = sorted({p.name for r in REVS for p in (OUT/r).glob("*.json")})
    if not partial:
        # Seven microbenchmarks x three profiles, three OCR sizes,
        # two locator schedules and 21 real translation scenarios.
        assert len(names) == 47, names
    timings, parity, memory, changes = [], [], [], []
    examples = []
    for name in names:
        files = [OUT/r/name for r in REVS]
        if not all(f.exists() for f in files):
            if partial:
                continue
            raise ValueError(name)
        groups = [json.loads(f.read_text("utf8")) for f in files]
        key = files[0].stem
        warmup = 2 if any(s in key for s in ("-screen-","-vision-","-hook-")) else 0
        if warmup:
            for rev, group in zip(REVS,groups):
                memory.append([key,rev,round(group[0]["total"],2),group[1]["rss"],group[-1]["rss"],
                               group[1]["gpu"],group[-1]["gpu"],group[-1].get("engine","")])
        same = blanks = 0
        for i, triple in enumerate(zip(*groups,strict=True)):
            a,b,c = [r["output"] for r in triple]
            same += a == b == c
            if warmup and i < 12:
                examples.append([key,i,triple[2].get("input",""),a == b == c,json.dumps(c,ensure_ascii=False)])
            if a != b or a != c:
                changes.append([key,i,a,b,c])
            if "-vision-" in key:
                blanks += not c[1]
                assert len({tuple(r["shape"]) for r in triple}) == 1
            elif "-screen-" in key or "-hook-" in key:
                blanks += any(not line[1] for line in c)
            if "-screen-" in key:
                assert all(r["input"] == r["output"][0][0] for r in triple), (key,i)
        parity.append([key,len(groups[0]),same,blanks,sum(r.get("count",0) for r in groups[-1])])
        for rev, group in zip(REVS,groups):
            hot = group[warmup:]
            vals = [r["total"] for r in hot]
            first = [r["first"] for r in hot if r.get("first") is not None]
            counts = [sum(r.get(k,0) for r in hot) for k in ("calls","retries","cache","det","rec","ocrCalls","translateCalls","previous_polls")]
            if "-vision-" in key:
                counts[3] = ""
            timings.append([key,rev,len(hot),quant(vals,.5),quant(vals,.95),round(sum(vals),3),
                            len(first),quant(first,.5),quant(first,.95),*counts])
    write("examples.csv","case index rendered identical final_output",examples)
    if not partial:
        stress = []
        for rev in REVS:
            for row in json.loads((OUT/f"stress-{rev}.json").read_text()):
                stress.append([rev,*row])
        write("stress.csv","revision iterations rss_mib score_entries",stress)
    write("timing.csv","case revision n p50 p95 total first_n first50 first95 calls retries cache det rec ocrCalls translateCalls previous_polls",timings)
    write("parity.csv","case n identical empty_final regions",parity)
    write("memory.csv","case revision first_total rss_after2 rss_end gpu_after2 gpu_end engine",memory)
    (OUT/"changes.txt").write_text(json.dumps(changes,ensure_ascii=False,indent=1),encoding="utf8")
    for a,b,c in zip(timings[::3],timings[1::3],timings[2::3]):
        print(a[0],*[f"{r[3]}/{r[4]}" for r in (a,b,c)])
    print("Differences",len(changes),"blanks or unequal", [r for r in parity if r[1]!=r[2] or r[3]])


if __name__ == "__main__":
    main()
