"""Blind artist ranking: shuffle clips from all methods, rank without knowing which is which.

    python -m animate.evaluation.blind_rank make --batch-dir $ANIMATE_ROOT/outputs/eval_test --out blind_test
    # copy outputs/eval/blind_test/ to your laptop, open index.html, rank, click "Download results"
    python -m animate.evaluation.blind_rank score --dir $ANIMATE_ROOT/outputs/eval/blind_test --results results.json

`make` writes key.json (which letter is which variant) next to the page. Don't open it before ranking.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from animate.common.config import load_config
from animate.common.jsonl import write_json
from animate.infer.pick_sheet import load_jobs

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind Ranking</title>
<style>
:root{{--bg:#fafaf7;--fg:#111;--muted:#666;--card:#fff;--line:#ddd}}
@media (prefers-color-scheme: dark){{:root{{--bg:#151515;--fg:#eee;--muted:#999;--card:#1f1f1f;--line:#333}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif;margin:0;padding:16px;max-width:1400px;margin:auto}}
.group{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:14px 0}}
.clips{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px}}
video{{width:100%;background:#fff;border-radius:6px}}
label{{display:flex;gap:6px;align-items:center;margin-top:4px}} .muted{{color:var(--muted)}}
button{{font:inherit;padding:8px 14px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}}
.bar{{position:sticky;top:0;background:var(--bg);padding:8px 0;display:flex;gap:10px;align-items:center;z-index:1}}
</style></head><body>
<h1>Blind ranking</h1>
<p class="muted">For each group, rank the clips 1 = best. Judge whether it looks like <b>your hand</b> from first frame to last, and whether the motion is good. Answers save in this browser as you go.</p>
<div class="bar"><button id="dl">Download results</button><span id="progress" class="muted"></span></div>
{groups}
<script>
const KEY='blind-rank-{token}';
let ans={{}};try{{ans=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{}}
const sels=[...document.querySelectorAll('select')];
function prog(){{const n=sels.filter(s=>s.value).length;document.getElementById('progress').textContent=n+' / '+sels.length+' ranked'}}
sels.forEach(s=>{{const g=s.dataset.g,c=s.dataset.c;if(ans[g]&&ans[g][c])s.value=ans[g][c];
s.addEventListener('change',()=>{{ans[g]=ans[g]||{{}};ans[g][c]=s.value;try{{localStorage.setItem(KEY,JSON.stringify(ans))}}catch(e){{}};prog()}})}});
prog();
document.getElementById('dl').onclick=()=>{{const b=new Blob([JSON.stringify(ans,null,2)],{{type:'application/json'}});
const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='results.json';a.click()}};
</script></body></html>"""


def make(batch_dirs: list[Path], out: Path, seed: int = 0) -> Path:
    groups: dict[str, dict[str, dict]] = defaultdict(dict)
    for bd in batch_dirs:
        for j in load_jobs(bd):
            g = f"{j.get('drawing')}__p{j.get('prompt_index')}__s{j.get('seed')}"
            groups[g][j.get("variant")] = j
    groups = {g: v for g, v in groups.items() if len(v) >= 2}
    if not groups:
        raise SystemExit("need at least two variants per drawing/prompt/seed")
    rng = random.Random(seed)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    key: dict[str, dict[str, str]] = {}
    blocks = []
    order = list(groups)
    rng.shuffle(order)
    for gi, g in enumerate(order):
        variants = list(groups[g])
        rng.shuffle(variants)
        gid = f"g{gi:03d}"
        key[gid] = {"group": g}
        cells = []
        for ci, v in enumerate(variants):
            letter = chr(ord("A") + ci)
            key[gid][letter] = v
            fn = f"clips/{gid}_{letter}.mp4"
            shutil.copy(groups[g][v]["_dir"] / "clip.mp4", out / fn)
            opts = "".join(f'<option value="{r}">{r}</option>' for r in range(1, len(variants) + 1))
            cells.append(f'<div><video src="{fn}" controls loop muted playsinline preload="metadata"></video>'
                         f'<label>{letter} — rank <select data-g="{gid}" data-c="{letter}"><option value=""></option>{opts}</select></label></div>')
        prompt = html.escape(str(groups[g][variants[0]].get("prompt", "")))
        blocks.append(f'<div class="group"><b>{gid}</b> <span class="muted">{prompt}</span><div class="clips">{"".join(cells)}</div></div>')
    (out / "index.html").write_text(PAGE.format(groups="\n".join(blocks), token=out.name))
    write_json(out / "key.json", key)
    return out


def score(d: Path, results: Path) -> dict:
    key = json.loads((d / "key.json").read_text())
    res = json.loads(results.read_text())
    ranks: dict[str, list[int]] = defaultdict(list)
    firsts: dict[str, int] = defaultdict(int)
    for gid, picks in res.items():
        for letter, r in picks.items():
            if not r:
                continue
            v = key[gid][letter]
            ranks[v].append(int(r))
            if int(r) == 1:
                firsts[v] += 1
    table = {v: {"mean_rank": sum(rs) / len(rs), "n": len(rs), "ranked_first": firsts[v]} for v, rs in ranks.items()}
    return dict(sorted(table.items(), key=lambda kv: kv[1]["mean_rank"]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--config", default="configs/eval.yaml")
    mk.add_argument("--batch-dir", type=Path, action="append", required=True)
    mk.add_argument("--out", required=True, help="name under outputs/eval/")
    mk.add_argument("--seed", type=int, default=0)
    sc = sub.add_parser("score")
    sc.add_argument("--dir", type=Path, required=True)
    sc.add_argument("--results", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "make":
        cfg = load_config(args.config)
        out = make(args.batch_dir, Path(cfg["paths"]["outputs"]) / "eval" / args.out, args.seed)
        print(f"open {out / 'index.html'} (key.json is the answer key; don't peek)")
    else:
        for v, s in score(args.dir, args.results).items():
            print(f"{v:30s} mean rank {s['mean_rank']:.2f}  ranked first {s['ranked_first']}/{s['n']}")


if __name__ == "__main__":
    main()
