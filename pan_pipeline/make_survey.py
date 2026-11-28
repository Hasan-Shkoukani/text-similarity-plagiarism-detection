"""Per-participant survey assignments with overlap.

Every participant gets --shared common pairs (rated by everyone -> Fleiss kappa) plus a rotating slice of the rest
(each pair gets rated by several people when participants*per-participant > pool). Gold labels are NOT written to the
assignment files. Outputs per participant: CSV (paste into Google Forms/Qualtrics) and a standalone HTML form.
"""
import argparse, json, random
from pathlib import Path
import pandas as pd

LABELS = ["plagiarized", "paraphrased", "unrelated"]
HTML = """<!doctype html><meta charset=utf-8><title>Text pair survey</title>
<style>body{font:16px sans-serif;max-width:800px;margin:2em auto;padding:0 1em}.p{border:1px solid #ccc;padding:1em;margin:1em 0}
.t{background:#f5f5f5;padding:.5em;margin:.4em 0}</style>
<h2>Text pair survey (participant __PID__)</h2>
<p>For each pair, choose how Text B relates to Text A:<br><b>plagiarized</b> = verbatim/near-verbatim copy;
<b>paraphrased</b> = same content, reworded; <b>unrelated</b> = different content.</p>
<div id=f></div><button onclick=done()>Finish and download responses</button>
<script>
const P=__DATA__, L=__LABELS__, start=Date.now();
document.getElementById('f').innerHTML=P.map((p,i)=>`<div class=p><b>${i+1}.</b><div class=t><b>A:</b> <span id=a${i}></span></div>
<div class=t><b>B:</b> <span id=b${i}></span></div>${L.map(l=>`<label><input type=radio name=q${i} value=${l}> ${l}</label> `).join('')}</div>`).join('');
P.forEach((p,i)=>{document.getElementById('a'+i).textContent=p.text_a;document.getElementById('b'+i).textContent=p.text_b});
function done(){const s=Math.round((Date.now()-start)/1000);let rows=['participant_id,pair_id,label,seconds'];
for(let i=0;i<P.length;i++){const c=document.querySelector(`input[name=q${i}]:checked`);if(!c){alert('Answer pair '+(i+1));return}
rows.push(['__PID__',P[i].pair_id,c.value,s].join(','))}
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\\n')],{type:'text/csv'}));a.download='responses___PID__.csv';a.click()}
</script>"""

GS = """// Google Apps Script: script.google.com > New project > paste > Run createForms. Creates one Form per version.
const DATA = __DATA__;
function createForms() {
  for (const [ver, items] of Object.entries(DATA)) {
    const form = FormApp.create('Text pair survey - version ' + ver);
    form.setDescription('For each pair, decide how Text B relates to Text A. plagiarized = verbatim/near-verbatim copy; ' +
      'paraphrased = same content, reworded; unrelated = different content.');
    for (const it of items) {
      form.addMultipleChoiceItem().setTitle('[' + it.pair_id + '] Text A: ' + it.text_a + '\\n\\nText B: ' + it.text_b)
        .setChoiceValues(['plagiarized', 'paraphrased', 'unrelated']).setRequired(true);
    }
    Logger.log(ver + ': ' + form.getPublishedUrl());
  }
}
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs.csv")
    ap.add_argument("--outdir", default="survey")
    ap.add_argument("--participants", type=int, default=0)
    ap.add_argument("--single", type=int, default=0, help="ONE fixed form: N balanced pairs, same for everyone (writes survey_form.json)")
    ap.add_argument("--per-participant", type=int, default=24)
    ap.add_argument("--shared", type=int, default=6, help="pairs rated by ALL participants")
    ap.add_argument("--pool", type=int, default=90, help="use only this many pairs (balanced) so each is rated by several people")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    df = pd.read_csv(a.pairs)
    if a.single:
        n, r = divmod(a.single, 3)
        pick = [p for i, l in enumerate(LABELS) for p in df[df.label == l].sample(n + (i < r), random_state=a.seed).pair_id]
        rng.shuffle(pick)
        q = df.set_index("pair_id").loc[pick, ["text_a", "text_b"]].reset_index()
        form = dict(title="Text pair survey", instructions="Read each pair of texts. Is Text B copied from Text A, reworded from Text A, or about something different?",
                    options=[dict(answer="Copied", meaning="Text B is the same as Text A, or almost the same", maps_to="plagiarized"),
                                     dict(answer="Reworded", meaning="Text B says the same thing as Text A, but in different words", maps_to="paraphrased"),
                                     dict(answer="Different", meaning="Text B is about something else", maps_to="unrelated")],
                    questions=[dict(question_no=i + 1, label=f"[{r.pair_id}] Pair {i + 1}", text_a=r.text_a, text_b=r.text_b)
                               for i, r in q.iterrows()])
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        Path(a.outdir, "survey_form.json").write_text(json.dumps(form, indent=2, ensure_ascii=False))
        print(f"wrote {a.outdir}/survey_form.json: {len(q)} fixed questions", df.set_index('pair_id').label[pick].value_counts().to_dict())
        raise SystemExit
    by = {l: df[df.label == l].pair_id.tolist() for l in LABELS}
    for l, v in by.items():
        rng.shuffle(v); by[l] = v[:a.pool // 3]
    # interleave labels so every consecutive chunk is label-balanced
    order = [p for grp in zip(*by.values()) for p in grp] + [p for v in by.values() for p in v[min(map(len, by.values())):]]
    shared, rest = order[:a.shared * 1], order[a.shared:]
    k = a.per_participant - a.shared
    assert k > 0 and len(rest) >= k, "not enough pairs for --per-participant/--shared"
    idx = df.set_index("pair_id")
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for i in range(a.participants):
        mine = shared + [rest[(i * k + j) % len(rest)] for j in range(k)]  # rotating slice => overlap between neighbours
        rng.shuffle(mine)
        for p in mine:
            counts[p] = counts.get(p, 0) + 1
        sub = idx.loc[mine, ["text_a", "text_b"]].reset_index()
        pid = f"P{i + 1:02d}"
        sub.insert(0, "item_no", range(1, len(sub) + 1))
        sub.to_csv(out / f"assignment_{pid}.csv", index=False)
        (out / f"form_{pid}.html").write_text(HTML.replace("__PID__", pid).replace("__LABELS__", json.dumps(LABELS))
            .replace("__DATA__", json.dumps(sub.to_dict("records")).replace("</", "<\\/")))
    forms = {f.stem[11:]: pd.read_csv(f).to_dict("records") for f in sorted(out.glob("assignment_*.csv"))}
    (out / "create_forms.gs").write_text(GS.replace("__DATA__", json.dumps(forms)))
    md = ["# Survey questions (one section = one form version; copy each into its own Tally form)\n",
          "**Intro text for every form:** For each pair, decide how Text B relates to Text A.\n\n- **Plagiarized**: Text B is a verbatim or near-verbatim copy of Text A.\n- **Paraphrased**: Text B says the same thing in different words.\n- **Unrelated**: the two passages are about different content.\n"]
    for ver, items in forms.items():
        md.append(f"\n---\n\n# Form version {ver}\n")
        for n, it in enumerate(items, 1):
            md.append(f"### [{it['pair_id']}] Pair {n}\n\n**Text A:** {it['text_a']}\n\n**Text B:** {it['text_b']}\n\nOptions (multiple choice, required): plagiarized / paraphrased / unrelated\n")
    (out / "tally_questions.md").write_text("\n".join(md))
    c = pd.Series(counts)
    print(f"{a.participants} participants x {a.per_participant} pairs; raters per pair: min {c.min()} max {c.max()}; "
          f"files in {out}/\nCollect responses as long CSV: participant_id,pair_id,label,seconds (seconds = participant's total time)")
