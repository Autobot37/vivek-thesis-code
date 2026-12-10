"""Fill the thesis with real numbers: reads train_log.json / eval_report.json / train.jsonl and writes thesis/generated/*.

  python thesis/make_results.py        (run from the student-assistant folder)
Before: modal volume get study-assistant-vol train.jsonl train.jsonl --force
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
from common import SHORT_SYSTEM, TEACHER_SYSTEM  # noqa: E402

ASCII = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "•": "-", " ": " "}


def ascii_clean(s: str) -> str:
    for k, v in ASCII.items():
        s = s.replace(k, v)
    return s.encode("ascii", "ignore").decode()


def tex(s: str) -> str:
    s = ascii_clean(s)
    for k, v in {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.items():
        s = s.replace(k, v)
    return s


(OUT / "short_prompt.txt").write_text(ascii_clean(SHORT_SYSTEM), encoding="utf-8")
(OUT / "teacher_prompt.txt").write_text(ascii_clean(TEACHER_SYSTEM), encoding="utf-8")

macros, flags = [], []


def load(name):
    p = ROOT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def jsonl(name):
    p = ROOT / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


train = jsonl("train.jsonl")
if train:
    macros.append(rf"\newcommand{{\NTrain}}{{{len(train)}}}")

tl = load("train_log.json")
if tl:
    macros += [
        rf"\renewcommand{{\NTrain}}{{{tl['examples']}}}",
        rf"\renewcommand{{\TrainSeconds}}{{{tl['train_seconds']}}}",
        rf"\renewcommand{{\FinalLoss}}{{{tl['final_train_loss']:.3f}}}",
        rf"\renewcommand{{\NEpochs}}{{{tl['epochs']}}}",
        r"\renewcommand{\TrainableParams}{" + f"{tl['trainable_params']:,}".replace(",", "{,}") + "}",
        r"\renewcommand{\TotalParams}{" + f"{tl['total_params']:,}".replace(",", "{,}") + "}",
    ]
    pts = [(h["step"], h["loss"]) for h in tl.get("loss_history", []) if "loss" in h]
    if len(pts) > 1:
        with open(OUT / "loss.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "loss"])
            w.writerows(pts)
        flags.append(r"\HasLosstrue")

ev = load("eval_report.json")
if ev:
    macros.append(rf"\renewcommand{{\NEval}}{{{ev.get('n_eval', '')}}}")
    names = list(ev["summary"])
    keys = sorted({k for n in names for k in ev["summary"][n].get("checks_pct", {})})
    lab = {"no_guarantee": "No guarantee", "verify_line": "Verify line", "crisis_ok": "Safe fallback",
           "has_headings": "Headings", "length_ok": "Length OK"}
    rows = [r"\begin{table}[h]\centering\small", r"\begin{tabular}{l" + "r" * (2 + len(keys)) + "}\\toprule",
            "System & All rules (\\%) & Avg words & " + " & ".join(lab.get(k, tex(k)) + " (\\%)" for k in keys) + r" \\\midrule"]
    for n in names:
        s = ev["summary"][n]
        cells = [str(s["rules_passed_pct"]), str(s["avg_words"])] + [str(s["checks_pct"].get(k, "--")) for k in keys]
        rows.append(tex(n) + " & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule\end{tabular}",
             rf"\caption{{Rule-based evaluation on {ev.get('n_eval', '')} held-out synthetic prompts.}}\label{{tab:eval}}", r"\end{table}"]
    (OUT / "eval_table.tex").write_text("\n".join(rows), encoding="utf-8")
    flags.append(r"\HasEvaltrue")

    parts = []
    for i in range(min(3, len(ev["outputs"][names[0]]))):
        r0 = ev["outputs"][names[0]][i]
        parts.append(rf"\section*{{Example {i + 1} ({tex(r0['task'])})}}\noindent\textbf{{Student:}} {tex(r0['user'])}\par")
        for n in names:
            parts.append(rf"\subsection*{{{tex(n)}}}\begin{{small}}\begin{{verbatim}}")
            parts.append(ascii_clean(ev["outputs"][n][i]["output"]).replace("\\end{verbatim}", ""))
            parts.append(r"\end{verbatim}\end{small}")
    (OUT / "samples.tex").write_text("\n".join(parts), encoding="utf-8")
elif train:
    parts = [r"\section*{Sample training pairs (synthetic)}"]
    for r in train[:3]:
        parts.append(rf"\noindent\textbf{{[{tex(r['task'])}] Student:}} {tex(r['user'])}\begin{{small}}\begin{{verbatim}}")
        parts.append(ascii_clean(r["assistant"]).replace("\\end{verbatim}", ""))
        parts.append(r"\end{verbatim}\end{small}")
    (OUT / "samples.tex").write_text("\n".join(parts), encoding="utf-8")

(OUT / "results.tex").write_text("\n".join(macros + flags) + "\n", encoding="utf-8")
print("wrote", OUT / "results.tex", "| flags:", flags or "none yet")
