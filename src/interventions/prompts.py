"""Build valid-token batches with the repository's unchanged prompt generators."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.interventions.checkpoints import ROOT, check


def prompts():
    from transformers import GPTNeoXTokenizerFast

    from src.data.docstring import DocstringTask
    from src.data.factual import FactualRecallTask
    from src.data.induction import InductionTask
    from src.data.ioi import IOITask
    from src.data.sva import SVA4Task

    tasks = dict(
        sva4=SVA4Task,
        induction=InductionTask,
        ioi=IOITask,
        factual=FactualRecallTask,
        docstring=DocstringTask,
    )
    cached = ROOT / "cache"
    tok = GPTNeoXTokenizerFast(
        tokenizer_file=str(cached / "70m-1234-0/tokenizer.json"), add_bos_token=True
    )
    out = {}
    for name, seed in [("py0", 0), ("py3", 3), ("py4", 4)]:
        facade = SimpleNamespace(cfg=SimpleNamespace(d_vocab=50304))
        out[name] = {}
        for t, C in tasks.items():
            ps = C(facade, tok, n_prompts=100, seed=seed).generate_prompts()
            rows = [
                dict(
                    clean_tokens=p.clean_tokens.tolist(),
                    correct_token=int(p.correct_token),
                    wrong_token=int(p.wrong_token),
                    answer_pos=int(p.answer_pos),
                )
                for p in ps
            ]
            check(len(rows) == 100 and all(r["answer_pos"] == -1 for r in rows), t)
            if t != "induction":
                check(all(r["clean_tokens"][0] == tok.bos_token_id for r in rows), t)
            print(
                name,
                t,
                len(set(tuple(r["clean_tokens"]) for r in rows)),
                max(len(r["clean_tokens"]) for r in rows),
            )
            out[name][t] = rows
    if Path("prompts.json").is_file():
        ref = json.loads(Path("prompts.json").read_text())
        for arm, k in [("original", "py0"), ("heldout", "py3")]:
            for t, batch in ref[arm].items():
                for r, x in zip(batch, out[k][t], strict=True):
                    check(all(x[f] == r[f] for f in x), (k, t))
    record = Path(__file__).resolve().parents[2] / "results" / "prompt_batches" / "batches.json"
    check(out == json.loads(record.read_text()), "prompt reconstruction")
    Path("batches.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    prompts()
