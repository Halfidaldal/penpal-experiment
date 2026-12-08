"""Plain choice-prompt judges: any Hugging Face causal LM picks between the two options of every frozen trial.

Companion to 11_system1_judges.py (Kev). Where Kev is a trained choice model behind an API, this asks an ordinary
language model the readers' question and reads its next-token probabilities for the two option letters. Run on the
OLMo-2 training stages (base, SFT, DPO, Instruct at 7B and 32B) it separates post-training from size: same data
lineage, same prompt, only the weights differ.

Formats:
  plain  one text prompt for every stage, ending in "Answer: Continuation"; P(" A") vs P(" B"). Identical input for
         base and post-trained weights, so this is the primary comparison.
  chat   the same question as a user turn in the model's chat template, answer letter as the first assistant token
         ("A" vs "B"). Only meaningful for post-trained stages; a robustness check on the prompt format.
Both option orders are scored. Probabilities are renormalised over the two letters; `letter_mass` keeps how much
probability the two letters got before that, as a format-compliance check.

Outputs (data/judges/<version>/<tag>_<format>/) follow 11_system1_judges.py, so the same analysis reads both:
order_probs.parquet, option_probs.parquet, target_table.parquet, judge_trials.parquet, summary.json.
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import cli_config, rpath, stimuli_dir  # noqa: E402
from reception_pipeline import system1  # noqa: E402

TEMPLATE = ("Here is a passage from a story, followed by two possible continuations.\n\n"
            "Passage:\n{state}\n\n"
            "Continuation A: {A}\n"
            "Continuation B: {B}\n\n"
            "Question: {question}")


def extra(ap):
    ap.add_argument("--model", required=True, help="HF repo id, e.g. allenai/OLMo-2-1124-7B-DPO")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tokenizer", default=None,
                    help="load the tokenizer from this repo instead (same vocabulary); the chat template still comes from "
                         "--model's tokenizer_config.json. For checkpoints whose own tokenizer files can't be loaded.")
    ap.add_argument("--tag", required=True, help="judge name used in respondent_id and the output folder")
    ap.add_argument("--format", choices=["plain", "chat"], default="plain")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--runs", type=int, default=10, help="simulated judge respondents per list")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N items (smoke test)")
    ap.add_argument("--seed", type=int, default=20261014)


def build_prompt(tok, item, order, fmt):
    body = TEMPLATE.format(state=item["window"], A=item["options"][order[0]], B=item["options"][order[1]],
                           question=system1.QUESTION)
    if fmt == "plain":
        return body + "\nAnswer: Continuation"
    msgs = [{"role": "user", "content": body + "\n\nAnswer with the letter A or B only."}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def letter_ids(tok, fmt):
    ids = []
    for L in "AB":
        t = tok.encode((" " + L) if fmt == "plain" else L, add_special_tokens=False)
        if len(t) != 1:
            raise SystemExit(f"letter {L!r} is not one token for this tokenizer ({fmt}): {t}")
        ids.append(t[0])
    return ids


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg, args = cli_config(__doc__, extra)
    stim = stimuli_dir(cfg)
    out = rpath(cfg, "data/judges") / cfg["version"] / f"{args.tag}_{args.format}"
    out.mkdir(parents=True, exist_ok=True)
    items, instances = system1.load_items(stim, cfg["version"], "frozen")
    if args.limit:
        keep = set(list(items)[:args.limit])
        items = {k: v for k, v in items.items() if k in keep}
        instances = [i for i in instances if i["item_key"] in keep]

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model, revision=None if args.tokenizer else args.revision)
    if args.tokenizer:
        from huggingface_hub import hf_hub_download
        own = json.load(open(hf_hub_download(args.model, "tokenizer_config.json", revision=args.revision)))
        if own.get("chat_template"):
            tok.chat_template = own["chat_template"]
        print(f"tokenizer from {args.tokenizer}; chat template from {args.model if own.get('chat_template') else args.tokenizer}")
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.format == "chat" and not tok.chat_template:
        raise SystemExit(f"{args.model} has no chat template; use --format plain")
    lid = letter_ids(tok, args.format)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()

    jobs = []                                   # (item_key, perm name, order)
    for it in items.values():
        for j, order in enumerate(sorted({tuple(sorted(it["options"])), tuple(sorted(it["options"], reverse=True))})):
            jobs.append((it["item_key"], f"p{j:02d}", order))
    prompts = [build_prompt(tok, items[k], o, args.format) for k, _, o in jobs]
    with open(out / "prompts_example.txt", "w") as f:
        f.write(prompts[0])
    print(f"{cfg['version']}: {len(items)} items, {len(jobs)} prompts, {args.model} ({args.format}) -> {out}", flush=True)

    rows, t0 = [], time.time()
    with torch.inference_mode():
        for b in range(0, len(jobs), args.batch_size):
            enc = tok(prompts[b:b + args.batch_size], return_tensors="pt", padding=True,
                      add_special_tokens=args.format == "plain").to(model.device)
            logp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1)[:, lid]
            mass = logp.exp().sum(-1)
            p2 = torch.softmax(logp, dim=-1)
            for (key, perm, order), p, m in zip(jobs[b:b + args.batch_size], p2.tolist(), mass.tolist()):
                for pos, sid in enumerate(order):
                    rows.append(dict(item_key=key, perm=perm, order="+".join(order), position=pos, stim_id=sid,
                                     prob=float(p[pos]), letter_mass=float(m), served_model=args.model))
            if (b // args.batch_size) % 20 == 0:
                print(f"  {b + len(prompts[b:b + args.batch_size])}/{len(jobs)} prompts, {time.time() - t0:.0f}s", flush=True)

    P = pd.DataFrame(rows)
    P.to_parquet(out / "order_probs.parquet", index=False)
    an = stim / "analysis"
    real_ids = set(pd.read_parquet(an / f"optionsets_{cfg['version']}.parquet").real_stim)
    T = system1.option_table(P, items, real_ids)
    T.to_parquet(out / "option_probs.parquet", index=False)
    targets = pd.read_parquet(an / f"targets_{cfg['version']}.parquet")
    system1.target_table(T, targets).to_parquet(out / "target_table.parquet", index=False)
    if instances:
        system1.simulate(P, instances, args.runs, args.tag, args.seed).to_parquet(out / "judge_trials.parquet", index=False)
    summ = dict(judge="choice_prompt", tag=args.tag, model=args.model, revision=args.revision, format=args.format,
                tokenizer=args.tokenizer or args.model,
                template=TEMPLATE, question=system1.QUESTION, runs=args.runs,
                letter_mass_mean=round(float(P.letter_mass.mean()), 4),
                letter_mass_p05=round(float(P.letter_mass.quantile(.05)), 4),
                **system1.summarise(T, P, targets, cfg["models"]))
    json.dump(summ, open(out / "summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("per_target", "template")}, indent=1, default=str))


if __name__ == "__main__":
    main()
