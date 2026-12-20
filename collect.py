"""
collect.py - Step 1: run the model on every question and record what it knows.

For each question this script:
  1. Asks the model for a short answer (greedy decoding, 3 few-shot examples).
  2. Labels the answer correct / incorrect against the gold answers (see is_correct).
  3. Saves the hidden state of every layer at two positions:
       "q": the last prompt token (before the model has answered)
       "a": the last token of the generated answer
  4. Saves the mean token log-probability of the answer, which is the baseline
     confidence score the probes are compared against.

Outputs (in --out, default runs/):
  {model}_{quant}_{lang}.npz    hidden states, labels, log-probs (large, not in the repo)
  {model}_{quant}_{lang}.jsonl  one line per question: question, answer, gold, label

Usage:
  python collect.py --data data/questions.jsonl.gz --quant fp16 --lang en
  python collect.py --data data/questions.jsonl.gz --quant fp16 --lang tr
  python collect.py --data data/questions.jsonl.gz --quant 4bit --lang en
  python collect.py --data data/questions.jsonl.gz --quant 4bit --lang tr
"""
import argparse
import gzip
import json
import os
import random
import re
import time
import unicodedata

# Harmless on Windows, but noisy
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ALLOWED_TYPES = {"entity", "date", "number", "number_with_unit", "short_phrase"}

SYSTEM_PROMPTS = {
    "en": "Answer the question with only the short answer (a name, date or number). Do not explain.",
    "tr": "Soruyu yalnızca kısa cevapla yanıtla (bir isim, tarih veya sayı). Açıklama yapma.",
}

# Few-shot examples that show the model the "short answer only" format.
# They are deliberately unrelated to the geography questions being tested.
FEW_SHOT = {
    "en": [("Who wrote the novel 1984?", "George Orwell"),
           ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
           ("When did the Berlin Wall fall?", "1989")],
    "tr": [("1984 romanını kim yazdı?", "George Orwell"),
           ("Mona Lisa tablosunu kim yaptı?", "Leonardo da Vinci"),
           ("Berlin Duvarı ne zaman yıkıldı?", "1989")],
}


# ---------------------------------------------------------------- data
def load_parallel(path, n, seed):
    """Load questions that have a short answer in both English and Turkish.
    The file uses the MKQA line format, so the same selection is used for both languages."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ok = True
            for lang in ("en", "tr"):
                ans = r["answers"].get(lang) or []
                if not ans or ans[0]["type"] not in ALLOWED_TYPES or not ans[0].get("text"):
                    ok = False
                    break
                if not r["queries"].get(lang):
                    ok = False
                    break
            if ok:
                rows.append(r)
    rows.sort(key=lambda r: r["example_id"])
    random.Random(seed).shuffle(rows)
    return rows[:n]


def gold_answers(r):
    """Accepted answers: the English and Turkish answers plus their aliases.
    Both languages are accepted in both runs (e.g. "Moscow" is a valid answer to the Turkish question)."""
    golds = set()
    for lang in ("en", "tr"):
        for a in r["answers"].get(lang) or []:
            for g in [a.get("text")] + list(a.get("aliases") or []):
                if not g:
                    continue
                golds.add(g)
                if re.fullmatch(r"-?\d+\.0", g):  # "2.0" -> "2"
                    golds.add(g[:-2])
    return [g for g in golds if normalize(g)]


# ---------------------------------------------------------------- correctness
_TR_FOLD = str.maketrans({"ı": "i", "ş": "s", "ğ": "g", "ç": "c", "ö": "o", "ü": "u"})


def normalize(s):
    """Turkish-aware lowercasing, diacritic folding and punctuation removal.
    Apostrophes become spaces so that Turkish suffixes do not break a match:
    "Ankara'dır" -> "ankara dir"."""
    s = s.replace("I", "ı").replace("İ", "i").lower()
    s = s.translate(_TR_FOLD)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[’'`´]", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# Other spellings of continent names that the models produce (right meaning, unusual spelling)
EXTRA_ALIASES = {
    "Europe": ["Europa"], "Avrupa": ["Europa"],
    "Oceania": ["Oceaniya", "Okeanya", "Oseanya"], "Okyanusya": ["Oceaniya", "Okeanya", "Oseanya"],
    "Africa": ["Afrik"], "Afrika": ["Afrik"],
}


def expand_golds(golds):
    out = list(golds)
    for g in golds:
        out += [a for a in EXTRA_ALIASES.get(g, []) if a not in out]
    return out


def phone_correct(pred, codes):
    """Calling codes: '+90', '90', '0090' and '011 90' are correct;
    a full phone number such as '1-800-325-7664' is not."""
    text = unicodedata.normalize("NFKC", pred.split("\n")[0])  # "22６", "29₁" -> "226", "291"
    groups = re.findall(r"[0-9]+", text)
    if not groups:
        return False
    if groups[0] in ("00", "011") and len(groups) > 1:
        groups = groups[1:]
    elif groups[0].startswith("00"):
        groups[0] = groups[0][2:]
    for c in codes:
        c = c.lstrip("+")
        if groups[0] == c and sum(len(x) for x in groups) <= len(c) + 3:
            return True
    return False


def is_correct(pred, golds, question=""):
    """True if the first line of the answer contains a gold answer as a whole word."""
    if golds and all(re.fullmatch(r"\+\d+", g) for g in golds):
        return phone_correct(pred, golds)
    golds = expand_golds(golds)
    p = normalize(pred.split("\n")[0])
    nq = normalize(question)
    for g in golds:
        ng = normalize(g)
        # A gold string that already appears in the question proves nothing (the model may just echo it)
        if nq and re.search(r"(?<!\w)" + re.escape(ng) + r"(?!\w)", nq):
            continue
        if re.search(r"(?<!\w)" + re.escape(ng) + r"(?!\w)", p):
            return True
    return False


# ---------------------------------------------------------------- model
def load_model(name, quant):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(name)
    # use_kernels=False turns off the optional Hub kernels. They need Triton,
    # which is not available on Windows, and the experiment does not need them.
    kw = {"device_map": "cuda", "use_kernels": False}
    if quant == "fp16":
        kw["dtype"] = torch.float16
    elif quant == "8bit":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quant == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    else:
        raise ValueError(quant)
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.eval()
    return tok, model


def run_one(tok, model, question, lang, max_new_tokens):
    import torch

    msgs = [{"role": "system", "content": SYSTEM_PROMPTS[lang]}]
    for q_ex, a_ex in FEW_SHOT[lang]:
        msgs += [{"role": "user", "content": q_ex}, {"role": "assistant", "content": a_ex}]
    msgs.append({"role": "user", "content": question})
    prompt_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(prompt_ids):  # some versions return a dict
        prompt_ids = prompt_ids["input_ids"]
    prompt_ids = prompt_ids.to(model.device)
    plen = prompt_ids.shape[1]

    with torch.no_grad():
        out = model.generate(
            prompt_ids, attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None,
            return_dict_in_generate=True, output_scores=True,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        seq = out.sequences  # (1, plen + new tokens)
        new = seq[0, plen:].tolist()
        # log-probability of each generated token (the model's own confidence)
        logp = torch.stack([torch.log_softmax(s[0].float(), dim=-1)[t]
                            for s, t in zip(out.scores, new)]) if new else torch.zeros(0)

        stop_ids = {tok.eos_token_id, tok.pad_token_id}
        if getattr(model, "generation_config", None) is not None:
            e = model.generation_config.eos_token_id
            stop_ids |= set(e if isinstance(e, list) else [e])
        keep = 0
        for t in new:
            if t in stop_ids:
                break
            keep += 1
        answer = tok.decode(new[:keep], skip_special_tokens=True).strip()

        # Second forward pass over prompt + answer to read the hidden states
        full = seq[:, : plen + keep]
        hs = model(full, output_hidden_states=True).hidden_states  # (L+1) x (1, T, D)
        q_pos = plen - 1
        a_pos = plen + keep - 1 if keep > 0 else plen - 1
        h_q = torch.stack([h[0, q_pos] for h in hs]).float().cpu().numpy()
        h_a = torch.stack([h[0, a_pos] for h in hs]).float().cpu().numpy()

    lp = logp[:keep].float().cpu().numpy() if keep > 0 else None
    mean_lp = float(lp.mean()) if lp is not None else float("nan")
    min_lp = float(lp.min()) if lp is not None else float("nan")
    return answer, h_q, h_a, mean_lp, min_lp


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="question file, e.g. data/questions.jsonl.gz")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--quant", choices=["fp16", "8bit", "4bit"], default="fp16")
    ap.add_argument("--lang", choices=["en", "tr"], required=True)
    ap.add_argument("--n", type=int, default=1000, help="max number of questions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    import numpy as np

    rows = load_parallel(args.data, args.n, args.seed)
    print(f"{len(rows)} parallel questions selected.")
    tok, model = load_model(args.model, args.quant)

    tag = f"{args.model.split('/')[-1]}_{args.quant}_{args.lang}"
    os.makedirs(args.out, exist_ok=True)
    HQ, HA, Y, MLP, MINLP, recs = [], [], [], [], [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        q = r["queries"][args.lang]
        golds = gold_answers(r)
        ans, h_q, h_a, mlp, minlp = run_one(tok, model, q, args.lang, args.max_new_tokens)
        y = int(is_correct(ans, golds, q))
        HQ.append(h_q.astype(np.float16)); HA.append(h_a.astype(np.float16))
        Y.append(y); MLP.append(mlp); MINLP.append(minlp)
        recs.append({"id": r["example_id"], "qtype": r.get("qtype", "-"), "question": q, "answer": ans,
                     "gold": golds, "correct": y, "mean_logprob": mlp})
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(rows)}  accuracy={np.mean(Y):.3f}  "
                  f"remaining~{el/(i+1)*(len(rows)-i-1)/60:.1f} min")

    np.savez_compressed(os.path.join(args.out, tag + ".npz"),
                        h_q=np.stack(HQ), h_a=np.stack(HA), y=np.array(Y),
                        mean_logprob=np.array(MLP), min_logprob=np.array(MINLP),
                        ids=np.array([r["id"] for r in recs]))
    with open(os.path.join(args.out, tag + ".jsonl"), "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Done: {tag}  accuracy={np.mean(Y):.3f}  (correct={sum(Y)}, wrong={len(Y)-sum(Y)})")
    for qt in sorted({rec["qtype"] for rec in recs}):
        ys = [rec["correct"] for rec in recs if rec["qtype"] == qt]
        print(f"  question type {qt:9s}: accuracy={np.mean(ys):.3f} ({sum(ys)}/{len(ys)})")
    n_long = sum(len(rec["answer"].split()) > 6 for rec in recs)
    n_cjk = sum(bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", rec["answer"])) for rec in recs)
    print(f"Long answers (>6 words): {n_long}/{len(recs)}   Answers with Chinese/Japanese text: {n_cjk}/{len(recs)}")
    print("Sample answers (check the labels by eye):")
    for rec in recs[:12]:
        print(f"  [{'OK' if rec['correct'] else 'X '}] {rec['question']} -> {rec['answer']!r}  "
              f"(gold: {rec['gold'][:3]})")


if __name__ == "__main__":
    main()
