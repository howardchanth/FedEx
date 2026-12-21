"""Build the public multi-site NER data exactly as the original runs used it, from pinned, sha256-checked files.

Mirrors src/command/prepare_public_multisite_ner_data.py main(): label_mapping_profile=legacy_broad, full train splits,
drop all-O records, whole MedMentions documents; site test files = first eval split (MedMentions validation,
BC5CDR validation, JNLPBA official eval); MEDMENTIONS_HOLDOUT = MedMentions test split. No dataset code executed.
Documented deviations: (1) ONE GENIA .iob2 copy (the original read both copies -> every JNLPBA sentence twice);
(2) TRAIN length filter applied to every method: drop train records whose prompt+input already reaches
TRAIN_INPUT_BUDGET tokens of input_max_len=800 (paper-mode FedEx cannot train on records with no target token).

Usage (after scripts/download_sources.py):
  python -I scripts/build_public_ner_data.py --sources <sources_dir> --tokenizer <OLMo-2 snapshot dir> --out <data_root>
Writes <data_root>/train/*.json, <data_root>/test/*.json and <data_root>/../data_manifest.json; refuses to overwrite.
"""
import argparse
import hashlib
import importlib.util
import json
import tarfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--sources", required=True, help="folder filled by scripts/download_sources.py (hf_cache/, genia/)")
parser.add_argument("--tokenizer", required=True, help="local OLMo-2-0425-1B-Instruct snapshot folder (pinned revision)")
parser.add_argument("--out", required=True, help="data root to create (train/ and test/ go inside)")
cli = parser.parse_args()
SRC = Path(cli.sources).resolve()
OUT = Path(cli.out).resolve()
TRAIN_INPUT_BUDGET = 760
q = json.loads((REPO / "data" / "sources.json").read_text())
spec = importlib.util.spec_from_file_location("orig", REPO / "src/command/prepare_public_multisite_ner_data.py")
orig = importlib.util.module_from_spec(spec); spec.loader.exec_module(orig)
MODEL = Path(cli.tokenizer).resolve()
tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
prompt = (REPO / "prompt/medical_html.txt").read_text(encoding="utf-8")
PROFILE = "legacy_broad"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned(site, split):
    d = q["sites"][site]
    p = Path(hf_hub_download(repo_id=d["repo"], repo_type="dataset", filename=d["files"][split]["path"],
                             revision=d["revision"], cache_dir=str(SRC / "hf_cache"), local_files_only=True))
    assert sha(p) == d["files"][split]["sha256"], f"hash mismatch {site}/{split}"
    return p


def convert(rows, ds, stats):
    """original _convert_row semantics: decode -> legacy_broad map -> rebuild BIO -> drop all-O -> render html"""
    out = []
    for toks, decoded in rows:
        tags = orig._convert_tags_to_target(decoded_tags=decoded, mapping_profile=PROFILE, mapping_stats=stats, dataset_name=ds)
        if all(t == "O" for t in tags):
            continue
        out.append({"tokens": toks, "tags": tags, "html": orig._render_html(tokens=toks, tags=tags)})
    return out


def input_tokens(r):
    head = prompt.split("{html}")[0].replace("{space_join_tokens}", " ".join(r["tokens"]))
    return len(tok(head)["input_ids"])


sites, man = {}, {"protocol": "original prepare script defaults (legacy_broad, full splits, drop empty, whole documents)",
                  "deviations": ["one GENIA .iob2 copy", f"train-only length filter: prompt+input < {TRAIN_INPUT_BUDGET} tokens (input_max_len 800)"],
                  "sites": {}}
# MedMentions (site1): train / test=validation / holdout=test
st = Counter(); ds = "geraldamasi/medmentions-ner"
mm = {s: [([str(t) for t in r["tokens"]], [str(t) for t in r["ner_tags"]]) for r in pq.read_table(pinned("medmentions", s)).to_pylist()]
      for s in ("train", "validation", "test")}
sites["MEDMENTIONS_SITE"] = {"train": convert(mm["train"], ds, st), "test": convert(mm["validation"], ds, st)}
holdout = convert(mm["test"], ds, st)
man["sites"]["MEDMENTIONS_SITE"] = {"mapping": {k: dict(v) for k, v in st.items()}}
# BC5CDR (site2): train / test=validation (first eval split, as the original)
st = Counter(); ds = "tner/bc5cdr"; names = orig.KNOWN_DATASET_LABEL_NAMES["tner/bc5cdr"]
def bc(split):
    raw = pinned("bc5cdr", split).read_text(encoding="utf-8")
    try:
        obj = json.loads(raw); rows = obj if isinstance(obj, list) else [obj]
    except json.JSONDecodeError:
        rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
    return [([str(t) for t in r["tokens"]], [names[int(t)] for t in r["tags"]]) for r in rows]
sites["BC5CDR_SITE"] = {"train": convert(bc("train"), ds, st), "test": convert(bc("validation"), ds, st)}
man["sites"]["BC5CDR_SITE"] = {"mapping": {k: dict(v) for k, v in st.items()}}
# JNLPBA (site3): official archives, ONE copy; train / test=official eval
st = Counter(); ds = "commanderstrife/jnlpba"
def genia(name):
    path = SRC / "genia" / name
    assert sha(path) == q["sites"]["jnlpba"]["archives"]["train" if "training" in name else "test"]["sha256"]
    with tarfile.open(path, "r:gz") as tf:
        mem = sorted((m for m in tf.getmembers() if m.isfile() and Path(m.name).name.startswith("Genia4ER") and m.name.endswith("1.iob2")), key=lambda m: m.name)
        assert len(mem) == 1, mem
        raw = tf.extractfile(mem[0]).read().decode("utf-8")
        chosen = mem[0].name
    recs = orig._parse_jnlpba_iob2(raw_text=raw, source_name=Path(chosen).stem)
    return [(r["tokens"], r["ner_tags"]) for r in recs], chosen
jtr, jtr_name = genia("Genia4ERtraining.tar.gz"); jte, jte_name = genia("Genia4ERtest.tar.gz")
sites["JNLPBA_SITE"] = {"train": convert(jtr, ds, st), "test": convert(jte, ds, st)}
man["sites"]["JNLPBA_SITE"] = {"mapping": {k: dict(v) for k, v in st.items()}, "iob2_used": [jtr_name, jte_name]}
# train length filter (identical for all methods) + write files
key = lambda r: hashlib.sha256(" ".join(r["tokens"]).lower().encode()).hexdigest()  # noqa: E731
hold_keys = {key(r) for r in holdout}
for name, d in sites.items():
    kept, dropped = [], 0
    for r in d["train"]:
        if input_tokens(r) < TRAIN_INPUT_BUDGET:
            kept.append(r)
        else:
            dropped += 1
    d["train_kept"] = kept
    trk, tek = {key(r) for r in kept}, {key(r) for r in d["test"]}
    man["sites"][name].update({"train_records": len(kept), "train_dropped_length": dropped, "test_records": len(d["test"]),
                               "overlap_train_test_exact_text": len(trk & tek), "overlap_train_holdout": len(trk & hold_keys),
                               "classes_train": dict(Counter(t[2:] for r in kept for t in r["tags"] if t.startswith("B-")))})
    for role, recs in (("train", kept), ("test", d["test"])):
        p = OUT / role / f"{name}.json"; p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("x", encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False)
        man["sites"][name][f"{role}_sha256"] = sha(p)
p = OUT / "test" / "MEDMENTIONS_HOLDOUT.json"
with p.open("x", encoding="utf-8") as f:
    json.dump(holdout, f, ensure_ascii=False)
man["MEDMENTIONS_HOLDOUT"] = {"records": len(holdout), "sha256": sha(p)}
(OUT.parent / "data_manifest.json").write_text(json.dumps(man, indent=1))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "mapping"} for k, v in man["sites"].items()}, indent=1))
print("holdout", man["MEDMENTIONS_HOLDOUT"])
for k, v in man["sites"].items():
    print(k, "mapping reasons:", v["mapping"].get("mapping_reason_counts"), "mapped:", v["mapping"].get("mapped_label_counts"))
