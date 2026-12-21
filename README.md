# FedEx: federated LoRA fine-tuning of an LLM for biomedical NER (public data)

This repository holds the source code behind the FedEx experiments on public biomedical named-entity recognition:
- FedEx's leader solve and exchange steps,
- the FedAvg-LoRA, FedSA-LoRA and pooled LoRA baselines,
- the public data preparation,
- generative NER evaluation.

The backbone is OLMo-2-0425-1B-Instruct with LoRA (rank 16, alpha 64, on `q/k/v/o_proj` in every layer). There are
three training sites and one held-out site:
- MedMentions, BC5CDR and JNLPBA train;
- the MedMentions test split is held out.

The code is the frozen code snapshot of the latest FedEx run, trimmed to what that run and the baselines execute. It
contains no results, data, weights or logs. See [Provenance](#provenance) for the exact relation to the run snapshot.

## Layout

| Path | Contents |
|---|---|
| `simulator.py` | Training entry point (Hydra config in `conf/`). |
| `sitecustomize.py` | Torch compatibility shims. Python loads them at start-up because `PYTHONPATH` is the repo root. |
| `src/method/FedNTK_LoRA/` | FedEx (`distributed_algorithm=FedNTK-LoRA`): worker and server. |
| `src/fedex_paper_*.py` | FedEx leader solve, objective, exchange and merge, chain start, hand-off and export, RNG, replay and memory helpers. |
| `src/algorithm/`, `src/fedntk_pruning.py` | FedEx and loss-averaging aggregation. |
| `src/method/adaptor_avg/`, `src/method/FedSA_LoRA/` | FedAvg-LoRA (also used for pooled training) and FedSA-LoRA. |
| `src/sft/`, `src/server/`, `src/worker/`, `src/datapipeline_mixin.py`, `src/preprocess/` | Shared fine-tuning, server, worker and data pipeline. |
| `src/command/NER_evaluator.py`, `src/command/NER_evaluation/` | Generative NER evaluation: strict and lenient entity F1, token accuracy, macro AUROC. |
| `src/command/fedex_paper_launch.py` | `preflight` checks and `select-adapter`, which picks FedEx's verified final adapter. |
| `src/command/prepare_public_multisite_ner_data.py` | Public multi-site NER preparation (label mapping, BIO rebuild, HTML rendering). |
| `src/command/export_lora_adapter_from_round.py`, `lora_state_utils.py` | LoRA adapter export and state utilities. |
| `src/command/supervise_simulator.py` | Process supervisor the training runs under. |
| `src/command/relation_*.py`, `vllm_generator.py`, … | Imported by the simulator and the fine-tuning code. |
| `conf/` | The Hydra config chain used: `run_public_ner_olmo2_pilot.yaml` → `medical_ner/OLMo-2-0425-1B-Instruct.yaml` → `medical_ner/common.yaml`, `global.yaml`, `llm/OLMo-2-0425-1B-Instruct.yaml`. |
| `prompt/` | Training and evaluation prompts (`medical_html.txt`, `medical_html_evaluation.txt`; byte-exact, CRLF line endings). |
| `configs/env/` | Environment of the runs: `base.env` (seed, FedEx solve settings, framework and offline settings) and `eval.env` (evaluation budgets). |
| `configs/fedex/` | The five FedEx exchanges (`exchange1.env` … `exchange5.env`) and their simulator arguments. |
| `configs/baselines/` | Simulator arguments of the pooled, FedAvg-LoRA and FedSA-LoRA runs. |
| `data/sources.json` | Pinned corpus files (revision, path, sha256) and the pinned model revision. |
| `scripts/` | `download_sources.py`, `build_public_ner_data.py`, `run.sh`, `make_chain_start.py`. |
| `requirements/` | `requirements-lock.txt` (exact package versions) and `custom-packages.txt` (custom libraries at exact commits). |

## Installation

Linux, Python 3.13 and a CUDA 12.8-capable GPU. One whole GPU was used for each run.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements/requirements-lock.txt
pip install --no-deps --no-build-isolation -r requirements/custom-packages.txt
```

`requirements-lock.txt` pins the runtime dependencies. Highlights:
- torch 2.10.0, transformers 5.2.0, peft 0.18.1, trl 0.29.0
- datasets 4.6.1, hydra-core 1.3.2, huggingface_hub 1.5.0

`custom-packages.txt` pins the seven custom libraries the code imports to the exact upstream commits the run
environment was built from (all by cyyever on GitHub, BSD-licensed):

| Library | Commit |
|---|---|
| `distributed_learning_simulation` | `cf83b594` |
| `cyy_torch_toolbox` | `7a96bc0e` |
| `cyy_huggingface_toolbox` | `5af49d70` |
| `cyy_naive_lib` | `f8a6a5be` |
| `cyy_preprocessing_pipeline` | `aced7082` |
| `cyy_torch_algorithm` | `d09097c9` |
| `cyy_torch_text` | `7b8fc292` |

Install the custom libraries with `--no-deps`. Their own metadata points the cross-dependencies at `@main`, which
would replace the pinned commits. vLLM is not needed: evaluation runs with `EVAL_DISABLE_VLLM=1`. Install from the two
requirement files, not with `pip install .`: `pyproject.toml` keeps the upstream project's unpinned dependency list,
which includes vLLM.

## Data

The corpora are not redistributed here. These are the exact files and their direct download links:

| Site | File | Direct link | sha256 |
|---|---|---|---|
| MedMentions (train) | `data/train-00000-of-00001.parquet` | <https://huggingface.co/datasets/geraldamasi/medmentions-ner/resolve/8d9655b001ae36c0e80d3a355e9220b7eee06e55/data/train-00000-of-00001.parquet> | `9914f84f…` |
| MedMentions (site test = validation split) | `data/validation-00000-of-00001.parquet` | <https://huggingface.co/datasets/geraldamasi/medmentions-ner/resolve/8d9655b001ae36c0e80d3a355e9220b7eee06e55/data/validation-00000-of-00001.parquet> | `cc1c4d89…` |
| MedMentions (held-out = test split) | `data/test-00000-of-00001.parquet` | <https://huggingface.co/datasets/geraldamasi/medmentions-ner/resolve/8d9655b001ae36c0e80d3a355e9220b7eee06e55/data/test-00000-of-00001.parquet> | `98393996…` |
| BC5CDR (train) | `dataset/train.json` | <https://huggingface.co/datasets/tner/bc5cdr/resolve/f68cdc7db924369241e7868656f583072acd4e90/dataset/train.json> | `62fe2479…` |
| BC5CDR (site test = validation split) | `dataset/valid.json` | <https://huggingface.co/datasets/tner/bc5cdr/resolve/f68cdc7db924369241e7868656f583072acd4e90/dataset/valid.json> | `d74d511b…` |
| BC5CDR (test split, downloaded and checked only) | `dataset/test.json` | <https://huggingface.co/datasets/tner/bc5cdr/resolve/f68cdc7db924369241e7868656f583072acd4e90/dataset/test.json> | `20a04588…` |
| JNLPBA (train) | `Genia4ERtraining.tar.gz` | <https://www.nactem.ac.uk/GENIA/current/Shared-tasks/JNLPBA/Train/Genia4ERtraining.tar.gz> | `425689a6…` |
| JNLPBA (site test = official evaluation set) | `Genia4ERtest.tar.gz` | <https://www.nactem.ac.uk/GENIA/current/Shared-tasks/JNLPBA/Evaluation/Genia4ERtest.tar.gz> | `f85c3dad…` |
| Model | `allenai/OLMo-2-0425-1B-Instruct` | <https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct/tree/48d788eca847d4d7548f375ad03d3c9312f6139e> | revision `48d788ec…` |

Full hashes are in `data/sources.json`. Each corpus's own license and terms apply (MedMentions, BC5CDR, and GENIA/JNLPBA,
whose archives include a LICENSE file).

```bash
python scripts/download_sources.py --sources sources --hf-home "$HF_HOME"    # needs network; checks every sha256
python -I scripts/build_public_ner_data.py --sources sources \
  --tokenizer "$HF_HOME/hub/models--allenai--OLMo-2-0425-1B-Instruct/snapshots/48d788eca847d4d7548f375ad03d3c9312f6139e" \
  --out data/NER_data
```

`build_public_ner_data.py` is the build the runs used. It applies the preparation script's defaults (`legacy_broad`
label mapping, full training splits, all-O records dropped, whole MedMentions documents) with two documented deviations:
1. It reads one GENIA `.iob2` copy. The preparation script's loader reads both, so every JNLPBA sentence appears twice.
2. For every method, it drops training records whose prompt plus input already fill the 760-token input budget.

It writes `data/NER_data/{train,test}/*.json` and `data/data_manifest.json`. Record counts and file hashes go in the
manifest.

## Running

`scripts/run.sh` reproduces one original run end to end:
1. Sources the environment and the method's arguments.
2. For FedEx only, runs the preflight.
3. Trains under the process supervisor.
4. For FedEx only, selects the verified final adapter.
5. Evaluates the adapter on the four test sites.

Set `HF_HOME` to the cache that holds the pinned model, and use a node-local `TMPDIR`.

### FedEx: five chained exchanges

Every exchange uses the nonlinear leader surrogate, the proximal anchor (α = 1), group penalties λ_A = λ_B = 0,
sample-size site weights, and the MedMentions site (worker 0) as leader; leader-solve tolerance is 0.05, with at most
128 steps.

| Exchange | Starts from | Local training |
|---|---|---|
| 1 | Base model | The leader trains 4 local epochs. |
| 2 | Exchange 1's exported adapter | Every site trains 1 local epoch; the server averages the three adapters (equal weights, re-factorized to rank 16), and MedMentions leads the exchange. |
| 3 | Exchange 2's exported adapter | As exchange 2, with a quarter local epoch per site. |
| 4 | Exchange 3's exported adapter | As exchange 3. |
| 5 | Exchange 4's exported adapter | As exchange 4, except that the MedMentions site trains one full local epoch. |

```bash
scripts/run.sh fedex 1 data/NER_data runs/exchange1
python scripts/make_chain_start.py "$(cat runs/exchange1/artifacts/final_adapter_path.txt)" runs/chain2 --exchanges-before 1
scripts/run.sh fedex 2 data/NER_data runs/exchange2 runs/chain2
python scripts/make_chain_start.py "$(cat runs/exchange2/artifacts/final_adapter_path.txt)" runs/chain3 --exchanges-before 2
scripts/run.sh fedex 3 data/NER_data runs/exchange3 runs/chain3
python scripts/make_chain_start.py "$(cat runs/exchange3/artifacts/final_adapter_path.txt)" runs/chain4 --exchanges-before 3
scripts/run.sh fedex 4 data/NER_data runs/exchange4 runs/chain4
python scripts/make_chain_start.py "$(cat runs/exchange4/artifacts/final_adapter_path.txt)" runs/chain5 --exchanges-before 4
scripts/run.sh fedex 5 data/NER_data runs/exchange5 runs/chain5
```

A chain start is the previous exchange's exported adapter folder plus a `chain.json` naming the adapter's sha256 and
tensor count. The next exchange refuses to start if they do not match (`load_chain_start` in `src/fedex_paper_rng.py`).
Every `FEDEX_FIX_*` switch is opt-in and documented where it is read: `src/fedex_paper_rng.py`,
`src/fedex_paper_exchange.py`, `src/fedex_paper_backend.py` and `src/method/FedNTK_LoRA/worker.py`.

### Baselines

```bash
scripts/run.sh pooled data/NER_data runs/pooled    # pooled LoRA: one worker, the three sites' training files, 1 round of 4 epochs
scripts/run.sh fedavg data/NER_data runs/fedavg    # FedAvg-LoRA: 3 sites, 2 rounds, 4 local epochs, batch size 1
scripts/run.sh fedsa  data/NER_data runs/fedsa     # FedSA-LoRA: 3 sites, 2 rounds, 4 local epochs
```

Each run writes its evaluation metrics to `<run_dir>/eval/<SITE>/metrics_*.json`.

## Provenance

- **Source.** The simulator, model code, Hydra configuration and prompts come from the latest FedEx
  server snapshot. The release includes the files needed for public biomedical NER.
- **Edits.** Only comments, docstrings and two default data paths differ from the snapshot; no code statement changed:
  - Comments and docstrings that named internal experiment bookkeeping (selection rounds, candidate labels, job
    numbers, dates) now describe the switch they document, in `src/fedex_paper_exchange.py`, `src/fedex_paper_rng.py`,
    `src/fedex_paper_backend.py`, `src/fedex_paper_handoff.py`, `src/fedex_paper_worker.py` and
    `src/method/FedNTK_LoRA/worker.py`.
  - Mentions of a private clinical benchmark are now generic (`simulator.py`, `src/command/relation_contract.py`).
  - The model config's dated comment is now generic (`conf/llm/OLMo-2-0425-1B-Instruct.yaml`).
  - The two default data directories in `conf/medical_ner/common.yaml` are now `data/NER_data` instead of an absolute
    home-directory path. The run arguments in `configs/` override these defaults.
- **Added.** `configs/`, `data/sources.json`, `requirements/` and `scripts/` were taken from the runs' launch
  settings, environment and data build, with cluster scheduling, guards and private paths removed.
  `scripts/make_chain_start.py` and `scripts/download_sources.py` are small new helpers.

## License

`pyproject.toml` declares the upstream simulator project's BSD License. The custom libraries are BSD-licensed. Add a
`LICENSE` file covering the FedEx additions before publishing.
