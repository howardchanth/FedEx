"""Package a finished FedEx exchange's exported adapter as the next exchange's chain start (FEDEX_FIX_CHAIN_FROM).

The next exchange checks the folder against chain.json (adapter sha256 and tensor count; see load_chain_start in
src/fedex_paper_rng.py and chain_start_lora_state in src/fedex_paper_exchange.py).

Usage:
  python scripts/make_chain_start.py <exported_adapter_dir> <new_chain_start_dir> --exchanges-before N
<exported_adapter_dir> is the folder `python -m src.command.fedex_paper_launch select-adapter` printed for the finished
exchange (scripts/run.sh writes it to <run_dir>/artifacts/final_adapter_path.txt); N is that exchange's number (1-4).
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("adapter_dir")
    parser.add_argument("chain_start_dir")
    parser.add_argument("--exchanges-before", type=int, required=True)
    args = parser.parse_args()
    source = Path(args.adapter_dir).resolve()
    target = Path(args.chain_start_dir)
    target.mkdir(parents=True, exist_ok=False)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (source / name).is_file():
            raise SystemExit(f"missing {source / name}")
        shutil.copy2(source / name, target / name)
    if (source / "fedex_paper_provenance.json").is_file():
        shutil.copy2(source / "fedex_paper_provenance.json", target / "fedex_paper_provenance.json")
    adapter = target / "adapter_model.safetensors"
    with safe_open(str(adapter), framework="pt") as handle:
        tensor_count = len(list(handle.keys()))
    declaration = {
        "source": str(source),
        "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
        "tensor_count": tensor_count,
        "exchanges_before": args.exchanges_before,
        "exchanges_total": args.exchanges_before + 1,
    }
    (target / "chain.json").write_text(json.dumps(declaration, indent=1))
    print(json.dumps(declaration))


if __name__ == "__main__":
    main()
