"""Paper launch preflight and explicit completed-leader adapter selection."""
from __future__ import annotations
import argparse
import os
from pathlib import Path

from src.fedex_paper_launch import preflight_paper_environment


def select_adapter(run_dir, session_dir):
    run = Path(run_dir).resolve(strict=True)
    session = Path(session_dir).resolve(strict=True)
    if session != run / "session":
        raise ValueError("paper evaluation must use the exact current-run session")
    from src.fedex_paper_handoff import resolve_paper_final_adapter
    return resolve_paper_final_adapter(run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "select-adapter"))
    parser.add_argument("--run-dir")
    parser.add_argument("--session-dir")
    args = parser.parse_args()
    if args.action == "preflight":
        preflight_paper_environment(os.environ)
    else:
        if not args.run_dir or not args.session_dir:
            parser.error("select-adapter requires --run-dir and --session-dir")
        print(select_adapter(args.run_dir, args.session_dir))


if __name__ == "__main__":
    main()
