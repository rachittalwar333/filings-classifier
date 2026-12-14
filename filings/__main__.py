"""python -m filings <command>   (run with -h for the list)"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="filings", description="NSE announcement classifier (research/education only).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="download NSE announcements for Nifty 100")
    c.add_argument("--from", dest="date_from", required=True)
    c.add_argument("--to", dest="date_to", required=True)
    c.add_argument("--symbols", nargs="*")

    p = sub.add_parser("pool", help="sample the labelling pool")
    p.add_argument("--n", type=int, default=1500)
    sub.add_parser("prelabel", help="LLM pre-labels the pool")
    sub.add_parser("split", help="stratified train/val/test split")
    r = sub.add_parser("review", help="human review in the terminal")
    r.add_argument("--split", choices=["train", "val", "test"], required=True)
    r.add_argument("--sample", type=int, default=0, help="review only this many (0 = all)")
    sub.add_parser("build", help="write data/final/{train,val,test}.jsonl")

    sub.add_parser("baseline-llm", help="few-shot GPT on the test set")
    sub.add_parser("baseline-tfidf", help="TF-IDF + logistic regression on the test set")

    t = sub.add_parser("train", help="QLoRA fine-tune (GPU; see notebooks/)")
    t.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B")
    t.add_argument("--output-dir", default="outputs/qlora")
    t.add_argument("--epochs", type=float, default=3)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--max-steps", type=int, default=-1)
    t.add_argument("--no-4bit", action="store_true", help="full-precision LoRA (CPU/MPS smoke tests)")

    pr = sub.add_parser("predict", help="classify with the fine-tuned adapter")
    pr.add_argument("--adapter", required=True)
    pr.add_argument("--text")
    pr.add_argument("--split", default="test")
    pr.add_argument("--name", default="qlora_local")

    sub.add_parser("evaluate", help="score all reports/preds_*.jsonl and write REPORT.md")

    args = ap.parse_args(argv)
    if args.cmd == "collect":
        from filings.collect import main as run
    elif args.cmd in ("pool", "prelabel", "split", "review", "build"):
        from filings import labelling

        run = getattr(labelling, args.cmd)
    elif args.cmd == "baseline-llm":
        from filings.baselines import llm_main as run
    elif args.cmd == "baseline-tfidf":
        from filings.baselines import tfidf_main as run
    elif args.cmd == "train":
        from filings.train import main as run
    elif args.cmd == "predict":
        from filings.predict import main as run
    else:
        from filings.evaluate import main as run
    run(args)


if __name__ == "__main__":
    main()
