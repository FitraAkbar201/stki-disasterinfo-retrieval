"""Pencarian lewat terminal.

    python -m src.cli "earthquake nepal"
    python -m src.cli --mode semantic "ground shaking in nepal"
    python -m src.cli --mode hybrid "earthquake nepal"
"""
import argparse

from src.config import DEFAULT_MODE, SEARCH_MODES
from src.search_engine import SearchEngine

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cari tweet bencana.")
    parser.add_argument("query", nargs="*")
    parser.add_argument("--mode", choices=SEARCH_MODES, default=DEFAULT_MODE)
    args = parser.parse_args()
    query = " ".join(args.query) or input("Query: ")
    for r in SearchEngine.load_or_build().search(query, mode=args.mode):
        print(f"{r['rank']:>2}. [{r['score']:.4f}] ({r['disaster_type']}, {r['year']}) {r['text']}")
