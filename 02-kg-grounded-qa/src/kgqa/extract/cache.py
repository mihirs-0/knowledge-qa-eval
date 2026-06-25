"""Cache extracted triples to disk.

REBEL extraction is the slow part (a relation model over thousands of sentences on CPU),
and it does not depend on the generator. Caching it to disk means: (1) the expensive
REBEL pass runs once, with only REBEL in memory — never alongside FLAN-T5-large, avoiding
a two-big-models RAM spike; and (2) re-running the comparison (or tuning the generator) is
instant because the triples are already extracted.
"""

from __future__ import annotations

import json
import os

from ..schema import Triple


def _to_dict(t: Triple) -> dict:
    return {"s": t.subject, "r": t.relation, "o": t.object,
            "src": t.source_sentence, "title": t.source_title}


def _from_dict(d: dict) -> Triple:
    return Triple(d["s"], d["r"], d["o"], source_sentence=d.get("src"), source_title=d.get("title"))


def build_cache(examples, extract_fn, path: str, progress: bool = True) -> None:
    import sys
    import time

    cache, t0 = {}, time.time()
    for i, ex in enumerate(examples, start=1):
        cache[ex.qid] = [_to_dict(t) for t in extract_fn(ex)]
        if progress and (i % 10 == 0 or i == len(examples)):
            print(f"  [cache {i}/{len(examples)}] {i/(time.time()-t0+1e-9):.2f} q/s", file=sys.stderr, flush=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, ensure_ascii=False)


def cached_extractor(path: str):
    """Return an extractor function `KGExample -> list[Triple]` backed by a cache file."""
    with open(path, "r", encoding="utf-8") as fh:
        cache = json.load(fh)
    return lambda ex: [_from_dict(d) for d in cache.get(ex.qid, [])]
