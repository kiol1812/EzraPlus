# Retrieval evaluation over the lab documentation: uv run python evals/retrieval.py
# Needs EZRA_KNOWLEDGE_PATHS (or lab.env) pointing at the Lab Server docs. Update CASES when they change.

import sys
from typing import Callable, List, Optional, Tuple

from ezra import labenv
from ezra.knowledge import KnowledgeBase, default_index_path, knowledge_paths
from ezra.knowledge.retrieval import combine, tokenize
from ezra.llm import LLMClient

# (query, expected chunk id suffix)
CASES = [
    ("怎麼從 Windows 遠端連到實驗室主機？", "Remote Control > Windows Remote Control"),
    ("主機的 IP 是多少", "Remote Control > Windows Remote Control"),
    ("遠端連線一進去就閃退怎麼辦", "Remote Control > Setup (for new user)"),
    ("開機要選哪個系統", "Quick Start"),
    ("how do I add a new account", "Create User"),
    ("怎麼讓新帳號可以用 sudo", "Create User"),
    ("what is the default shell for new users", "Create User"),
    ("跑實驗前會檢查 GPU 資源嗎", "Usage > GPU 資源管理"),
    ("what happens if I run python without setting GPU=", "Usage > GPU 資源管理"),
    ("Gitea 是做什麼用的", "Usage > Gitea"),
    ("哪裡可以看到誰在用 GPU 和過去的使用紀錄", "Usage > 資源狀態頁面"),
    ("how do I use Ezra in my project", "Usage > Ezra（實驗室助理）"),
    ("W&B API key 要設定在哪", "Workshops > Gitea Action (1/3)"),
    ("workflow_dispatch 要怎麼新增參數", "Workshops > Gitea Action (2/3)"),
]


METHODS: List[
    Tuple[str, Callable[[List[float], Optional[List[float]]], List[float]]]
] = [
    ("hybrid", combine),
    ("bm25", lambda sparse, dense: sparse),
    ("dense", lambda sparse, dense: dense if dense is not None else sparse),
]


def main() -> int:
    labenv.apply_defaults()
    if not knowledge_paths():
        print("EZRA_KNOWLEDGE_PATHS is not set.")
        return 1

    knowledge = KnowledgeBase(LLMClient(), knowledge_paths(), default_index_path())
    knowledge.ensure_loaded()
    ids = [chunk.id for chunk in knowledge.chunks]
    print(f"{len(ids)} chunks, embedding model: {knowledge.model}\n")

    signals = []
    for query, expected in CASES:
        matches = [i for i, chunk_id in enumerate(ids) if chunk_id.endswith(expected)]
        if not matches:
            print(f"No chunk ends with {expected!r}; update CASES.")
            return 1
        sparse = knowledge._bm25.scores(tokenize(query))
        dense, note = knowledge.dense_scores(query)
        if note:
            print(f"Note: {note}")
        signals.append((query, matches[0], sparse, dense))

    hybrid_ok = True
    for name, scorer in METHODS:
        hit1 = hit3 = 0
        misses = []
        for query, expected, sparse, dense in signals:
            scores = scorer(sparse, dense)
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            hit1 += order[0] == expected
            hit3 += expected in order[:3]
            if order[0] != expected:
                misses.append(query)
        print(f"{name:<7} hit@1={hit1}/{len(CASES)}  hit@3={hit3}/{len(CASES)}")
        for query in misses:
            print(f"        miss: {query}")
        if name == "hybrid":
            hybrid_ok = hit3 == len(CASES)
    return 0 if hybrid_ok else 1


if __name__ == "__main__":
    sys.exit(main())
