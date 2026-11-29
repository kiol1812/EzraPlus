# Retrieval evaluation over the lab documentation: uv run python evals/retrieval.py
# Needs EZRA_KNOWLEDGE_PATHS (or lab.env) pointing at the Lab Server docs/ folder. Update CASES when they change.

import sys
from typing import Callable, List, Optional, Tuple, Union

from ezra import labenv
from ezra.knowledge import KnowledgeBase, default_index_path, knowledge_paths
from ezra.knowledge.retrieval import combine, tokenize
from ezra.llm import LLMClient

# (query, expected chunk id suffix, or a tuple of suffixes when the overview in
# server.md and a detailed guide both answer it)
CASES: List[Tuple[str, Union[str, Tuple[str, ...]]]] = [
    # server.md: the overview from the Lab Server docs
    ("怎麼從 Windows 遠端連到實驗室主機？", "Remote Control > Windows Remote Control"),
    (
        "遠端連線一進去就閃退怎麼辦",
        ("Remote Control > Setup (for new user)", "SSH 與遠端連線 > 遠端桌面"),
    ),
    ("開機要選哪個系統", "Quick Start"),
    ("怎麼讓新帳號可以用 sudo", "Create User"),
    ("what is the default shell for new users", "Create User"),
    (
        "Gitea 是做什麼用的",
        ("Usage > Gitea", "Gitea Actions 使用指引 > 什麼時候用 Gitea Actions"),
    ),
    # system/
    ("主機的 IP 是多少", "主機環境與規範 > 網路與服務"),
    ("資料集要放在哪裡", "主機環境與規範 > 目錄"),
    (
        "跑實驗前會檢查 GPU 資源嗎",
        (
            "GPU 資源管理（GPU lease） > 沒有指定 GPU= 時",
            "uv（Python 專案管理） > 主機上的 uv 是包裝過的",
        ),
    ),
    (
        "what happens if I run python without setting GPU=",
        "GPU 資源管理（GPU lease） > 沒有指定 GPU= 時",
    ),
    ("GPU lease 要保留多少才夠", "GPU 資源管理（GPU lease） > 保留多少才夠"),
    (
        "哪裡可以看到誰在用 GPU 和過去的使用紀錄",
        (
            "資源狀態頁面（lab-status） > 頁面上有什麼",
            "資源狀態頁面（lab-status） > 怎麼用這個頁面",
        ),
    ),
    (
        "how do I use Ezra in my project",
        ("Ezra（實驗室助理） > 啟動與指令", "Usage > Ezra（實驗室助理）"),
    ),
    ("how do I add a new account", "管理員維運 > 新增成員"),
    ("主機 IP 換了要改哪些地方", "管理員維運 > 主機 IP 變更"),
    (
        "怎麼重啟資源狀態頁面",
        "管理員維運 > 檢查與重啟服務（資源狀態頁面、Ollama、Gitea、W&B）",
    ),
    ("換管理員時要交接哪些帳號", "管理員交接 > 要移交的帳號與權限"),
    # tools/ and templates/
    ("W&B API key 要設定在哪", "第一次設定 > 設定 W&B API key"),
    ("workflow_dispatch 要怎麼新增參數", "Workflow 逐段說明 > 觸發與參數"),
    (
        "Gitea Actions 的 job 最多可以跑多久",
        "Workflow 逐段說明 > runs-on、job 容器與執行時間上限",
    ),
    (
        "有沒有可以直接複製的 workflow 範本",
        ("gitea-actions/train.yaml (1/2)", "第一次設定 > 加入 workflow"),
    ),
    ("怎麼用 SSH clone Gitea 的 repository", "git 與 Gitea > 連線方式：SSH"),
    (
        "requirements.txt 怎麼轉成 uv",
        "uv（Python 專案管理） > 從 pip / requirements.txt 轉換",
    ),
    ("job 裡需要 libgl1 要怎麼裝", "Docker 與 job 的執行環境 > 需要系統套件時"),
    ("fish 裡 for 迴圈怎麼寫", "fish（預設 shell） > 和 bash 不同的地方"),
    ("how do I install a tool without sudo", "Arch Linux > 套件"),
    ("怎麼把資料集傳到主機", "SSH 與遠端連線 > 傳檔案"),
    ("VS Code 怎麼連到主機", "SSH 與遠端連線 > VS Code Remote-SSH"),
    ("tmux 怎麼接回之前的 session", "tmux（斷線後繼續執行） > 基本用法"),
    ("PyTorch 說 no kernel image is available", "PyTorch 與 CUDA > 確認 GPU 可以用"),
    ("CUDA out of memory 怎麼辦", "PyTorch 與 CUDA > 記憶體不夠時"),
    ("在主機上執行時 wandb 要怎麼登入", "Weights & Biases（W&B） > 在主機上使用"),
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
        matches = set()
        for suffix in (expected,) if isinstance(expected, str) else expected:
            found = {i for i, chunk_id in enumerate(ids) if chunk_id.endswith(suffix)}
            if not found:
                print(f"No chunk ends with {suffix!r}; update CASES.")
                return 1
            matches |= found
        sparse = knowledge._bm25.scores(tokenize(query))
        dense, note = knowledge.dense_scores(query)
        if note:
            print(f"Note: {note}")
        signals.append((query, matches, sparse, dense))

    hybrid_ok = True
    for name, scorer in METHODS:
        hit1 = hit3 = 0
        misses = []
        for query, expected, sparse, dense in signals:
            scores = scorer(sparse, dense)
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            hit1 += order[0] in expected
            hit3 += any(i in expected for i in order[:3])
            if order[0] not in expected:
                misses.append(query)
        print(f"{name:<7} hit@1={hit1}/{len(CASES)}  hit@3={hit3}/{len(CASES)}")
        for query in misses:
            print(f"        miss: {query}")
        if name == "hybrid":
            hybrid_ok = hit3 == len(CASES)
    return 0 if hybrid_ok else 1


if __name__ == "__main__":
    sys.exit(main())
