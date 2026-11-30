import json
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

from ezra.gpu.gpu_lease import (
    active_leases,
    gpu_memory,
    ollama_loaded,
    ollama_root,
    printable,
)

from .base import Tool

TIMEOUT = 3


def gib(mib: Optional[float]) -> str:
    return "未知" if mib is None else f"{mib / 1024:.1f} GiB"


def since(timestamp: float) -> str:
    minutes = int((time.time() - timestamp) // 60)
    return (
        f"{minutes // 60} 小時 {minutes % 60} 分" if minutes >= 60 else f"{minutes} 分"
    )


def experiment_room(total: int, used: int, reserved: int, ollama: int) -> int:
    """Memory a new experiment can get: Ollama models are unloaded for it, and
    other leases keep their reservations."""
    return max(min(total - used + ollama, total - reserved), 0)


def gpu_line(
    name: str, total: int, used: int, reserved: int, models: Dict[str, int]
) -> str:
    ollama = sum(models.values())
    line = (
        f"GPU{' ' + name if name else ''}：已用 {gib(used)} / {gib(total)}，lease 保留 {gib(reserved)}。"
        f"新實驗可用 {gib(experiment_room(total, used, reserved, ollama))}"
    )
    if ollama:
        line += f"（含實驗開始時會讓出的 Ollama 模型 {gib(ollama)}）"
    return line + "。"


def span(start: float, end: float) -> str:
    layout = "%m/%d %H:%M"
    return (
        f"{time.strftime(layout, time.localtime(start))}–"
        f"{time.strftime(layout, time.localtime(end))}"
    )


def format_status(data: dict) -> List[str]:
    """Summary of a lab-status /api/status response, for the user and the model."""
    lines = [f"公告：{item['text']}" for item in data.get("announcements", [])]
    gpu, host = data.get("gpu"), data["host"]
    models = data.get("ollama_models", {})
    if gpu:
        lines.append(
            gpu_line(
                gpu["name"],
                gpu["total_mib"],
                gpu["used_mib"],
                data.get("reserved_mib", 0),
                models,
            )
            + f" 使用率 {gpu['util_percent']}%。"
        )
    lines.append(
        f"主機：CPU {host['cpu_percent']:.0f}%（{host['cpus']} 核），"
        f"記憶體 {gib(host['ram_used_mib'])} / {gib(host['ram_total_mib'])}。"
    )
    leases = data.get("leases", [])
    lines.append(f"GPU lease（{len(leases)}）：" if leases else "GPU lease：無。")
    for lease in leases:
        what = (
            f"Gitea Actions {lease['job']}"
            if lease["source"] == "actions"
            else lease["command"]
        )
        lines.append(
            f"- {lease['owner']}：{what[:100]}，保留 {gib(lease['vram_mib'])}，"
            f"實際使用 {gib(lease['gpu_mib'])}，已執行 {since(lease['started_at'])}"
        )
    for p in data.get("gpu_processes", []):
        if p["kind"] == "unknown":
            lines.append(
                f"- 未登記的 GPU 使用（沒有 lease）：{p['user']} 的 {p['command'][:80]}"
                f"（PID {p['pid']}），{gib(p['gpu_mib'])}"
            )
    for p in data.get("heavy_processes", []):
        if p["kind"] == "unknown":
            lines.append(
                f"- 未登記的高負載程序：{p['user']} 的 {p['command'][:80]}（PID {p['pid']}），"
                f"CPU {p['cpu_percent']:.0f}%、記憶體 {gib(p['rss_mib'])}"
            )
    booked = data.get("reservations", [])
    if booked:
        lines.append("GPU 預約（未來 7 天，只是登記，不會阻擋其他實驗）：")
    now = time.time()
    for item in booked:
        current = "，進行中" if item["start"] <= now else ""
        note = f"，{item['note']}" if item.get("note") else ""
        lines.append(
            f"- {item['name']}：{gib(item['vram_mib'])}，"
            f"{span(item['start'], item['end'])}{current}{note}"
        )
    if models:
        lines.append(
            "Ollama 已載入（Ezra 的模型）："
            + "、".join(f"{name} {gib(mib)}" for name, mib in models.items())
        )
    return lines


def local_status() -> List[str]:
    """Fallback when lab-status is unreachable: GPU memory, leases and Ollama only."""
    lines = ["（連不到 lab-status，只顯示 GPU 記憶體、lease 與 Ollama）"]
    memory = gpu_memory()
    leases = active_leases()
    models = ollama_loaded(ollama_root())
    if memory:
        reserved = sum(lease.vram_mib for lease in leases)
        lines.append(gpu_line("", memory.total_mib, memory.used_mib, reserved, models))
    lines.append(f"GPU lease（{len(leases)}）：" if leases else "GPU lease：無。")
    lines += [f"- {lease.describe()}" for lease in leases]
    return lines


def status_report(status_url: Optional[str]) -> str:
    """Resource summary from lab-status, or from this host when it is down. Used by
    the gpu_status tool, /status, and the message shown when Ezra cannot load."""
    lines: List[str] = []
    if status_url:
        try:
            with urllib.request.urlopen(
                status_url.rstrip("/") + "/api/status", timeout=TIMEOUT
            ) as response:
                lines = format_status(json.loads(response.read()))
        except (OSError, ValueError, KeyError, urllib.error.URLError):
            lines = []
        if lines:
            lines.append(f"資源狀態頁面（歷史紀錄與事件，回答時請附上）：{status_url}")
    if not lines:
        lines = local_status()
        if status_url:
            lines.append(f"資源狀態頁面 {status_url} 目前連不上。")
    lines.append(
        "使用 GPU 的方式：正式實驗走 Gitea Actions，訓練步驟寫成 "
        "`gpu-lease run --vram <用量> -- uv run train.py`；主機上的短測試用 "
        "`GPU=<用量> uv run train.py`。"
    )
    # Reservations and process command lines come from other accounts.
    return printable("\n".join(lines))


def make_status_tool(status_url: Optional[str]) -> Tool:
    return Tool(
        name="gpu_status",
        description=(
            "Current resource use on the lab machine: GPU memory, how much a new "
            "experiment can get, leases (who reserved how much for which job), processes "
            "using the GPU without a lease, heavy CPU or RAM users, Ezra's own loaded "
            "model, GPU reservations for the next 7 days, announcements from the "
            "administrator, and the link to the resource status page."
        ),
        parameters={"type": "object", "properties": {}},
        func=lambda: status_report(status_url),
    )
