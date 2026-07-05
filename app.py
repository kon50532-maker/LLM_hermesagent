# -*- coding: utf-8 -*-
"""
Telegram AI Agent Bot + Gradio 控制面板（精緻版）
==================================================
功能整合：
  • Hermes AIAgent（OpenRouter / gpt-4o-mini）
  • Brave Search + Firecrawl 網頁爬取
  • Telegram Bot（polling 模式，背景執行緒）
  • 對話紀錄自動儲存為 JSON 與 CSV（utf-8-sig，Excel 中文不亂碼）
  • 精緻化 Gradio 介面：深色終端機風格

部署：
  1. 複製 .env.example → .env 並填入 API Key（本地開發用）
  2. 在 GitHub / HuggingFace Spaces 的 Secrets 設定同名環境變數
  3. python app.py   或   直接 push → 平台自動執行 app.py

注意：本版本不使用 nest_asyncio。Bot 在獨立背景執行緒啟動，
避免與 Gradio 的 uvicorn 事件迴圈衝突。
"""

import os
import csv
import json
import yaml
import asyncio
import threading
import datetime
from pathlib import Path

# ── 本地開發：自動載入 .env（生產環境不需要，忽略缺失）──
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv 未安裝時靜默跳過

import gradio as gr

from run_agent import AIAgent
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, ContextTypes, filters


# =========================================================
# 安全檢查：偵測 nest_asyncio 是否已修補 asyncio.run
# =========================================================
_run_qualname = getattr(asyncio.run, "__qualname__", "")
_run_module   = getattr(asyncio.run, "__module__", "")
if "nest_asyncio" in _run_module or "_patch_asyncio" in _run_qualname:
    raise RuntimeError(
        "偵測到 asyncio.run 已被 nest_asyncio 永久修補。\n"
        "請重新啟動 Kernel / Runtime 後再執行本程式：\n"
        "  - Google Colab：執行階段 → 重新啟動工作階段\n"
        "  - Jupyter：Kernel → Restart Kernel\n"
        "  - 一般終端機執行不會有此問題。"
    )
del _run_qualname, _run_module


# =========================================================
# 常數 & 預設值
# =========================================================
DEFAULT_MODEL = "openai/gpt-4o-mini"
HISTORY_DIR   = Path("chat_history")
HISTORY_DIR.mkdir(exist_ok=True)

# 環境變數預填（部署平台在 Secrets 設好後，UI 欄位可省略手動輸入）
_ENV_OPENROUTER = os.getenv("OPENROUTER_API_KEY", "")
_ENV_TELEGRAM   = os.getenv("TELEGRAM_BOT_TOKEN", "")
_ENV_BRAVE      = os.getenv("BRAVE_SEARCH_API_KEY", "")
_ENV_FIRECRAWL  = os.getenv("FIRECRAWL_API_KEY", "")
_ENV_MODEL      = os.getenv("MODEL_NAME", DEFAULT_MODEL)


# =========================================================
# 全域狀態
# =========================================================
class BotState:
    def __init__(self):
        self.agent:   AIAgent | None    = None
        self.app:     object  | None    = None
        self.thread:  threading.Thread | None = None
        self.loop:    asyncio.AbstractEventLoop | None = None
        self.running: bool              = False
        self.log_lines: list[str]       = []

    def log(self, msg: str) -> None:
        ts   = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.log_lines.append(line)
        self.log_lines = self.log_lines[-300:]
        print(line, flush=True)

    def get_log_text(self) -> str:
        return "\n".join(self.log_lines)


STATE = BotState()


# =========================================================
# 對話紀錄：JSON + CSV（utf-8-sig）
# =========================================================
def _json_path(chat_id: int) -> Path:
    return HISTORY_DIR / f"{chat_id}.json"

def _csv_path(chat_id: int) -> Path:
    return HISTORY_DIR / f"{chat_id}.csv"


def load_history(chat_id: int) -> list:
    path = _json_path(chat_id)
    if path.exists():
        with open(path, "r", encoding="utf-8-sig") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []


def save_history(chat_id: int, history: list) -> None:
    with open(_json_path(chat_id), "w", encoding="utf-8-sig") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    with open(_csv_path(chat_id), "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "role", "text"])
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def append_history(chat_id: int, role: str, text: str) -> None:
    history = load_history(chat_id)
    history.append({
        "role":      role,
        "text":      text,
        "timestamp": datetime.datetime.now().isoformat(),
    })
    save_history(chat_id, history)


# =========================================================
# Hermes 設定檔
# =========================================================
def write_hermes_config() -> None:
    hermes_dir = os.path.expanduser("~/.hermes")
    os.makedirs(hermes_dir, exist_ok=True)
    config = {"web": {"search_backend": "brave-free", "extract_backend": "firecrawl"}}
    with open(os.path.join(hermes_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True)


# =========================================================
# Telegram 訊息處理
# =========================================================
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id   = update.message.chat_id
    user_text = update.message.text

    append_history(chat_id, "user", user_text)
    STATE.log(f"⬇  chat={chat_id}  {user_text[:60]}")

    try:
        # agent.chat() 是同步阻塞呼叫，丟到獨立執行緒避免佔用 Bot 迴圈
        reply = await asyncio.to_thread(STATE.agent.chat, user_text)
    except Exception as e:
        reply = f"⚠️ Agent 錯誤：{e}"
        STATE.log(f"✗ Agent 錯誤: {e}")

    append_history(chat_id, "assistant", reply)
    STATE.log(f"⬆  chat={chat_id}  {reply[:60]}")
    await update.message.reply_text(reply[:4096])


# =========================================================
# 啟動 / 停止 Bot（背景執行緒）
# =========================================================
def _run_bot_blocking() -> None:
    """
    在背景執行緒中執行 run_polling。
    stop_signals=None：避免在非主執行緒呼叫 signal.set_wakeup_fd() 而報錯。
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    STATE.loop = loop
    try:
        STATE.app.run_polling(stop_signals=None)
    except Exception as e:
        STATE.log(f"✗ Bot 執行錯誤：{e}")
    finally:
        STATE.running = False
        STATE.loop    = None
        STATE.log("● Bot 已完全停止。")


def start_bot(
    openrouter_key: str,
    brave_key: str,
    firecrawl_key: str,
    telegram_token: str,
    model_name: str,
) -> tuple[str, str]:
    if STATE.running:
        return "⚠️ Bot 已在執行中，請先停止再重新啟動。", STATE.get_log_text()

    # 優先使用 UI 輸入；若空白則 fallback 至環境變數
    openrouter_key = openrouter_key.strip() or _ENV_OPENROUTER
    telegram_token = telegram_token.strip() or _ENV_TELEGRAM
    brave_key      = brave_key.strip()      or _ENV_BRAVE
    firecrawl_key  = firecrawl_key.strip()  or _ENV_FIRECRAWL
    model_name     = model_name.strip()     or _ENV_MODEL

    if not telegram_token:
        return "✗ 必填：請輸入 Telegram Bot Token（或設定環境變數 TELEGRAM_BOT_TOKEN）。", STATE.get_log_text()
    if not openrouter_key:
        return "✗ 必填：請輸入 OpenRouter API Key（或設定環境變數 OPENROUTER_API_KEY）。", STATE.get_log_text()

    os.environ["OPENROUTER_API_KEY"] = openrouter_key
    if brave_key:
        os.environ["BRAVE_SEARCH_API_KEY"] = brave_key
    if firecrawl_key:
        os.environ["FIRECRAWL_API_KEY"] = firecrawl_key

    write_hermes_config()

    try:
        STATE.agent = AIAgent(model=model_name, quiet_mode=True)
    except Exception as e:
        return f"✗ 建立 Agent 失敗：{e}", STATE.get_log_text()

    try:
        STATE.app = ApplicationBuilder().token(telegram_token).build()
        STATE.app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)
        )
    except Exception as e:
        return f"✗ 建立 Telegram Bot 失敗：{e}", STATE.get_log_text()

    STATE.running = True
    STATE.thread  = threading.Thread(target=_run_bot_blocking, daemon=True)
    STATE.thread.start()

    STATE.log(f"✓ Bot 啟動  model={model_name}")
    return "✓ Bot 已啟動，可在 Telegram 開始對話。", STATE.get_log_text()


def stop_bot() -> tuple[str, str]:
    if not STATE.running or STATE.app is None or STATE.loop is None:
        return "⚠️ Bot 目前未在執行。", STATE.get_log_text()
    try:
        # call_soon_threadsafe：從 Gradio 執行緒安全地送停止指令進 Bot 迴圈
        STATE.loop.call_soon_threadsafe(STATE.app.stop_running)
        STATE.log("⏸  已送出停止指令…")
    except Exception as e:
        STATE.log(f"✗ 停止失敗：{e}")
        return f"✗ 停止失敗：{e}", STATE.get_log_text()
    return "⏸ 已送出停止指令，請稍候。", STATE.get_log_text()


def refresh_log() -> str:
    return STATE.get_log_text()


# =========================================================
# 對話紀錄匯出
# =========================================================
def export_history(chat_id_str: str) -> tuple:
    if not chat_id_str.strip():
        return None, None, "✗ 請輸入 chat_id。"
    try:
        chat_id = int(chat_id_str.strip())
    except ValueError:
        return None, None, "✗ chat_id 必須為純數字。"

    jp = _json_path(chat_id)
    cp = _csv_path(chat_id)
    if not jp.exists():
        return None, None, f"⚠ 找不到 chat_id={chat_id} 的紀錄。"
    count = len(load_history(chat_id))
    return str(jp), str(cp), f"✓ chat_id={chat_id}  共 {count} 筆對話。"


def list_available_chats() -> str:
    files = sorted(HISTORY_DIR.glob("*.json"))
    if not files:
        return "尚無任何對話紀錄。"
    lines = []
    for f in files:
        try:
            with open(f, encoding="utf-8-sig") as fh:
                count = len(json.load(fh))
        except Exception:
            count = "?"
        lines.append(f"  {f.stem}   ({count} 筆)")
    return "chat_id 清單：\n" + "\n".join(lines)


# =========================================================
# 自訂 CSS（深色終端機風格）
# =========================================================
CUSTOM_CSS = """
:root {
    --bg:     #0D0F14;
    --panel:  #161B24;
    --border: #252D3A;
    --accent: #00D4FF;
    --green:  #00C896;
    --red:    #FF5555;
    --text:   #E8EDF5;
    --muted:  #6B7A92;
    --mono:   'JetBrains Mono', 'Fira Code', monospace;
    --sans:   'Inter', system-ui, sans-serif;
}

body, .gradio-container, .main, footer {
    background: var(--bg) !important;
}
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto;
    padding: 24px 32px !important;
}

h1, h2, h3, .markdown h1, .markdown h2, .markdown h3 {
    font-family: var(--mono) !important;
    color: var(--accent) !important;
    letter-spacing: -0.02em;
}

label span, .block > label > span {
    font-family: var(--mono) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.10em !important;
    color: var(--muted) !important;
    margin-bottom: 4px;
}

input[type="text"], input[type="password"], textarea, .gr-input, .gr-textarea {
    background: #0A0C10 !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
    font-size: 0.85rem !important;
    padding: 8px 12px !important;
    transition: border-color 0.2s;
}
input:focus, textarea:focus {
    border-color: var(--accent) !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(0,212,255,0.12) !important;
}

textarea[readonly], textarea[disabled] {
    background: #080A0E !important;
    color: var(--green) !important;
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
    line-height: 1.6 !important;
    border-color: #1E2A1E !important;
}

button.primary {
    background: linear-gradient(135deg, #00D4FF 0%, #0099CC 100%) !important;
    color: #000 !important;
    font-family: var(--mono) !important;
    font-weight: 700 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.06em !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 10px 20px !important;
    cursor: pointer;
    transition: opacity 0.15s, transform 0.1s;
}
button.primary:hover { opacity: 0.88; transform: translateY(-1px); }

button.secondary {
    background: transparent !important;
    color: var(--red) !important;
    font-family: var(--mono) !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.06em !important;
    border: 1px solid var(--red) !important;
    border-radius: 6px !important;
    padding: 10px 20px !important;
    cursor: pointer;
    transition: background 0.15s;
}
button.secondary:hover { background: rgba(255,85,85,0.08) !important; }

button:not(.primary):not(.secondary) {
    background: transparent !important;
    color: var(--muted) !important;
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    padding: 8px 14px !important;
    cursor: pointer;
    transition: border-color 0.15s, color 0.15s;
}
button:not(.primary):not(.secondary):hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}

hr { border-color: var(--border) !important; margin: 28px 0 !important; }
.file-preview { background: var(--panel) !important; border-color: var(--border) !important; }
footer { display: none !important; }
"""

HEADER_HTML = """
<div style="
    font-family:'JetBrains Mono','Fira Code',monospace;
    padding:28px 0 18px;
    border-bottom:1px solid #252D3A;
    margin-bottom:24px;
">
    <div style="display:flex;align-items:center;gap:14px;">
        <span style="font-size:2rem;">🤖</span>
        <div>
            <div style="font-size:1.4rem;font-weight:700;color:#00D4FF;letter-spacing:-0.02em;line-height:1.1;">
                TELEGRAM AI AGENT
            </div>
            <div style="font-size:0.72rem;color:#6B7A92;letter-spacing:0.14em;margin-top:4px;text-transform:uppercase;">
                Control Panel &nbsp;·&nbsp; Hermes + OpenRouter
            </div>
        </div>
    </div>
</div>
"""

_sec = lambda t: f"<div style='font-family:monospace;font-size:0.7rem;letter-spacing:0.12em;color:#6B7A92;text-transform:uppercase;margin-bottom:14px;'>── {t} ──</div>"
SECTION_CONFIG = _sec("設定 / Configuration")
SECTION_LOG    = _sec("執行紀錄 / Live Log")
SECTION_EXPORT = f"<div style='margin-top:8px;'>{_sec('對話匯出 / Export History')}</div>"


# =========================================================
# Gradio 介面
# =========================================================
with gr.Blocks(
    title="Telegram AI Agent 控制面板",
    css=CUSTOM_CSS,
    theme=gr.themes.Base(
        primary_hue="cyan",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
    ),
) as demo:

    gr.HTML(HEADER_HTML)

    with gr.Row(equal_height=False):
        # ── 左欄：設定 ──
        with gr.Column(scale=5):
            gr.HTML(SECTION_CONFIG)
            openrouter_key = gr.Textbox(
                label="OpenRouter API Key",
                type="password",
                placeholder="sk-or-...  （或設 OPENROUTER_API_KEY 環境變數）",
                value=("*" * 8) if _ENV_OPENROUTER else "",
            )
            telegram_token = gr.Textbox(
                label="Telegram Bot Token",
                type="password",
                placeholder="1234567890:AAF...  （或設 TELEGRAM_BOT_TOKEN 環境變數）",
                value=("*" * 8) if _ENV_TELEGRAM else "",
            )
            model_name = gr.Textbox(
                label="模型",
                value=_ENV_MODEL,
                placeholder="openai/gpt-4o-mini",
            )
            brave_key = gr.Textbox(
                label="Brave Search API Key（選填）",
                type="password",
                placeholder="BSA...  （或設 BRAVE_SEARCH_API_KEY 環境變數）",
                value=("*" * 8) if _ENV_BRAVE else "",
            )
            firecrawl_key = gr.Textbox(
                label="Firecrawl API Key（選填）",
                type="password",
                placeholder="fc-...  （或設 FIRECRAWL_API_KEY 環境變數）",
                value=("*" * 8) if _ENV_FIRECRAWL else "",
            )
            with gr.Row():
                start_btn = gr.Button("▶  啟動 Bot", variant="primary")
                stop_btn  = gr.Button("■  停止 Bot", variant="secondary")
            status_box = gr.Textbox(
                label="狀態",
                interactive=False,
                lines=2,
                placeholder="等待操作…",
            )

        # ── 右欄：Log 終端機 ──
        with gr.Column(scale=7):
            gr.HTML(SECTION_LOG)
            log_box = gr.Textbox(
                label="",
                interactive=False,
                lines=20,
                max_lines=20,
                placeholder="[ 啟動後將顯示即時 log… ]",
            )
            refresh_btn = gr.Button("⟳  重新整理 Log")

    # ── 匯出區 ──
    gr.HTML(SECTION_EXPORT)
    with gr.Row():
        with gr.Column(scale=4):
            list_btn      = gr.Button("📋  列出所有 chat_id")
            chat_list_box = gr.Textbox(
                label="可用的 chat_id",
                lines=6,
                interactive=False,
                placeholder="點擊「列出」後顯示…",
            )
        with gr.Column(scale=6):
            chat_id_input = gr.Textbox(
                label="輸入 chat_id（純數字）",
                placeholder="e.g. 123456789",
            )
            export_btn    = gr.Button("⬇  匯出 JSON / CSV", variant="primary")
            export_status = gr.Textbox(label="匯出結果", interactive=False, lines=1)
            with gr.Row():
                json_file = gr.File(label="JSON 下載")
                csv_file  = gr.File(label="CSV 下載")

    # ── 事件綁定 ──
    start_btn.click(
        fn=start_bot,
        inputs=[openrouter_key, brave_key, firecrawl_key, telegram_token, model_name],
        outputs=[status_box, log_box],
    )
    stop_btn.click(fn=stop_bot,              outputs=[status_box, log_box])
    refresh_btn.click(fn=refresh_log,        outputs=[log_box])
    list_btn.click(fn=list_available_chats,  outputs=[chat_list_box])
    export_btn.click(
        fn=export_history,
        inputs=[chat_id_input],
        outputs=[json_file, csv_file, export_status],
    )


# =========================================================
# 入口點
# =========================================================
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",   # 允許外部連線（容器 / 雲端部署需要）
        server_port=int(os.getenv("PORT", 7860)),
        show_error=True,
    )
