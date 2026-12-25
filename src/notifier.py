"""Lightweight Telegram real-time notifier for Metaculus live bot runs.

Features:
- Reads `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` from `.env` / environment variables.
- Silently skips if unconfigured (never interrupts or fails the main pipeline).
- Anti-spam policy: sends only when `submitted_ok > 0` or `failed > 0` or on unhandled
  main-flow exception, unless `notify_always=True` (`--notify-always`) is passed.
- Uses `httpx` to call Telegram Bot API `sendMessage` with
  `disable_web_page_preview=True` and a 10s timeout; failures only log a warning.
- Keeps message length strictly below 3500 characters.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

from src.config import DEFAULT_ENV_PATH

logger = logging.getLogger(__name__)

MAX_TELEGRAM_MESSAGE_LEN = 3450
DEFAULT_TELEGRAM_TIMEOUT_SECONDS = 10.0


def _truncate_text(text: str, max_len: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(1, max_len - 1)].rstrip() + "…"


def _compact_prediction_display(item: dict[str, Any]) -> str:
    summary = str(item.get("prediction_summary") or "").strip()
    if not summary:
        return "N/A"
    # Trim verbose tail fields to keep mobile Telegram notifications concise.
    q_type = str(item.get("type") or "")
    if q_type in ("numeric", "discrete"):
        # e.g. "med=7.5 [3.5, 12.0] | cdf_len=17/17 | max_step=..." -> "med=7.5 [3.5, 12.0] (CDF 17)"
        parts = [p.strip() for p in summary.split("|")]
        base = parts[0]
        cdf_len = item.get("cdf_length")
        if cdf_len is not None:
            return f"{base} (CDF {cdf_len})"
        return base
    if q_type == "binary":
        # e.g. "P(Yes)=0.0400 (raw=0.04)" -> "P(Yes)=0.0400"
        return summary.split(" (raw=", 1)[0].strip()
    if q_type == "multiple_choice":
        return _truncate_text(summary.split("(sum=", 1)[0].strip(), 110)
    return _truncate_text(summary, 110)


def should_send_notification(
    *,
    submitted_ok: int,
    failed: int,
    fatal_error: Optional[BaseException] = None,
    notify_always: bool = False,
) -> bool:
    """Anti-spam gate: notify only on new submissions, failures, fatal errors, or `--notify-always`."""
    if notify_always:
        return True
    if fatal_error is not None:
        return True
    return submitted_ok > 0 or failed > 0


def format_live_run_message(
    *,
    tournament: str,
    dry_run: bool,
    scanned: int,
    already_forecasted: int,
    submitted_ok: int,
    failed: int,
    items: list[dict[str, Any]],
    fatal_error: Optional[BaseException] = None,
    max_len: int = MAX_TELEGRAM_MESSAGE_LEN,
) -> str:
    """Build a concise Telegram summary strictly under 3500 characters."""
    mode_tag = " [DRY-RUN]" if dry_run else ""

    if fatal_error is not None:
        header = f"🚨 Metaculus [{tournament}]{mode_tag} 运行异常"
        lines = [
            header,
            f"统计: 扫描 {scanned} | 新提交 {submitted_ok} | 已跳过 {already_forecasted} | 失败 {failed}",
            "",
            "⚠️ 失败告警",
            f"- 主流程异常: {type(fatal_error).__name__}: {_truncate_text(str(fatal_error), 600)}",
        ]
        return "\n".join(lines)[:max_len]

    if failed > 0:
        icon = "⚠️"
    elif dry_run:
        icon = "🧪"
    else:
        icon = "✅"

    header = (
        f"{icon} Metaculus [{tournament}]{mode_tag} | "
        f"新提交 {submitted_ok} | 已跳过 {already_forecasted} | 失败 {failed}"
    )
    lines: list[str] = [header]

    submitted_items = [
        it for it in items if it.get("status") in ("submitted_ok", "dry_run_ok")
    ]
    failed_items = [it for it in items if it.get("status") == "failed"]

    if submitted_items:
        lines.append("")
        for it in submitted_items:
            pid = it.get("post_id")
            q_type = it.get("type", "?")
            title = _truncate_text(str(it.get("title") or ""), 64)
            pred_disp = _compact_prediction_display(it)
            elapsed = float(it.get("total_seconds") or 0.0)
            url = str(it.get("url") or "").strip()
            entry_lines = [
                f"• #{pid} [{q_type}] {title}",
                f"  预测: {pred_disp} | 耗时: {elapsed:.1f}s",
            ]
            if url:
                entry_lines.append(f"  {url}")
            lines.extend(entry_lines)

    failure_block: list[str] = []
    if failed_items:
        failure_block.append("")
        failure_block.append("⚠️ 失败告警")
        for it in failed_items:
            pid = it.get("post_id")
            q_type = it.get("type", "?")
            errs = it.get("validation_errors") or []
            reason = _truncate_text("; ".join(str(e) for e in errs) or "Unknown error", 180)
            failure_block.append(f"- #{pid} [{q_type}] {reason}")

    if not submitted_items and not failed_items:
        lines.append(f"扫描开放题: {scanned} 题（无新提交、无失败）")

    # Combine while preserving header & failure alerts within max_len (< 3500 chars).
    full_lines = lines + failure_block
    msg = "\n".join(full_lines)
    if len(msg) <= max_len:
        return msg

    # If too long, preserve failure block and truncate submitted items cleanly.
    failure_text = "\n".join(failure_block)
    suffix = "\n…(部分条目已省略)"
    budget_for_body = max_len - len(failure_text) - len(suffix)
    if budget_for_body < len(header) + 20:
        return (header + "\n" + failure_text)[: max_len - len(suffix)] + suffix

    kept_lines: list[str] = []
    used = 0
    for ln in lines:
        add_len = len(ln) + (1 if kept_lines else 0)
        if used + add_len > budget_for_body:
            break
        kept_lines.append(ln)
        used += add_len

    result = "\n".join(kept_lines) + suffix + failure_text
    return result[:max_len]


class TelegramNotifier:
    """Lightweight Telegram Bot API client (`sendMessage`, 10s timeout, never raises)."""

    def __init__(
        self,
        *,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        timeout_seconds: float = DEFAULT_TELEGRAM_TIMEOUT_SECONDS,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        if (bot_token is None or chat_id is None) and DEFAULT_ENV_PATH.exists():
            load_dotenv(dotenv_path=DEFAULT_ENV_PATH, override=False)

        self.bot_token = (
            bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
        ).strip()
        self.chat_id = (
            chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")
        ).strip()
        self.timeout_seconds = float(timeout_seconds)
        self._http_client = http_client

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def send_text(self, text: str) -> bool:
        """Send plain text via Telegram `sendMessage`. Returns True on success, False otherwise."""
        if not self.is_configured:
            logger.debug("Telegram notifier skipped: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not configured.")
            return False

        safe_text = text[:MAX_TELEGRAM_MESSAGE_LEN]
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": safe_text,
            "disable_web_page_preview": True,
        }
        try:
            if self._http_client is not None:
                resp = self._http_client.post(url, json=payload, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=httpx.Timeout(self.timeout_seconds)) as client:
                    resp = client.post(url, json=payload)

            if resp.status_code != 200:
                logger.warning(
                    "Telegram sendMessage failed with HTTP %d: %s",
                    resp.status_code,
                    resp.text[:200],
                )
                return False

            data = resp.json()
            if isinstance(data, dict) and data.get("ok") is False:
                logger.warning("Telegram sendMessage returned ok=false: %s", str(data)[:200])
                return False

            logger.info("Telegram notification sent successfully (len=%d chars).", len(safe_text))
            return True
        except Exception as exc:
            logger.warning("Telegram sendMessage error (ignored): %s: %s", type(exc).__name__, exc)
            return False

    def notify_run(
        self,
        summary: Any,
        *,
        notify_always: bool = False,
    ) -> bool:
        """Format and send a LiveRunSummary respecting the anti-spam policy."""
        if not self.is_configured:
            logger.debug("Telegram notifier unconfigured; skipping notification.")
            return False

        submitted_ok = int(getattr(summary, "submitted_ok", 0))
        failed = int(getattr(summary, "failed", 0))
        if not should_send_notification(
            submitted_ok=submitted_ok,
            failed=failed,
            fatal_error=None,
            notify_always=notify_always,
        ):
            logger.info(
                "Telegram notification suppressed by anti-spam policy (submitted_ok=0, failed=0)."
            )
            return False

        msg = format_live_run_message(
            tournament=str(getattr(summary, "tournament", "unknown")),
            dry_run=bool(getattr(summary, "dry_run", False)),
            scanned=int(getattr(summary, "scanned", 0)),
            already_forecasted=int(getattr(summary, "already_forecasted", 0)),
            submitted_ok=submitted_ok,
            failed=failed,
            items=list(getattr(summary, "items", []) or []),
        )
        return self.send_text(msg)

    def notify_exception(
        self,
        *,
        tournament: str,
        dry_run: bool,
        error: BaseException,
    ) -> bool:
        """Send an immediate alert when the main runner raises an unhandled exception."""
        if not self.is_configured:
            return False
        msg = format_live_run_message(
            tournament=tournament,
            dry_run=dry_run,
            scanned=0,
            already_forecasted=0,
            submitted_ok=0,
            failed=1,
            items=[],
            fatal_error=error,
        )
        return self.send_text(msg)
