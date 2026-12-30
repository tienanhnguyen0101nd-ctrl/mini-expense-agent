"""CLI menu tương tác cho Mini Expense Agent (Trợ lý Sổ chi tiêu cá nhân)."""

from __future__ import annotations

import json
import sys

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from src.demos import (
    run_demo_aci_self_correction,
    run_demo_budget_and_loop_guard,
    run_demo_stateless,
)
from src.engine import MinimalAgentEngine
from src.llm_client import OpenAICompatibleClient, has_configured_api_key
from src.storage import ExpenseStorage
from src.tools import create_tool_executors, get_tool_schemas

SAMPLE_CHAT_PROMPT = (
    "Tôi vừa ăn phở 50k và mua sách 120k. Ghi lại rồi tính xem "
    "tiền ăn uống đang chiếm bao nhiêu % tổng chi tiêu?"
)


def _configure_utf8_stdio() -> None:
    """Đảm bảo terminal Windows hiển thị tốt tiếng Việt UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def _show_expenses_file(storage: ExpenseStorage, console: Console) -> None:
    """Hiển thị nhanh nội dung file data/expenses.json."""
    expenses = storage.load_expenses()
    raw_json = json.dumps(expenses, ensure_ascii=False, indent=2)
    console.print(
        Panel(
            Syntax(raw_json, "json", theme="monokai", line_numbers=True),
            title=f"[bold cyan]{storage.file_path}[/bold cyan]",
            border_style="cyan",
        )
    )


def _run_free_chat(storage: ExpenseStorage, console: Console) -> None:
    """Chế độ Chat tự do với LLM thật từ file .env."""
    if not has_configured_api_key():
        console.print(
            Panel(
                "Chưa tìm thấy [bold]LLM_API_KEY[/bold] hợp lệ.\n"
                "1. Sao chép file [code].env.example[/code] thành [code].env[/code]\n"
                "2. Điền [code]LLM_API_KEY[/code], [code]LLM_BASE_URL[/code], [code]LLM_MODEL[/code]\n"
                "3. Chạy lại chế độ Chat tự do (hoặc thử các Demo 1-3 chạy được cả offline!).",
                title="[bold yellow]Cần cấu hình API Key[/bold yellow]",
                border_style="yellow",
            )
        )
        return

    console.print(
        f"[dim]Gợi ý câu mẫu (nhấn Enter trống để dùng câu mẫu):[/dim]\n"
        f"[italic]\"{SAMPLE_CHAT_PROMPT}\"[/italic]"
    )
    try:
        user_prompt = input("\nBạn > ").strip()
    except EOFError:
        return

    if not user_prompt:
        user_prompt = SAMPLE_CHAT_PROMPT
        console.print(f"[dim]Dùng câu mẫu: {user_prompt}[/dim]")

    try:
        client = OpenAICompatibleClient()
    except Exception as exc:
        console.print(f"[bold red]Không khởi tạo được LLM client:[/bold red] {exc}")
        return

    engine = MinimalAgentEngine(
        llm_client=client,
        tool_schemas=get_tool_schemas(),
        tool_executors=create_tool_executors(storage),
        console=console,
    )
    try:
        engine.run(user_prompt)
    except Exception as exc:
        console.print(f"[bold red]Lỗi khi gọi LLM API:[/bold red] {exc}")


def _print_menu(console: Console) -> None:
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Phím", style="bold cyan", width=4)
    table.add_column("Chức năng")
    table.add_row("1", "Chế độ Chat tự do (cần LLM_API_KEY trong .env)")
    table.add_row("2", "Demo 1 – Chứng minh Stateless (stateless_bug_mode=True)")
    table.add_row("3", "Demo 2 – Chứng minh ACI tự sửa lỗi ('food' -> 'an_uong')")
    table.add_row("4", "Demo 3 – Chứng minh Phanh (Budget Guard & Loop Detector)")
    table.add_row("5", "Xem nhanh file data/expenses.json")
    table.add_row("0", "Thoát")

    console.print(
        Panel(
            table,
            title="[bold green]MINI EXPENSE AGENT – TRỢ LÝ SỔ CHI TIÊU CÁ NHÂN[/bold green]",
            subtitle="[dim]Không dùng framework • 5 thành phần • ACI Tool Calling[/dim]",
            border_style="green",
        )
    )


def main() -> None:
    _configure_utf8_stdio()
    console = Console()
    storage = ExpenseStorage()
    storage.ensure_initialized()

    while True:
        _print_menu(console)
        try:
            choice = input("Chọn chức năng (0-5): ").strip()
        except EOFError:
            console.print("\nTạm biệt!")
            break

        if choice == "1":
            _run_free_chat(storage, console)
        elif choice == "2":
            run_demo_stateless(console=console)
        elif choice == "3":
            run_demo_aci_self_correction(console=console)
        elif choice == "4":
            run_demo_budget_and_loop_guard(console=console)
        elif choice == "5":
            _show_expenses_file(storage, console)
        elif choice == "0":
            console.print("[bold green]Tạm biệt![/bold green]")
            break
        else:
            console.print("[yellow]Lựa chọn không hợp lệ. Vui lòng nhập số từ 0 đến 5.[/yellow]")


if __name__ == "__main__":
    main()
