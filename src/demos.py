"""3 kịch bản demo minh họa: Stateless, ACI Self-Correction, và Budget/Loop Guard."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from src.engine import MinimalAgentEngine
from src.llm_client import (
    MockLLMClient,
    OpenAICompatibleClient,
    has_configured_api_key,
)
from src.storage import ExpenseStorage
from src.tools import create_tool_executors, get_tool_schemas


def _create_temp_demo_storage(tmp_dir: str) -> ExpenseStorage:
    """Tạo file expenses.json tạm để chạy demo không làm bẩn dữ liệu thật."""
    temp_path = Path(tmp_dir) / "expenses_demo.json"
    storage = ExpenseStorage(temp_path)
    storage.ensure_initialized()
    return storage


def run_demo_stateless(console: Console | None = None, force_mock: bool = False) -> None:
    """Demo 1: Chứng minh LLM phi trạng thái khi bật stateless_bug_mode=True."""
    console = console or Console()
    console.print(
        Panel(
            "Khi bật [bold]stateless_bug_mode=True[/bold], Engine cố tình xóa mảng "
            "[code]messages[/code] cũ sau vòng 1.\n"
            "Kết quả: ở vòng 2, LLM nhận lại đúng câu hỏi gốc mà không hề thấy kết quả "
            "tra cứu ở vòng 1 nên cứ gọi lặp lại tool cho đến khi Budget Guard cắt phanh.",
            title="[bold cyan]Demo 1 – Chứng minh bản chất Stateless của LLM[/bold cyan]",
            border_style="cyan",
        )
    )

    question = "Hiện tại tôi đã chi tổng cộng bao nhiêu tiền?"

    with tempfile.TemporaryDirectory() as tmp_dir:
        storage = _create_temp_demo_storage(tmp_dir)
        executors = create_tool_executors(storage)
        schemas = get_tool_schemas()

        if not force_mock and has_configured_api_key():
            console.print("[dim]Đang chạy bằng LLM thật từ file .env...[/dim]")
            client = OpenAICompatibleClient()
        else:
            console.print(
                "[dim]Chưa cấu hình LLM_API_KEY (hoặc chạy chế độ offline) → "
                "dùng MockLLMClient mô phỏng chính xác hành vi Stateless.[/dim]"
            )
            client = MockLLMClient(
                [
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_s1",
                                "name": "get_expenses",
                                "arguments": json.dumps({"category": "all", "limit": 20}),
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
                    },
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_s2",
                                "name": "get_expenses",
                                "arguments": json.dumps({"category": "all", "limit": 20}),
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
                    },
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_s3",
                                "name": "get_expenses",
                                "arguments": json.dumps({"category": "all", "limit": 20}),
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
                    },
                    {
                        "content": (
                            "Tôi không có dữ liệu chi tiêu hiện tại trong ngữ cảnh để trả lời "
                            "(vì lịch sử tin nhắn đã bị xóa trước lượt này!)."
                        ),
                        "tool_calls": [],
                        "usage": {"prompt_tokens": 160, "completion_tokens": 30, "total_tokens": 190},
                    },
                ]
            )

        engine = MinimalAgentEngine(
            llm_client=client,
            tool_schemas=schemas,
            tool_executors=executors,
            max_steps=4,
            stateless_bug_mode=True,
            console=console,
        )
        engine.run(question)


def run_demo_aci_self_correction(
    console: Console | None = None,
    force_mock: bool = False,
) -> None:
    """Demo 2: Giấu enum danh mục trong schema để LLM gọi sai ('food') rồi tự sửa ('an_uong')."""
    console = console or Console()
    console.print(
        Panel(
            "Schema của [code]add_expense[/code] cố tình ẩn danh sách [code]enum[/code] danh mục.\n"
            "Ở vòng 1, LLM đoán [bold]'food'[/bold]. Tool trả về lỗi hướng dẫn chuẩn ACI thay vì crash, "
            "giúp LLM tự sửa thành [bold]'an_uong'[/bold] ở vòng 2.",
            title="[bold cyan]Demo 2 – Chứng minh ACI tự sửa lỗi (Self-Correction)[/bold cyan]",
            border_style="cyan",
        )
    )

    question = "Ghi giúp tôi khoản ăn bún bò 55.000đ."

    with tempfile.TemporaryDirectory() as tmp_dir:
        storage = _create_temp_demo_storage(tmp_dir)
        executors = create_tool_executors(storage)
        # Cố tình giấu enum để minh họa ACI error recovery
        schemas = get_tool_schemas(hide_category_enum=True)

        if not force_mock and has_configured_api_key():
            console.print("[dim]Đang chạy bằng LLM thật từ file .env...[/dim]")
            client = OpenAICompatibleClient()
        else:
            console.print(
                "[dim]Chưa cấu hình LLM_API_KEY (hoặc chạy chế độ offline) → "
                "dùng MockLLMClient mô phỏng LLM gọi sai 'food' rồi tự sửa thành 'an_uong'.[/dim]"
            )
            client = MockLLMClient(
                [
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_aci_1",
                                "name": "add_expense",
                                "arguments": json.dumps(
                                    {"amount": 55000, "category": "food", "note": "Ăn bún bò"},
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "usage": {"prompt_tokens": 130, "completion_tokens": 30, "total_tokens": 160},
                    },
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_aci_2",
                                "name": "add_expense",
                                "arguments": json.dumps(
                                    {"amount": 55000, "category": "an_uong", "note": "Ăn bún bò"},
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "usage": {"prompt_tokens": 210, "completion_tokens": 32, "total_tokens": 242},
                    },
                    {
                        "content": (
                            "Đã ghi nhận thành công khoản chi ăn bún bò 55.000đ vào danh mục "
                            "'an_uong' (sau khi tự sửa từ danh mục 'food' không hợp lệ)."
                        ),
                        "tool_calls": [],
                        "usage": {"prompt_tokens": 260, "completion_tokens": 35, "total_tokens": 295},
                    },
                ]
            )

        engine = MinimalAgentEngine(
            llm_client=client,
            tool_schemas=schemas,
            tool_executors=executors,
            max_steps=5,
            console=console,
        )
        engine.run(question)


def run_demo_budget_and_loop_guard(
    console: Console | None = None,
    force_mock: bool = False,
) -> None:
    """Demo 3: Minh họa cả Budget Guard (max_steps=2) và Loop Detector."""
    console = console or Console()
    console.print(
        Panel(
            "Demo gồm 2 phần:\n"
            "• [bold]Phần A (Budget Guard):[/bold] Chạy tác vụ nhiều bước với [code]max_steps=2[/code] "
            "để thấy Engine tự thu hồi tool ([code]tools=None[/code]) ở bước cuối.\n"
            "• [bold]Phần B (Loop Detector):[/bold] Giả lập LLM gọi lặp liên tiếp cùng 1 tool "
            "vượt ngưỡng [code]max_consecutive_repeats=2[/code] để thấy Engine chặn thực thi.",
            title="[bold cyan]Demo 3 – Chứng minh Phanh (Budget & Loop Guard)[/bold cyan]",
            border_style="cyan",
        )
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        storage = _create_temp_demo_storage(tmp_dir)
        executors = create_tool_executors(storage)
        schemas = get_tool_schemas()

        # --- Phần A: Budget Guard (max_steps = 2) ---
        console.print("\n[bold underline]Phần A: Budget Guard với max_steps=2[/bold underline]")
        question_budget = (
            "Tôi vừa ăn phở 50k và mua sách 120k. Ghi lại rồi tính xem "
            "tiền ăn uống đang chiếm bao nhiêu % tổng chi tiêu?"
        )
        if not force_mock and has_configured_api_key():
            budget_client = OpenAICompatibleClient()
        else:
            budget_client = MockLLMClient(
                [
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_b1",
                                "name": "add_expense",
                                "arguments": json.dumps(
                                    {"amount": 50000, "category": "an_uong", "note": "Ăn phở"},
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "usage": {"prompt_tokens": 180, "completion_tokens": 35, "total_tokens": 215},
                    },
                    {
                        "content": (
                            "Tôi mới kịp ghi nhận khoản ăn phở 50.000đ. Do đã chạm giới hạn "
                            "2 bước và công cụ đã được thu hồi, tôi chưa kịp ghi khoản mua sách "
                            "120.000đ và tính tỷ lệ % ăn uống."
                        ),
                        "tool_calls": [],
                        "usage": {"prompt_tokens": 280, "completion_tokens": 45, "total_tokens": 325},
                    },
                ]
            )

        budget_engine = MinimalAgentEngine(
            llm_client=budget_client,
            tool_schemas=schemas,
            tool_executors=executors,
            max_steps=2,
            console=console,
        )
        budget_engine.run(question_budget)

        # --- Phần B: Loop Detector (dùng mock để luôn tái hiện chắc chắn vòng lặp) ---
        console.print(
            "\n[bold underline]Phần B: Loop Detector (lặp liên tiếp vượt ngưỡng 2)[/bold underline]"
        )
        loop_client = MockLLMClient(
            [
                {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_l1",
                            "name": "get_expenses",
                            "arguments": json.dumps({"category": "an_uong", "limit": 10}),
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
                },
                {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_l2",
                            "name": "get_expenses",
                            "arguments": json.dumps({"category": "an_uong", "limit": 10}),
                        }
                    ],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 20, "total_tokens": 200},
                },
                {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_l3",
                            "name": "get_expenses",
                            "arguments": json.dumps({"category": "an_uong", "limit": 10}),
                        }
                    ],
                    "usage": {"prompt_tokens": 240, "completion_tokens": 20, "total_tokens": 260},
                },
                {
                    "content": (
                        "Nhận được cảnh báo lặp lệnh từ Loop Detector. Dựa trên dữ liệu đã tra cứu, "
                        "tổng chi tiêu danh mục ăn uống hiện tại là 90.000đ."
                    ),
                    "tool_calls": [],
                    "usage": {"prompt_tokens": 290, "completion_tokens": 35, "total_tokens": 325},
                },
            ]
        )

        loop_engine = MinimalAgentEngine(
            llm_client=loop_client,
            tool_schemas=schemas,
            tool_executors=executors,
            max_steps=6,
            max_consecutive_repeats=2,
            console=console,
        )
        loop_engine.run("Kiểm tra danh mục ăn uống.")
