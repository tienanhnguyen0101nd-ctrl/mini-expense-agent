"""Bộ kiểm thử tự động cho Mini Expense Agent dùng pytest + MockLLMClient."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.engine import (
    BUDGET_REMINDER_MESSAGE,
    LOOP_WARNING_MESSAGE,
    MinimalAgentEngine,
)
from src.llm_client import MockLLMClient
from src.storage import ExpenseStorage
from src.tools import calculate_tool, create_tool_executors, get_tool_schemas


def _make_storage(tmp_path: Path) -> ExpenseStorage:
    storage = ExpenseStorage(tmp_path / "expenses.json")
    storage.ensure_initialized()
    return storage


def test_full_multitool_workflow_with_parallel_calls(tmp_path: Path) -> None:
    """Ca 1: Gọi nhiều tool (2 tool song song ở lượt 1) -> ghi JSON tạm -> tính đúng %."""
    storage = _make_storage(tmp_path)
    executors = create_tool_executors(storage)
    schemas = get_tool_schemas()

    # Dữ liệu mẫu ban đầu: 40k (an_uong) + 70k (di_lai) + 30k (hoc_tap) = 140k
    # Thêm: 50k (an_uong) + 120k (hoc_tap) => tổng = 310k, an_uong = 90k => ~29.032258%
    mock_client = MockLLMClient(
        [
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_add_1",
                        "name": "add_expense",
                        "arguments": json.dumps(
                            {"amount": 50000, "category": "an_uong", "note": "Ăn phở"},
                            ensure_ascii=False,
                        ),
                    },
                    {
                        "id": "call_add_2",
                        "name": "add_expense",
                        "arguments": json.dumps(
                            {"amount": 120000, "category": "hoc_tap", "note": "Mua sách"},
                            ensure_ascii=False,
                        ),
                    },
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_get_1",
                        "name": "get_expenses",
                        "arguments": json.dumps({"category": "all", "limit": 20}),
                    }
                ],
                "usage": {"prompt_tokens": 150, "completion_tokens": 20, "total_tokens": 170},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_calc_1",
                        "name": "calculate",
                        "arguments": json.dumps({"expression": "90000 / 310000 * 100"}),
                    }
                ],
                "usage": {"prompt_tokens": 210, "completion_tokens": 20, "total_tokens": 230},
            },
            {
                "content": "Đã ghi 2 khoản chi. Tiền ăn uống chiếm 29.03% tổng chi tiêu (90.000đ / 310.000đ).",
                "tool_calls": [],
                "usage": {"prompt_tokens": 250, "completion_tokens": 30, "total_tokens": 280},
            },
        ]
    )

    engine = MinimalAgentEngine(
        llm_client=mock_client,
        tool_schemas=schemas,
        tool_executors=executors,
        verbose=False,
    )
    answer = engine.run(
        "Tôi vừa ăn phở 50k và mua sách 120k. Ghi lại rồi tính % ăn uống?"
    )

    assert "29.03%" in answer
    assert engine.last_steps == 4
    assert not engine.budget_guard_triggered
    assert not engine.loop_guard_triggered

    # Kiểm tra file JSON tạm được ghi đủ 5 bản ghi
    saved = storage.load_expenses()
    assert len(saved) == 5
    assert saved[3]["amount"] == 50000
    assert saved[3]["category"] == "an_uong"
    assert saved[3]["note"] == "Ăn phở"
    assert saved[4]["amount"] == 120000
    assert saved[4]["category"] == "hoc_tap"
    assert saved[4]["note"] == "Mua sách"

    # Kiểm tra role="tool" khớp đúng tool_call_id cho cả 2 lời gọi song song
    tool_msgs = [m for m in engine.last_messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == [
        "call_add_1",
        "call_add_2",
        "call_get_1",
        "call_calc_1",
    ]
    assert "29.032258" in tool_msgs[3]["content"]


def test_aci_error_guidance_and_self_correction(tmp_path: Path) -> None:
    """Ca 2: Sai category và chia cho 0 -> không crash, trả lỗi hướng dẫn, LLM tự sửa."""
    storage = _make_storage(tmp_path)
    executors = create_tool_executors(storage)
    schemas = get_tool_schemas(hide_category_enum=True)

    expected_category_err = (
        "LỖI: Danh mục 'food' không hợp lệ. "
        "Chỉ chấp nhận một trong các giá trị: an_uong, di_lai, hoc_tap, khac. "
        "Hãy gọi lại hàm với danh mục đúng."
    )

    mock_client = MockLLMClient(
        [
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_bad_cat",
                        "name": "add_expense",
                        "arguments": json.dumps(
                            {"amount": 55000, "category": "food", "note": "Ăn bún bò"},
                            ensure_ascii=False,
                        ),
                    }
                ],
                "usage": {"total_tokens": 100},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_fix_cat",
                        "name": "add_expense",
                        "arguments": json.dumps(
                            {"amount": 55000, "category": "an_uong", "note": "Ăn bún bò"},
                            ensure_ascii=False,
                        ),
                    }
                ],
                "usage": {"total_tokens": 120},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_div_zero",
                        "name": "calculate",
                        "arguments": json.dumps({"expression": "100 / 0"}),
                    }
                ],
                "usage": {"total_tokens": 120},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_fix_calc",
                        "name": "calculate",
                        "arguments": json.dumps({"expression": "100 / 4"}),
                    }
                ],
                "usage": {"total_tokens": 120},
            },
            {
                "content": "Đã tự sửa lỗi danh mục và phép chia thành công. Kết quả là 25.",
                "tool_calls": [],
                "usage": {"total_tokens": 100},
            },
        ]
    )

    engine = MinimalAgentEngine(
        llm_client=mock_client,
        tool_schemas=schemas,
        tool_executors=executors,
        max_steps=6,
        verbose=False,
    )
    answer = engine.run("Ghi bún bò 55k và tính 100 / 4.")

    assert "25" in answer
    tool_msgs = [m["content"] for m in engine.last_messages if m["role"] == "tool"]
    assert tool_msgs[0] == expected_category_err
    assert tool_msgs[1].startswith("OK:")
    assert "chia cho 0" in tool_msgs[2].lower()
    assert "= 25" in tool_msgs[3]

    # Chỉ lưu đúng 1 bản ghi mới (sau khi đã sửa category)
    saved = storage.load_expenses()
    assert len(saved) == 4
    assert saved[-1]["category"] == "an_uong"


def test_calculate_blocks_malicious_code() -> None:
    """Ca 3: calculate() chặn đứng mã độc và không dùng eval()."""
    payloads = [
        "__import__('os').system('echo hack')",
        "open('secret.txt').read()",
        "(lambda x: x)(1)",
        "2 ** 100000",
        "True + 1",
    ]
    for expr in payloads:
        result = calculate_tool(expr)
        assert result.startswith("LỖI:"), f"Không chặn được payload nguy hiểm: {expr} -> {result}"

    # Phép tính hợp lệ vẫn hoạt động đúng
    assert calculate_tool("(40000 + 50000) / 310000 * 100").startswith("Kết quả:")
    assert calculate_tool("2 ** 10") == "Kết quả: 2 ** 10 = 1024"


def test_loop_detector_consecutive_vs_non_consecutive(tmp_path: Path) -> None:
    """Ca 4: Loop Detector chỉ chặn lặp liên tiếp, KHÔNG báo nhầm khi cách nhau bước."""
    storage = _make_storage(tmp_path)
    executors = create_tool_executors(storage)

    call_count = {"get_expenses": 0}
    orig_get = executors["get_expenses"]

    def tracked_get(**kwargs):
        call_count["get_expenses"] += 1
        return orig_get(**kwargs)

    executors["get_expenses"] = tracked_get
    schemas = get_tool_schemas()

    # 4a: Gọi lặp LIÊN TIẾP 3 lần cùng tham số (ngưỡng = 2) -> lần 3 phải bị chặn
    loop_mock = MockLLMClient(
        [
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "get_expenses",
                        "arguments": json.dumps({"category": "all", "limit": 20}),
                    }
                ],
                "usage": {"total_tokens": 50},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "c2",
                        "name": "get_expenses",
                        "arguments": json.dumps({"limit": 20, "category": "all"}),
                    }
                ],
                "usage": {"total_tokens": 50},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "c3",
                        "name": "get_expenses",
                        "arguments": json.dumps({"category": "all", "limit": 20}),
                    }
                ],
                "usage": {"total_tokens": 50},
            },
            {
                "content": "Đã dừng lặp và kết luận.",
                "tool_calls": [],
                "usage": {"total_tokens": 50},
            },
        ]
    )

    engine_loop = MinimalAgentEngine(
        llm_client=loop_mock,
        tool_schemas=schemas,
        tool_executors=executors,
        max_consecutive_repeats=2,
        verbose=False,
    )
    engine_loop.run("Kiểm tra sổ chi tiêu.")

    assert engine_loop.loop_guard_triggered is True
    assert call_count["get_expenses"] == 2  # Lần thứ 3 bị chặn, không thực thi
    tool_msgs = [m["content"] for m in engine_loop.last_messages if m["role"] == "tool"]
    assert tool_msgs[2] == LOOP_WARNING_MESSAGE

    # 4b: Gọi lại tool giống nhau nhưng XEN KẼ tool khác (không liên tiếp) -> KHÔNG báo nhầm
    call_count["get_expenses"] = 0
    non_consecutive_mock = MockLLMClient(
        [
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "n1",
                        "name": "get_expenses",
                        "arguments": json.dumps({"category": "all", "limit": 20}),
                    }
                ],
                "usage": {"total_tokens": 50},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "n2",
                        "name": "calculate",
                        "arguments": json.dumps({"expression": "1 + 1"}),
                    }
                ],
                "usage": {"total_tokens": 50},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "n3",
                        "name": "get_expenses",
                        "arguments": json.dumps({"category": "all", "limit": 20}),
                    }
                ],
                "usage": {"total_tokens": 50},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "n4",
                        "name": "calculate",
                        "arguments": json.dumps({"expression": "2 + 2"}),
                    }
                ],
                "usage": {"total_tokens": 50},
            },
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "n5",
                        "name": "get_expenses",
                        "arguments": json.dumps({"category": "all", "limit": 20}),
                    }
                ],
                "usage": {"total_tokens": 50},
            },
            {
                "content": "Hoàn tất bình thường không bị cảnh báo lặp.",
                "tool_calls": [],
                "usage": {"total_tokens": 50},
            },
        ]
    )

    engine_ok = MinimalAgentEngine(
        llm_client=non_consecutive_mock,
        tool_schemas=schemas,
        tool_executors=executors,
        max_steps=6,
        max_consecutive_repeats=2,
        verbose=False,
    )
    engine_ok.run("Tra cứu xen kẽ tính toán.")

    assert engine_ok.loop_guard_triggered is False
    assert call_count["get_expenses"] == 3


def test_budget_guard_max_steps_and_max_tokens(tmp_path: Path) -> None:
    """Ca 5: Budget Guard thu hồi tools=None ở bước cuối max_steps và khi vượt max_total_tokens."""
    storage = _make_storage(tmp_path)
    executors = create_tool_executors(storage)
    schemas = get_tool_schemas()

    # 5a: Chạm giới hạn max_steps=2
    step_mock = MockLLMClient(
        [
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "s1",
                        "name": "get_expenses",
                        "arguments": json.dumps({"category": "all"}),
                    }
                ],
                "usage": {"total_tokens": 100},
            },
            {
                "content": "Tổng hợp kết quả ở bước cuối.",
                "tool_calls": [],
                "usage": {"total_tokens": 100},
            },
        ]
    )
    engine_step = MinimalAgentEngine(
        llm_client=step_mock,
        tool_schemas=schemas,
        tool_executors=executors,
        max_steps=2,
        max_total_tokens=15000,
        verbose=False,
    )
    answer_step = engine_step.run("Phân tích chi tiêu.")

    assert answer_step == "Tổng hợp kết quả ở bước cuối."
    assert engine_step.budget_guard_triggered is True
    assert engine_step.last_steps == 2
    assert step_mock.call_history[0]["tools"] is not None
    assert step_mock.call_history[1]["tools"] is None
    assert step_mock.call_history[1]["messages"][-1]["content"] == BUDGET_REMINDER_MESSAGE

    # 5b: Chạm trần max_total_tokens ngay sau bước 1 (dù max_steps=6)
    token_mock = MockLLMClient(
        [
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "t1",
                        "name": "get_expenses",
                        "arguments": json.dumps({"category": "all"}),
                    }
                ],
                "usage": {"total_tokens": 600},
            },
            {
                "content": "Tổng hợp do chạm trần token.",
                "tool_calls": [],
                "usage": {"total_tokens": 120},
            },
        ]
    )
    engine_token = MinimalAgentEngine(
        llm_client=token_mock,
        tool_schemas=schemas,
        tool_executors=executors,
        max_steps=6,
        max_total_tokens=500,
        verbose=False,
    )
    answer_token = engine_token.run("Phân tích chi tiêu dài.")

    assert answer_token == "Tổng hợp do chạm trần token."
    assert engine_token.budget_guard_triggered is True
    assert engine_token.last_steps == 2
    assert engine_token.last_total_tokens == 720
    assert token_mock.call_history[0]["tools"] is not None
    assert token_mock.call_history[1]["tools"] is None
    assert token_mock.call_history[1]["messages"][-1]["content"] == BUDGET_REMINDER_MESSAGE
