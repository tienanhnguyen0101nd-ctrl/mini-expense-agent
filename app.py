"""Giao diện Web Streamlit cho Mini Expense Agent (triển khai được lên Streamlit Community Cloud).

Đặc điểm cho môi trường nhiều người dùng công khai:
- Tách riêng sổ chi tiêu theo từng phiên trình duyệt (st.session_state), không ghi đè lẫn nhau.
- Không lộ API key: ưu tiên Key ở thanh bên -> st.secrets -> biến môi trường/.env.
- Vẫn chạy được cả 3 Demo cốt lõi ở chế độ offline (MockLLMClient) khi chưa có API key.
"""

from __future__ import annotations

import copy
import json
import os
from datetime import date
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.engine import MinimalAgentEngine
from src.llm_client import MockLLMClient, OpenAICompatibleClient
from src.storage import _build_sample_expenses
from src.tools import create_tool_executors, get_tool_schemas

load_dotenv()

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "Google Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.5-flash-lite",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "Hugging Face Router": {
        "base_url": "https://router.huggingface.co/v1",
        "model": "meta-llama/Llama-3.3-70B-Instruct",
    },
    "Tùy chỉnh (Custom)": {
        "base_url": "",
        "model": "",
    },
}

CATEGORY_LABELS: dict[str, str] = {
    "an_uong": "Ăn uống",
    "di_lai": "Đi lại",
    "hoc_tap": "Học tập",
    "khac": "Khác",
}

SAMPLE_PROMPTS: list[str] = [
    "Tôi vừa ăn phở 50k và mua sách 120k. Ghi lại rồi tính xem tiền ăn uống đang chiếm bao nhiêu % tổng chi tiêu?",
    "Hôm nay tôi đổ xăng 80k và uống cà phê 35k. Ghi lại và tóm tắt chi tiêu giúp tôi.",
    "Tiền ăn uống hiện chiếm bao nhiêu phần trăm tổng chi tiêu?",
]


def _format_vnd(amount: int) -> str:
    return f"{amount:,}".replace(",", ".") + "đ"


class SessionExpenseStorage:
    """Lưu trữ chi tiêu tách biệt cho từng người dùng trong bộ nhớ phiên Streamlit."""

    def __init__(self, state_dict: dict[str, Any], key: str = "expenses") -> None:
        self._state = state_dict
        self._key = key

    def ensure_initialized(self) -> None:
        if self._key not in self._state or not isinstance(self._state[self._key], list):
            self._state[self._key] = _build_sample_expenses()

    def load_expenses(self) -> list[dict[str, Any]]:
        self.ensure_initialized()
        return copy.deepcopy(self._state[self._key])

    def save_expenses(self, expenses: list[dict[str, Any]]) -> None:
        self._state[self._key] = copy.deepcopy(expenses)

    def add_expense(
        self,
        amount: int,
        category: str,
        note: str,
        expense_date: str | None = None,
    ) -> dict[str, Any]:
        expenses = self.load_expenses()
        next_id = max((int(item.get("id", 0)) for item in expenses), default=0) + 1
        record: dict[str, Any] = {
            "id": next_id,
            "date": expense_date or date.today().isoformat(),
            "amount": int(amount),
            "category": category,
            "note": note,
        }
        expenses.append(record)
        self.save_expenses(expenses)
        return record


def _get_secret(name: str) -> str:
    """Đọc an toàn st.secrets mà không báo lỗi nếu chưa tạo file secrets.toml."""
    try:
        value = st.secrets.get(name, "")
        return str(value).strip() if value is not None else ""
    except Exception:
        return ""


def _resolve_llm_config(
    sidebar_api_key: str,
    sidebar_base_url: str,
    sidebar_model: str,
) -> dict[str, str]:
    """Ưu tiên: Sidebar -> st.secrets -> biến môi trường / .env."""
    if sidebar_api_key.strip():
        return {
            "source": "Sidebar (người dùng tự nhập)",
            "api_key": sidebar_api_key.strip(),
            "base_url": sidebar_base_url.strip(),
            "model": sidebar_model.strip(),
        }

    secret_key = _get_secret("LLM_API_KEY")
    if secret_key and secret_key != "your_api_key_here":
        return {
            "source": "Streamlit Secrets",
            "api_key": secret_key,
            "base_url": _get_secret("LLM_BASE_URL") or sidebar_base_url.strip(),
            "model": _get_secret("LLM_MODEL") or sidebar_model.strip(),
        }

    env_key = (os.getenv("LLM_API_KEY") or "").strip()
    if env_key and env_key != "your_api_key_here":
        return {
            "source": ".env / Biến môi trường",
            "api_key": env_key,
            "base_url": (os.getenv("LLM_BASE_URL") or "").strip() or sidebar_base_url.strip(),
            "model": (os.getenv("LLM_MODEL") or "").strip() or sidebar_model.strip(),
        }

    return {
        "source": "",
        "api_key": "",
        "base_url": sidebar_base_url.strip(),
        "model": sidebar_model.strip(),
    }


def _render_trace(trace: list[dict[str, Any]]) -> None:
    """Hiển thị trực quan toàn bộ quá trình chuyền bóng JSON trong Streamlit."""
    if not trace:
        st.caption("Không có dữ liệu trace.")
        return

    for event in trace:
        etype = event.get("type")
        if etype == "step":
            tools_label = "BẬT" if event.get("tools_enabled") else "ĐÃ THU HỒI"
            st.markdown(
                f"**── Step {event['step']}/{event['max_steps']}** · "
                f"messages: `{event['messages_count']}` · "
                f"tokens tích lũy: `{event['total_tokens']}` · "
                f"tools: `{tools_label}`"
            )
        elif etype == "stateless_reset":
            st.warning(
                "⚠ **[STATELESS BUG MODE]** Đã xóa lịch sử `messages` cũ trước khi gọi LLM! "
                "LLM quên hoàn toàn kết quả ở vòng trước."
            )
        elif etype == "budget_guard":
            st.error(
                f"🛑 **[BUDGET GUARD]** Kích hoạt do {event['reason']}. "
                "Thu hồi danh sách tools (`tools=None`) và yêu cầu LLM kết luận."
            )
        elif etype == "tool_call":
            st.markdown(
                f"`[LLM -> CODE]` Đề nghị gọi **`{event['name']}`** "
                f"(`id={event['id']}`)"
            )
            try:
                parsed_args = json.loads(event["arguments"])
                st.json(parsed_args, expanded=False)
            except Exception:
                st.code(event["arguments"], language="text")
        elif etype == "loop_guard":
            st.warning(
                f"⚠ **[LOOP DETECTOR]** Phát hiện lặp liên tiếp lần thứ "
                f"{event['count']} cho tool `{event['name']}` "
                f"(ngưỡng={event['threshold']}). Chặn thực thi tool!"
            )
        elif etype == "observation":
            prefix = "`[CODE -> LLM]` Observation:"
            if event.get("is_error"):
                st.warning(f"{prefix} {event['content']}")
            else:
                st.success(f"{prefix} {event['content']}")
        elif etype == "final_answer":
            st.caption(
                f"Hoàn tất ở Step {event['step']} · Tổng tokens: {event['total_tokens']}"
            )


def _run_chat_turn(
    prompt: str,
    storage: SessionExpenseStorage,
    llm_config: dict[str, str],
    max_steps: int,
    max_consecutive_repeats: int,
    stateless_bug_mode: bool,
) -> None:
    st.session_state["messages"].append({"role": "user", "content": prompt})

    if not llm_config["api_key"]:
        error_msg = (
            "Chưa có API key để chạy Chat tự do. Bạn hãy nhập API key ở thanh bên trái "
            "(hoặc chuyển sang tab **🧪 3 Demo cốt lõi** để trải nghiệm ngay không cần key)."
        )
        st.session_state["messages"].append(
            {"role": "assistant", "content": error_msg, "trace": []}
        )
        return

    try:
        client = OpenAICompatibleClient(
            api_key=llm_config["api_key"],
            base_url=llm_config["base_url"] or None,
            model=llm_config["model"] or None,
        )
        engine = MinimalAgentEngine(
            llm_client=client,
            tool_schemas=get_tool_schemas(),
            tool_executors=create_tool_executors(storage),
            max_steps=max_steps,
            max_consecutive_repeats=max_consecutive_repeats,
            stateless_bug_mode=stateless_bug_mode,
            verbose=False,
        )
        with st.spinner("Agent đang suy nghĩ và gọi công cụ..."):
            answer = engine.run(prompt)
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": answer,
                "trace": engine.last_trace,
                "steps": engine.last_steps,
                "tokens": engine.last_total_tokens,
            }
        )
    except Exception as exc:
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": f"Lỗi khi gọi LLM API: `{exc}`",
                "trace": [],
            }
        )


def _build_demo_storage() -> SessionExpenseStorage:
    return SessionExpenseStorage({"demo_expenses": _build_sample_expenses()}, key="demo_expenses")


def _execute_demo(
    demo_id: str,
    use_live: bool,
    llm_config: dict[str, str],
) -> dict[str, Any]:
    """Chạy 1 trong 3 demo trên sổ chi tiêu tách biệt và trả về kết quả + trace."""
    storage = _build_demo_storage()
    executors = create_tool_executors(storage)

    def make_live_client() -> OpenAICompatibleClient:
        return OpenAICompatibleClient(
            api_key=llm_config["api_key"],
            base_url=llm_config["base_url"] or None,
            model=llm_config["model"] or None,
        )

    if demo_id == "stateless":
        question = "Hiện tại tôi đã chi tổng cộng bao nhiêu tiền?"
        if use_live and llm_config["api_key"]:
            client: Any = make_live_client()
            mode_label = "Live LLM"
        else:
            mode_label = "Offline (MockLLMClient)"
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
                        "usage": {"total_tokens": 145},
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
                        "usage": {"total_tokens": 145},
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
                        "usage": {"total_tokens": 145},
                    },
                    {
                        "content": (
                            "Tôi không có dữ liệu chi tiêu hiện tại trong ngữ cảnh để trả lời "
                            "(vì lịch sử tin nhắn đã bị xóa trước lượt này!)."
                        ),
                        "tool_calls": [],
                        "usage": {"total_tokens": 190},
                    },
                ]
            )
        engine = MinimalAgentEngine(
            llm_client=client,
            tool_schemas=get_tool_schemas(),
            tool_executors=executors,
            max_steps=4,
            stateless_bug_mode=True,
            verbose=False,
        )
        answer = engine.run(question)
        return {
            "title": f"Demo 1 – Stateless ({mode_label})",
            "question": question,
            "sections": [{"label": "Trace thực thi", "answer": answer, "trace": engine.last_trace}],
        }

    if demo_id == "aci":
        question = "Ghi giúp tôi khoản ăn bún bò 55.000đ."
        if use_live and llm_config["api_key"]:
            client = make_live_client()
            mode_label = "Live LLM"
        else:
            mode_label = "Offline (MockLLMClient)"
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
                        "usage": {"total_tokens": 160},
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
                        "usage": {"total_tokens": 242},
                    },
                    {
                        "content": (
                            "Đã ghi nhận thành công khoản chi ăn bún bò 55.000đ vào danh mục "
                            "'an_uong' (sau khi tự sửa từ danh mục 'food' không hợp lệ)."
                        ),
                        "tool_calls": [],
                        "usage": {"total_tokens": 295},
                    },
                ]
            )
        engine = MinimalAgentEngine(
            llm_client=client,
            tool_schemas=get_tool_schemas(hide_category_enum=True),
            tool_executors=executors,
            max_steps=5,
            verbose=False,
        )
        answer = engine.run(question)
        return {
            "title": f"Demo 2 – ACI Self-Correction ({mode_label})",
            "question": question,
            "sections": [{"label": "Trace thực thi", "answer": answer, "trace": engine.last_trace}],
        }

    # Demo 3: Budget Guard (max_steps=2) + Loop Detector
    question_budget = (
        "Tôi vừa ăn phở 50k và mua sách 120k. Ghi lại rồi tính xem "
        "tiền ăn uống đang chiếm bao nhiêu % tổng chi tiêu?"
    )
    if use_live and llm_config["api_key"]:
        budget_client: Any = make_live_client()
        mode_label = "Live LLM + Mock Loop"
    else:
        mode_label = "Offline (MockLLMClient)"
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
                    "usage": {"total_tokens": 215},
                },
                {
                    "content": (
                        "Tôi mới kịp ghi nhận khoản ăn phở 50.000đ. Do đã chạm giới hạn "
                        "2 bước và công cụ đã được thu hồi, tôi chưa kịp ghi khoản mua sách "
                        "120.000đ và tính tỷ lệ % ăn uống."
                    ),
                    "tool_calls": [],
                    "usage": {"total_tokens": 325},
                },
            ]
        )
    budget_engine = MinimalAgentEngine(
        llm_client=budget_client,
        tool_schemas=get_tool_schemas(),
        tool_executors=executors,
        max_steps=2,
        verbose=False,
    )
    budget_answer = budget_engine.run(question_budget)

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
                "usage": {"total_tokens": 140},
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
                "usage": {"total_tokens": 200},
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
                "usage": {"total_tokens": 260},
            },
            {
                "content": (
                    "Nhận được cảnh báo lặp lệnh từ Loop Detector. Dựa trên dữ liệu đã tra cứu, "
                    "tổng chi tiêu danh mục ăn uống hiện tại là 90.000đ."
                ),
                "tool_calls": [],
                "usage": {"total_tokens": 325},
            },
        ]
    )
    loop_engine = MinimalAgentEngine(
        llm_client=loop_client,
        tool_schemas=get_tool_schemas(),
        tool_executors=executors,
        max_steps=6,
        max_consecutive_repeats=2,
        verbose=False,
    )
    loop_answer = loop_engine.run("Kiểm tra danh mục ăn uống.")

    return {
        "title": f"Demo 3 – Phanh an toàn ({mode_label})",
        "question": question_budget,
        "sections": [
            {
                "label": "Phần A: Budget Guard (max_steps=2)",
                "answer": budget_answer,
                "trace": budget_engine.last_trace,
            },
            {
                "label": "Phần B: Loop Detector (lặp liên tiếp vượt ngưỡng 2)",
                "answer": loop_answer,
                "trace": loop_engine.last_trace,
            },
        ],
    }


def main() -> None:
    st.set_page_config(
        page_title="Mini Expense Agent",
        page_icon="💰",
        layout="wide",
    )

    storage = SessionExpenseStorage(st.session_state)
    storage.ensure_initialized()
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "demo_result" not in st.session_state:
        st.session_state["demo_result"] = None

    # --- Thanh bên (Sidebar): Cấu hình API & Agent Engine ---
    with st.sidebar:
        st.header("⚙️ Cấu hình Agent")
        preset_name = st.selectbox(
            "Nhà cung cấp LLM",
            options=list(PROVIDER_PRESETS.keys()),
            index=0,
        )
        preset = PROVIDER_PRESETS[preset_name]
        sidebar_api_key = st.text_input(
            "API Key của bạn (không lưu lên server)",
            type="password",
            placeholder="Dán API key để chat tự do...",
        )
        sidebar_base_url = st.text_input(
            "Base URL (chuẩn OpenAI)",
            value=preset["base_url"],
        )
        sidebar_model = st.text_input(
            "Model",
            value=preset["model"],
        )

        llm_config = _resolve_llm_config(sidebar_api_key, sidebar_base_url, sidebar_model)
        if llm_config["api_key"]:
            st.success(f"Đã kết nối ({llm_config['source']})\nModel: `{llm_config['model']}`")
        else:
            st.info("Chưa có API key — bạn vẫn chạy được **3 Demo cốt lõi** offline.")

        st.divider()
        st.subheader("Tham số Engine")
        max_steps = st.slider("max_steps (Budget Guard)", min_value=2, max_value=10, value=6)
        max_consecutive_repeats = st.slider(
            "max_consecutive_repeats (Loop Detector)", min_value=1, max_value=5, value=2
        )
        stateless_bug_mode = st.checkbox(
            "Bật stateless_bug_mode (thử lỗi quên ngữ cảnh)", value=False
        )

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🗑️ Xóa chat", use_container_width=True):
                st.session_state["messages"] = []
                st.rerun()
        with col_b:
            if st.button("↺ Reset mẫu", use_container_width=True):
                storage.save_expenses(_build_sample_expenses())
                st.rerun()

        expenses_json = json.dumps(storage.load_expenses(), ensure_ascii=False, indent=2)
        st.download_button(
            "⬇️ Tải expenses.json",
            data=expenses_json.encode("utf-8"),
            file_name="expenses.json",
            mime="application/json",
            use_container_width=True,
        )
        st.caption(
            "Dữ liệu chi tiêu được tách riêng cho mỗi phiên trình duyệt, "
            "không dùng chung với người khác."
        )

    # --- Tiêu đề chính ---
    st.title("💰 Mini Expense Agent – Trợ lý Sổ chi tiêu cá nhân")
    st.caption(
        "AI Agent Python thuần (không framework) • 5 thành phần • "
        "Tool Calling chuẩn ACI • Log trace trực quan"
    )

    tab_chat, tab_demos = st.tabs(["💬 Chat & Sổ chi tiêu", "🧪 3 Demo cốt lõi (Offline / Live)"])

    # --- Tab 1: Chat & Sổ chi tiêu ---
    with tab_chat:
        expenses = storage.load_expenses()
        grand_total = sum(int(item.get("amount", 0)) for item in expenses)
        cat_totals: dict[str, int] = {cat: 0 for cat in CATEGORY_LABELS}
        for item in expenses:
            cat = str(item.get("category", "khac"))
            cat_totals[cat] = cat_totals.get(cat, 0) + int(item.get("amount", 0))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tổng chi tiêu", _format_vnd(grand_total))
        m2.metric("Số khoản chi", len(expenses))
        m3.metric("Ăn uống", _format_vnd(cat_totals.get("an_uong", 0)))
        m4.metric(
            "Đi lại / Học tập / Khác",
            _format_vnd(grand_total - cat_totals.get("an_uong", 0)),
        )

        col_chat, col_data = st.columns([3, 2], gap="large")

        with col_chat:
            st.subheader("Trò chuyện với Agent")
            with st.expander("💡 Câu hỏi gợi ý nhanh", expanded=not st.session_state["messages"]):
                for idx, sample in enumerate(SAMPLE_PROMPTS):
                    if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                        _run_chat_turn(
                            sample,
                            storage,
                            llm_config,
                            max_steps,
                            max_consecutive_repeats,
                            stateless_bug_mode,
                        )
                        st.rerun()

            for msg in st.session_state["messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    trace = msg.get("trace") or []
                    if trace:
                        steps_lbl = msg.get("steps", "?")
                        tokens_lbl = msg.get("tokens", "?")
                        with st.expander(
                            f"🔍 Xem trace từng bước của Agent ({steps_lbl} bước · {tokens_lbl} tokens)"
                        ):
                            _render_trace(trace)

            user_prompt = st.chat_input(
                "Ví dụ: Tôi vừa uống trà sữa 35k và đi grab 45k. Ghi lại giúp tôi!"
            )
            if user_prompt:
                _run_chat_turn(
                    user_prompt,
                    storage,
                    llm_config,
                    max_steps,
                    max_consecutive_repeats,
                    stateless_bug_mode,
                )
                st.rerun()

        with col_data:
            st.subheader("📒 Sổ chi tiêu hiện tại (phiên của bạn)")
            if expenses:
                display_rows = [
                    {
                        "ID": item.get("id"),
                        "Ngày": item.get("date"),
                        "Số tiền (VNĐ)": int(item.get("amount", 0)),
                        "Danh mục": CATEGORY_LABELS.get(
                            str(item.get("category")), str(item.get("category"))
                        ),
                        "Ghi chú": item.get("note"),
                    }
                    for item in expenses
                ]
                st.dataframe(display_rows, use_container_width=True, hide_index=True)

                st.subheader("📊 Chi tiêu theo danh mục")
                chart_data = {
                    CATEGORY_LABELS[cat]: total
                    for cat, total in cat_totals.items()
                    if total > 0
                }
                if chart_data:
                    st.bar_chart(chart_data)
            else:
                st.info("Chưa có khoản chi nào.")

    # --- Tab 2: 3 Demo cốt lõi ---
    with tab_demos:
        st.markdown(
            "Chạy thử 3 bài minh họa kiến trúc Agent ngay trên trình duyệt. "
            "Mặc định dùng **MockLLMClient (offline)** nên khách truy cập không cần API key vẫn xem được."
        )
        use_live_demo = st.checkbox(
            "Dùng LLM thật (nếu đã cấu hình API key) — Phần B của Demo 3 luôn dùng mock để tái hiện chắc chắn Loop Detector",
            value=False,
            disabled=not bool(llm_config["api_key"]),
        )

        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**Demo 1: Stateless**")
            st.caption("Xóa lịch sử `messages` giữa các vòng để thấy LLM quên ngữ cảnh.")
            if st.button("▶ Chạy Demo 1", key="run_d1", use_container_width=True):
                try:
                    with st.spinner("Đang chạy Demo 1..."):
                        st.session_state["demo_result"] = _execute_demo(
                            "stateless", use_live_demo, llm_config
                        )
                except Exception as exc:
                    st.error(f"Lỗi chạy Demo 1: {exc}")

        with d2:
            st.markdown("**Demo 2: ACI tự sửa lỗi**")
            st.caption("Ẩn `enum` danh mục → LLM đoán `'food'` → tool hướng dẫn → tự sửa `'an_uong'`.")
            if st.button("▶ Chạy Demo 2", key="run_d2", use_container_width=True):
                try:
                    with st.spinner("Đang chạy Demo 2..."):
                        st.session_state["demo_result"] = _execute_demo(
                            "aci", use_live_demo, llm_config
                        )
                except Exception as exc:
                    st.error(f"Lỗi chạy Demo 2: {exc}")

        with d3:
            st.markdown("**Demo 3: Budget & Loop Guard**")
            st.caption("Phanh `max_steps=2` (thu hồi tool) và phanh lặp liên tiếp (`ngưỡng=2`).")
            if st.button("▶ Chạy Demo 3", key="run_d3", use_container_width=True):
                try:
                    with st.spinner("Đang chạy Demo 3..."):
                        st.session_state["demo_result"] = _execute_demo(
                            "guards", use_live_demo, llm_config
                        )
                except Exception as exc:
                    st.error(f"Lỗi chạy Demo 3: {exc}")

        result = st.session_state.get("demo_result")
        if result:
            st.divider()
            st.subheader(result["title"])
            st.markdown(f"**Câu hỏi:** *{result['question']}*")
            for sec in result["sections"]:
                st.markdown(f"#### {sec['label']}")
                _render_trace(sec["trace"])
                st.info(f"**Câu trả lời cuối cùng:** {sec['answer']}")


if __name__ == "__main__":
    main()
