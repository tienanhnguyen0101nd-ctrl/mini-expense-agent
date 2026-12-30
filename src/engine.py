"""MinimalAgentEngine với đủ 5 thành phần cốt lõi và trace log bằng thư viện rich."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from src.llm_client import BaseLLMClient

DEFAULT_SYSTEM_PROMPT = (
    "Bạn là trợ lý sổ chi tiêu cá nhân Mini Expense Agent. "
    "Hãy dùng các công cụ được cung cấp để ghi chép khoản chi, tra cứu sổ chi tiêu "
    "và tính toán bằng calculate thay vì nhẩm tay. "
    "Nếu công cụ trả về lỗi hướng dẫn, hãy đọc kỹ và tự sửa tham số ở lượt gọi tiếp theo. "
    "Trả lời ngắn gọn, rõ ràng bằng tiếng Việt."
)

LOOP_WARNING_MESSAGE = (
    "CẢNH BÁO: Bạn vừa lặp lại cùng một lời gọi tool nhiều lần liên tiếp. "
    "Hãy đổi hướng hoặc kết luận bằng dữ liệu hiện có."
)

BUDGET_REMINDER_MESSAGE = (
    "HỆ THỐNG (Budget Guard): Bạn đã đạt giới hạn số bước hoặc ngân sách token. "
    "Công cụ đã được thu hồi. KHÔNG đề nghị gọi thêm tool nào nữa — "
    "hãy tổng hợp câu trả lời tốt nhất cho người dùng từ dữ liệu hiện có."
)


def _preview_text(text: str, max_len: int = 260) -> str:
    """Rút gọn chuỗi dài để log trace trên terminal gọn gàng."""
    compact = text.replace("\n", " | ")
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."


class MinimalAgentEngine:
    """Agent Engine tối giản gồm đúng 5 thành phần minh họa trực quan."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        tool_schemas: list[dict[str, Any]],
        tool_executors: dict[str, Callable[..., str]],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 6,
        max_total_tokens: int = 15000,
        max_consecutive_repeats: int = 2,
        stateless_bug_mode: bool = False,
        verbose: bool = True,
        console: Console | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.tool_schemas = tool_schemas
        self.tool_executors = tool_executors
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_total_tokens = max_total_tokens
        self.max_consecutive_repeats = max_consecutive_repeats
        self.stateless_bug_mode = stateless_bug_mode
        self.verbose = verbose
        self.console = console or Console()

        # Trạng thái của lần chạy gần nhất (phục vụ kiểm tra và test)
        self.last_steps: int = 0
        self.last_total_tokens: int = 0
        self.last_messages: list[dict[str, Any]] = []
        self.last_trace: list[dict[str, Any]] = []
        self.budget_guard_triggered: bool = False
        self.loop_guard_triggered: bool = False

    def _compute_call_signature(self, tool_name: str, normalized_args: dict[str, Any]) -> str:
        """Băm MD5 của (tool_name + normalized_arguments) để nhận diện lặp liên tiếp."""
        payload = f"{tool_name}:{json.dumps(normalized_args, sort_keys=True, ensure_ascii=False)}"
        return hashlib.md5(payload.encode("utf-8")).hexdigest()

    def _log(self, renderable: Any, style: str | None = None) -> None:
        if not self.verbose:
            return
        if style:
            self.console.print(renderable, style=style)
        else:
            self.console.print(renderable)

    def _render_final_answer(self, answer: str) -> None:
        if not self.verbose:
            return
        self.console.print(
            Panel(
                Text(answer),
                title="[bold green]Câu trả lời cuối cùng[/bold green]",
                border_style="green",
                padding=(0, 1),
            )
        )

    def run(self, user_prompt: str) -> str:
        """Chạy vòng lặp Agent cho một câu hỏi của người dùng."""
        # =====================================================================
        # THÀNH PHẦN 1: CONTEXT ASSEMBLER
        # Khởi tạo mảng messages (system + user) để giữ trạng thái cho LLM
        # phi trạng thái (stateless).
        # =====================================================================
        base_messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        messages: list[dict[str, Any]] = list(base_messages)

        # Biến theo dõi cho Loop Detector và Budget Guard
        last_signature: str | None = None
        consecutive_repeats = 0
        total_tokens = 0
        self.budget_guard_triggered = False
        self.loop_guard_triggered = False
        self.last_steps = 0
        self.last_trace = []
        final_answer = ""

        for step in range(1, self.max_steps + 1):
            self.last_steps = step

            # Chế độ cố tình tạo lỗi Stateless cho Demo 1: xóa sạch lịch sử giữa các vòng
            if self.stateless_bug_mode and step > 1:
                messages = [dict(msg) for msg in base_messages]
                self.last_trace.append({"type": "stateless_reset", "step": step})
                self._log(
                    "[bold yellow]⚠ [STATELESS BUG MODE] Đã xóa lịch sử messages cũ trước khi gọi LLM! "
                    "LLM sẽ quên hoàn toàn tool và kết quả ở vòng trước.[/bold yellow]"
                )

            # =================================================================
            # THÀNH PHẦN 5: BUDGET & TERMINATION GUARD (kiểm tra trước khi gọi)
            # Khi đến bước cuối hoặc sắp chạm trần token, thu hồi danh sách tools
            # (tools=None) và chèn lời nhắc yêu cầu LLM tổng hợp kết quả hiện có.
            # =================================================================
            reached_step_limit = step >= self.max_steps
            reached_token_limit = total_tokens >= self.max_total_tokens
            active_tools: list[dict[str, Any]] | None = self.tool_schemas

            if reached_step_limit or reached_token_limit:
                active_tools = None
                self.budget_guard_triggered = True
                reason = (
                    f"đã đạt bước cuối ({step}/{self.max_steps})"
                    if reached_step_limit
                    else f"đã chạm trần token ({total_tokens}/{self.max_total_tokens})"
                )
                self.last_trace.append(
                    {"type": "budget_guard", "step": step, "reason": reason}
                )
                self._log(
                    f"[bold red]🛑 [BUDGET GUARD] Kích hoạt do {reason}. "
                    "Thu hồi danh sách tools (tools=None) và yêu cầu LLM kết luận.[/bold red]"
                )
                messages.append({"role": "user", "content": BUDGET_REMINDER_MESSAGE})

            # In trace tổng quan vòng lặp hiện tại
            self.last_trace.append(
                {
                    "type": "step",
                    "step": step,
                    "max_steps": self.max_steps,
                    "messages_count": len(messages),
                    "total_tokens": total_tokens,
                    "tools_enabled": active_tools is not None,
                }
            )
            self._log(
                f"\n[bold cyan]── Step {step}/{self.max_steps}[/bold cyan] | "
                f"messages: [bold]{len(messages)}[/bold] | "
                f"tokens tích lũy: [bold]{total_tokens}[/bold] | "
                f"tools: [bold]{'BẬT' if active_tools else 'ĐÃ THU HỒI'}[/bold]"
            )

            # Gọi LLM
            response = self.llm_client.chat(messages=messages, tools=active_tools)
            usage = response.get("usage") or {}
            step_tokens = int(usage.get("total_tokens") or 0)
            total_tokens += step_tokens
            self.last_total_tokens = total_tokens

            # =================================================================
            # THÀNH PHẦN 2: OUTPUT PARSER & VALIDATOR
            # Đọc kết quả LLM; nếu không có tool_calls thì kết thúc. Nếu có thì
            # kiểm tra/parse JSON arguments trong try/except.
            # =================================================================
            content = response.get("content")
            tool_calls = response.get("tool_calls") or []

            if not tool_calls:
                final_answer = (
                    content.strip()
                    if isinstance(content, str) and content.strip()
                    else "(LLM không trả về nội dung văn bản.)"
                )
                messages.append({"role": "assistant", "content": final_answer})
                self.last_trace.append(
                    {
                        "type": "final_answer",
                        "step": step,
                        "content": final_answer,
                        "total_tokens": total_tokens,
                    }
                )
                self._log(
                    f"[dim]   (+{step_tokens} tokens, tổng: {total_tokens})[/dim]"
                )
                self._render_final_answer(final_answer)
                break

            # Trường hợp LLM vẫn cố gọi tool dù Budget Guard đã thu hồi tools
            if active_tools is None:
                self._log(
                    "[bold red]🛑 [BUDGET GUARD] LLM vẫn đề nghị gọi tool khi tools=None. "
                    "Dừng cưỡng bức để bảo vệ ngân sách.[/bold red]"
                )
                final_answer = (
                    content.strip()
                    if isinstance(content, str) and content.strip()
                    else "Đã dừng an toàn do đạt giới hạn bước/token trước khi LLM hoàn tất tổng hợp."
                )
                self.last_trace.append(
                    {
                        "type": "final_answer",
                        "step": step,
                        "content": final_answer,
                        "total_tokens": total_tokens,
                    }
                )
                self._render_final_answer(final_answer)
                break

            # Ghi nhận tin nhắn assistant chứa danh sách tool_calls vào lịch sử (Context Assembler)
            assistant_tool_calls_msg: list[dict[str, Any]] = []
            for tc in tool_calls:
                tc_wire: dict[str, Any] = {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"],
                    },
                }
                # Chuyển tiếp extra_content (vd: google.thought_signature của Gemini 3.x) nếu có
                if tc.get("extra_content"):
                    tc_wire["extra_content"] = tc["extra_content"]
                assistant_tool_calls_msg.append(tc_wire)
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": assistant_tool_calls_msg,
                }
            )

            # Xử lý lần lượt từng tool call trong lượt (hỗ trợ parallel tool calls)
            for tc in tool_calls:
                call_id = tc["id"]
                tool_name = tc["name"]
                raw_args = tc["arguments"]

                self.last_trace.append(
                    {
                        "type": "tool_call",
                        "step": step,
                        "id": call_id,
                        "name": tool_name,
                        "arguments": raw_args,
                    }
                )
                self._log(
                    f"[bold magenta]   [LLM -> CODE][/bold magenta] "
                    f"Đề nghị gọi tool [bold]{tool_name}[/bold]({raw_args}) "
                    f"[dim][id={call_id}][/dim]"
                )

                # Parse JSON arguments an toàn (Output Parser & Validator)
                try:
                    parsed_args = json.loads(raw_args) if raw_args else {}
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Tham số JSON phải là một object (dict).")
                except (json.JSONDecodeError, ValueError) as exc:
                    observation = (
                        f"LỖI: Tham số JSON cho tool '{tool_name}' không hợp lệ ({exc}). "
                        "Hãy kiểm tra lại cú pháp JSON và gọi lại."
                    )
                    self.last_trace.append(
                        {
                            "type": "observation",
                            "step": step,
                            "id": call_id,
                            "name": tool_name,
                            "content": observation,
                            "is_error": True,
                        }
                    )
                    self._log(
                        f"[yellow]   [CODE -> LLM] Observation: {_preview_text(observation)}[/yellow]"
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": observation,
                        }
                    )
                    continue

                # =============================================================
                # THÀNH PHẦN 4: LOOP DETECTOR
                # Băm MD5 của (tool_name + normalized_arguments) và chỉ chặn
                # khi gọi trùng LIÊN TIẾP vượt max_consecutive_repeats.
                # =============================================================
                signature = self._compute_call_signature(tool_name, parsed_args)
                if signature == last_signature:
                    consecutive_repeats += 1
                else:
                    last_signature = signature
                    consecutive_repeats = 1

                if consecutive_repeats > self.max_consecutive_repeats:
                    self.loop_guard_triggered = True
                    observation = LOOP_WARNING_MESSAGE
                    self.last_trace.append(
                        {
                            "type": "loop_guard",
                            "step": step,
                            "name": tool_name,
                            "count": consecutive_repeats,
                            "threshold": self.max_consecutive_repeats,
                        }
                    )
                    self.last_trace.append(
                        {
                            "type": "observation",
                            "step": step,
                            "id": call_id,
                            "name": tool_name,
                            "content": observation,
                            "is_error": True,
                        }
                    )
                    self._log(
                        f"[bold yellow]⚠ [LOOP DETECTOR] Phát hiện lặp liên tiếp lần thứ "
                        f"{consecutive_repeats} cho tool '{tool_name}' (ngưỡng={self.max_consecutive_repeats}). "
                        "Chặn thực thi tool![/bold yellow]"
                    )
                    self._log(
                        f"[yellow]   [CODE -> LLM] Observation: {observation}[/yellow]"
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": observation,
                        }
                    )
                    continue

                # =============================================================
                # THÀNH PHẦN 3: TOOL ROUTER / DISPATCHER
                # Ánh xạ tool_name -> hàm Python trong tools.py và chạy an toàn
                # trong try/except, đảm bảo luôn trả về role="tool" đúng id.
                # =============================================================
                executor = self.tool_executors.get(tool_name)
                if executor is None:
                    available = ", ".join(self.tool_executors.keys())
                    observation = (
                        f"LỖI: Không tìm thấy tool '{tool_name}'. "
                        f"Chỉ chấp nhận một trong các tool: {available}."
                    )
                else:
                    try:
                        observation = str(executor(**parsed_args))
                    except TypeError as exc:
                        observation = (
                            f"LỖI: Tham số truyền cho tool '{tool_name}' không khớp chữ ký hàm ({exc}). "
                            "Hãy kiểm tra lại tên/kiểu tham số và gọi lại."
                        )
                    except Exception as exc:
                        observation = (
                            f"LỖI: Thực thi tool '{tool_name}' gặp sự cố ({exc}). "
                            "Hãy kiểm tra đầu vào hoặc chọn hướng xử lý khác."
                        )

                is_error = observation.startswith(("LỖI:", "CẢNH BÁO:"))
                self.last_trace.append(
                    {
                        "type": "observation",
                        "step": step,
                        "id": call_id,
                        "name": tool_name,
                        "content": observation,
                        "is_error": is_error,
                    }
                )
                obs_color = "yellow" if is_error else "green"
                self._log(
                    f"[{obs_color}]   [CODE -> LLM] Observation: {_preview_text(observation)}[/{obs_color}]"
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": observation,
                    }
                )

            self._log(f"[dim]   (+{step_tokens} tokens vòng này, tổng: {total_tokens})[/dim]")

        self.last_messages = messages
        return final_answer
