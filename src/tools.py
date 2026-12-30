"""3 công cụ chuẩn ACI (Agent-Computer Interface) + JSON Schema + Pydantic validator.

Nguyên tắc bắt buộc:
- KHÔNG bao giờ để exception thoát ra ngoài làm sập vòng lặp Agent.
- Mọi lỗi đầu vào/thực thi đều trả về chuỗi văn bản hướng dẫn để LLM tự sửa.
"""

from __future__ import annotations

import ast
import operator
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from src.storage import ExpenseStorage

VALID_CATEGORIES = ["an_uong", "di_lai", "hoc_tap", "khac"]
_VALID_CATEGORIES_STR = ", ".join(VALID_CATEGORIES)
_MAX_EXPONENT = 1000


class AddExpenseInput(BaseModel):
    """Schema kiểm tra đầu vào cho tool add_expense."""

    model_config = ConfigDict(strict=True)

    amount: int
    category: str
    note: str

    @field_validator("amount", mode="before")
    @classmethod
    def validate_amount(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError(
                "LỖI: Số tiền (amount) không được là giá trị boolean. "
                "Hãy nhập một số nguyên dương (đơn vị VNĐ, ví dụ: 50000)."
            )
        if not isinstance(value, int):
            raise ValueError(
                f"LỖI: Số tiền '{value}' không phải số nguyên. "
                "Hãy nhập một số nguyên dương (đơn vị VNĐ, ví dụ: 50000)."
            )
        if value <= 0:
            raise ValueError(
                f"LỖI: Số tiền ({value}) phải lớn hơn 0. "
                "Hãy gọi lại hàm với số tiền nguyên dương (đơn vị VNĐ, ví dụ: 50000)."
            )
        return value

    @field_validator("category", mode="before")
    @classmethod
    def validate_category(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(
                f"LỖI: Danh mục '{value}' không hợp lệ. "
                f"Chỉ chấp nhận một trong các giá trị: {_VALID_CATEGORIES_STR}. "
                "Hãy gọi lại hàm với danh mục đúng."
            )
        cleaned = value.strip()
        if cleaned not in VALID_CATEGORIES:
            raise ValueError(
                f"LỖI: Danh mục '{cleaned}' không hợp lệ. "
                f"Chỉ chấp nhận một trong các giá trị: {_VALID_CATEGORIES_STR}. "
                "Hãy gọi lại hàm với danh mục đúng."
            )
        return cleaned

    @field_validator("note", mode="before")
    @classmethod
    def validate_note(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                "LỖI: Ghi chú (note) không được để trống. "
                "Hãy gọi lại hàm kèm mô tả ngắn gọn khoản chi."
            )
        return value.strip()


class GetExpensesInput(BaseModel):
    """Schema kiểm tra đầu vào cho tool get_expenses."""

    model_config = ConfigDict(strict=True)

    category: str = "all"
    limit: int = 20

    @field_validator("category", mode="before")
    @classmethod
    def validate_category(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(
                f"LỖI: Danh mục '{value}' không hợp lệ. "
                f"Chỉ chấp nhận 'all' hoặc một trong các giá trị: {_VALID_CATEGORIES_STR}. "
                "Hãy gọi lại hàm với danh mục đúng."
            )
        cleaned = value.strip()
        if cleaned != "all" and cleaned not in VALID_CATEGORIES:
            raise ValueError(
                f"LỖI: Danh mục '{cleaned}' không hợp lệ. "
                f"Chỉ chấp nhận 'all' hoặc một trong các giá trị: {_VALID_CATEGORIES_STR}. "
                "Hãy gọi lại hàm với danh mục đúng."
            )
        return cleaned

    @field_validator("limit", mode="before")
    @classmethod
    def validate_limit(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"LỖI: Tham số limit ({value}) phải là số nguyên >= 1. "
                "Hãy gọi lại hàm với limit hợp lệ (ví dụ: 20)."
            )
        return value


class CalculateInput(BaseModel):
    """Schema kiểm tra đầu vào cho tool calculate."""

    model_config = ConfigDict(strict=True)

    expression: str

    @field_validator("expression", mode="before")
    @classmethod
    def validate_expression(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                "LỖI: Biểu thức toán học không được để trống. "
                "Hãy truyền chuỗi biểu thức hợp lệ (ví dụ: '50000 / 140000 * 100')."
            )
        return value.strip()


def _format_validation_error(exc: ValidationError) -> str:
    """Rút gọn thông báo lỗi Pydantic thành chuỗi hướng dẫn rõ ràng."""
    messages: list[str] = []
    for err in exc.errors():
        raw_msg = err.get("msg", "")
        if raw_msg.startswith("Value error, "):
            raw_msg = raw_msg[len("Value error, ") :]
        if raw_msg.startswith("LỖI:"):
            messages.append(raw_msg)
        else:
            field_loc = ".".join(str(part) for part in err.get("loc", ()))
            messages.append(
                f"LỖI: Tham số '{field_loc}' không hợp lệ ({raw_msg}). "
                "Hãy kiểm tra kiểu dữ liệu và gọi lại hàm."
            )
    return " ".join(messages)


def _format_vnd(amount: int) -> str:
    """Định dạng số tiền VNĐ dễ đọc."""
    return f"{amount:,}".replace(",", ".") + "đ"


# Ánh xạ toán tử an toàn cho bộ đánh giá AST
_BINARY_OPS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[int | float], int | float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> int | float:
    """Đánh giá đệ quy từng node AST an toàn (chỉ cho phép số và toán tử cơ bản)."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(
                f"Chỉ chấp nhận hằng số (int/float), không chấp nhận '{node.value!r}'."
            )
        return node.value

    if isinstance(node, ast.UnaryOp):
        op_func = _UNARY_OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(
                f"Toán tử đơn ngôi '{type(node.op).__name__}' không được hỗ trợ."
            )
        return op_func(_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_func = _BINARY_OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(
                f"Toán tử '{type(node.op).__name__}' không được hỗ trợ. "
                "Chỉ cho phép +, -, *, /, ** và ngoặc đơn."
            )
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(
                f"Số mũ quá lớn ({right}). Giới hạn |mũ| <= {_MAX_EXPONENT} để đảm bảo an toàn."
            )
        return op_func(left, right)

    raise ValueError(
        f"Biểu thức chứa thành phần không được phép ({type(node).__name__}). "
        "Chỉ cho phép số học cơ bản (+, -, *, /, **, ngoặc đơn), không gọi hàm hay truy cập biến."
    )


def add_expense_tool(
    storage: ExpenseStorage,
    amount: Any = None,
    category: Any = None,
    note: Any = None,
) -> str:
    """Thực thi tool add_expense kèm validate Pydantic chuẩn ACI."""
    try:
        validated = AddExpenseInput(amount=amount, category=category, note=note)
    except ValidationError as exc:
        return _format_validation_error(exc)

    try:
        record = storage.add_expense(
            amount=validated.amount,
            category=validated.category,
            note=validated.note,
        )
        return (
            f"OK: Đã ghi khoản chi #{record['id']}: "
            f"{_format_vnd(record['amount'])} | {record['category']} | "
            f"{record['note']} ({record['date']})."
        )
    except Exception as exc:
        return (
            f"LỖI: Không thể lưu khoản chi vào file dữ liệu ({exc}). "
            "Hãy thử lại hoặc báo người dùng kiểm tra quyền ghi file."
        )


def get_expenses_tool(
    storage: ExpenseStorage,
    category: Any = "all",
    limit: Any = 20,
) -> str:
    """Thực thi tool get_expenses trả về bản tóm tắt gọn tiết kiệm token."""
    try:
        validated = GetExpensesInput(category=category, limit=limit)
    except ValidationError as exc:
        return _format_validation_error(exc)

    try:
        all_expenses = storage.load_expenses()
    except Exception as exc:
        return (
            f"LỖI: Không thể đọc file dữ liệu chi tiêu ({exc}). "
            "Hãy báo người dùng kiểm tra file data/expenses.json."
        )

    if validated.category == "all":
        filtered = all_expenses
    else:
        filtered = [
            item for item in all_expenses if item.get("category") == validated.category
        ]

    if not filtered:
        return f"Không có khoản chi nào trong danh mục '{validated.category}'."

    category_totals: dict[str, int] = {}
    grand_total = 0
    for item in filtered:
        cat = str(item.get("category", "khac"))
        amt = int(item.get("amount", 0))
        category_totals[cat] = category_totals.get(cat, 0) + amt
        grand_total += amt

    # Lấy tối đa `limit` bản ghi gần nhất (theo thứ tự cuối danh sách)
    total_count = len(filtered)
    recent_items = filtered[-validated.limit :]
    omitted_count = total_count - len(recent_items)

    cat_summary = ", ".join(
        f"{cat}: {_format_vnd(total)}" for cat, total in category_totals.items()
    )
    lines = [
        f"Tổng số bản ghi ({validated.category}): {total_count}",
        f"Tổng theo danh mục: {cat_summary}",
        f"Tổng chi tiêu: {_format_vnd(grand_total)} ({grand_total} VNĐ)",
        f"Chi tiết {len(recent_items)} bản ghi gần nhất:",
    ]
    for item in recent_items:
        lines.append(
            f"- #{item.get('id')} | {item.get('date')} | "
            f"{item.get('amount')} | {item.get('category')} | {item.get('note')}"
        )

    if omitted_count > 0:
        lines.append(
            f"(Lưu ý: Danh sách đã được cắt bớt, ẩn {omitted_count} bản ghi cũ hơn. "
            "Tăng tham số limit nếu cần xem thêm.)"
        )

    return "\n".join(lines)


def calculate_tool(expression: Any = None) -> str:
    """Thực thi tool calculate bằng AST an toàn (TUYỆT ĐỐI KHÔNG dùng eval())."""
    try:
        validated = CalculateInput(expression=expression)
    except ValidationError as exc:
        return _format_validation_error(exc)

    try:
        tree = ast.parse(validated.expression, mode="eval")
        result = _eval_ast_node(tree)
    except ZeroDivisionError:
        return (
            f"LỖI: Phép chia cho 0 trong biểu thức '{validated.expression}'. "
            "Hãy kiểm tra mẫu số và gọi lại calculate với biểu thức hợp lệ."
        )
    except SyntaxError as exc:
        return (
            f"LỖI: Cú pháp biểu thức '{validated.expression}' không hợp lệ ({exc.msg}). "
            "Chỉ dùng số học cơ bản (+, -, *, /, **, ngoặc đơn) và gọi lại."
        )
    except OverflowError:
        return (
            f"LỖI: Kết quả biểu thức '{validated.expression}' quá lớn (tràn số). "
            "Hãy chia nhỏ hoặc đơn giản hóa phép tính rồi gọi lại."
        )
    except (ValueError, TypeError) as exc:
        return (
            f"LỖI: Không thể tính biểu thức '{validated.expression}': {exc} "
            "Hãy sửa lại biểu thức chỉ gồm số và toán tử +, -, *, /, **, ngoặc đơn."
        )

    if isinstance(result, float):
        formatted = f"{result:.6f}".rstrip("0").rstrip(".")
        return f"Kết quả: {validated.expression} = {formatted}"
    return f"Kết quả: {validated.expression} = {result}"


def create_tool_executors(storage: ExpenseStorage) -> dict[str, Callable[..., str]]:
    """Tạo bảng ánh xạ tên tool -> hàm Python thực thi gắn với storage."""
    return {
        "add_expense": lambda **kwargs: add_expense_tool(storage, **kwargs),
        "get_expenses": lambda **kwargs: get_expenses_tool(storage, **kwargs),
        "calculate": lambda **kwargs: calculate_tool(**kwargs),
    }


def get_tool_schemas(hide_category_enum: bool = False) -> list[dict[str, Any]]:
    """Trả về JSON Schema chuẩn OpenAI cho đúng 3 tool.

    Khi hide_category_enum=True (dùng cho Demo 2 - ACI Self-Correction),
    schema sẽ cố tình giấu danh sách enum hợp lệ để LLM dễ đoán sai (vd: 'food')
    và thể hiện khả năng tự sửa khi nhận lỗi hướng dẫn từ tool.
    """
    if hide_category_enum:
        add_category_schema: dict[str, Any] = {
            "type": "string",
            "description": "Danh mục khoản chi tiêu (ví dụ: food, transport, ...).",
        }
        get_category_schema: dict[str, Any] = {
            "type": "string",
            "description": "Lọc theo danh mục chi tiêu, mặc định là 'all'.",
            "default": "all",
        }
    else:
        add_category_schema = {
            "type": "string",
            "enum": VALID_CATEGORIES,
            "description": (
                f"Danh mục chi tiêu bắt buộc thuộc: {_VALID_CATEGORIES_STR}."
            ),
        }
        get_category_schema = {
            "type": "string",
            "enum": ["all", *VALID_CATEGORIES],
            "description": (
                f"Lọc theo danh mục ('all' hoặc một trong: {_VALID_CATEGORIES_STR})."
            ),
            "default": "all",
        }

    return [
        {
            "type": "function",
            "function": {
                "name": "add_expense",
                "description": (
                    "Ghi một khoản chi tiêu mới vào sổ chi tiêu cá nhân."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {
                            "type": "integer",
                            "description": "Số tiền nguyên dương, đơn vị VNĐ (ví dụ: 50000).",
                        },
                        "category": add_category_schema,
                        "note": {
                            "type": "string",
                            "description": "Mô tả ngắn gọn khoản chi (ví dụ: 'Ăn phở').",
                        },
                    },
                    "required": ["amount", "category", "note"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_expenses",
                "description": (
                    "Xem tóm tắt chi tiêu: tổng số bản ghi, tổng tiền theo danh mục, "
                    "tổng chi tiêu chung và các bản ghi gần nhất."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "category": get_category_schema,
                        "limit": {
                            "type": "integer",
                            "description": "Số bản ghi gần nhất tối đa cần hiển thị (mặc định 20).",
                            "default": 20,
                        },
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": (
                    "Tính biểu thức số học an toàn (+, -, *, /, **, ngoặc đơn). "
                    "Luôn dùng tool này để tính phần trăm hoặc tổng phức tạp cho chính xác."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Biểu thức toán học cần tính, ví dụ: '(40000 + 50000) / 310000 * 100'.",
                        },
                    },
                    "required": ["expression"],
                },
            },
        },
    ]
