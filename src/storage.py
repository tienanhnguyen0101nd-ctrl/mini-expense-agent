"""Quản lý đọc/ghi file dữ liệu chi tiêu data/expenses.json an toàn."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "expenses.json"


def _build_sample_expenses() -> list[dict[str, Any]]:
    """Tạo 3 khoản chi tiêu mẫu mặc định theo đặc tả."""
    today = date.today().isoformat()
    return [
        {
            "id": 1,
            "date": today,
            "amount": 40000,
            "category": "an_uong",
            "note": "Ăn sáng",
        },
        {
            "id": 2,
            "date": today,
            "amount": 70000,
            "category": "di_lai",
            "note": "Đổ xăng",
        },
        {
            "id": 3,
            "date": today,
            "amount": 30000,
            "category": "hoc_tap",
            "note": "Mua vở",
        },
    ]


class ExpenseStorage:
    """Đọc/ghi an toàn danh sách chi tiêu từ file JSON cục bộ."""

    def __init__(self, file_path: Path | str | None = None) -> None:
        self.file_path = Path(file_path) if file_path is not None else DEFAULT_DATA_PATH

    def ensure_initialized(self) -> None:
        """Tự động tạo thư mục và dữ liệu mẫu nếu file chưa tồn tại."""
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self.save_expenses(_build_sample_expenses())

    def load_expenses(self) -> list[dict[str, Any]]:
        """Đọc toàn bộ danh sách khoản chi từ file JSON."""
        self.ensure_initialized()
        with self.file_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise ValueError(
                f"Dữ liệu trong '{self.file_path}' không đúng định dạng danh sách JSON."
            )
        return data

    def save_expenses(self, expenses: list[dict[str, Any]]) -> None:
        """Ghi file nguyên tử (atomic write) qua file tạm + os.replace."""
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.file_path.parent),
            prefix=".expenses_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(expenses, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.file_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def add_expense(
        self,
        amount: int,
        category: str,
        note: str,
        expense_date: str | None = None,
    ) -> dict[str, Any]:
        """Thêm một khoản chi mới với id tự tăng và lưu xuống đĩa."""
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
