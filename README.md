# Mini Expense Agent (Trợ lý Sổ chi tiêu cá nhân)

Dự án AI Agent tối giản viết bằng Python thuần (**không** dùng LangChain, LangGraph hay smolagents) nhằm minh họa trực quan 3 khái niệm cốt lõi:

1. **Bản chất LLM phi trạng thái (Stateless)** và vai trò của lịch sử `messages`.
2. **Cơ chế Tool Calling ("chuyền bóng JSON")** và thiết kế công cụ chuẩn **ACI (Agent-Computer Interface)**.
3. **Kiến trúc Agent Engine gồm 5 thành phần:**
   - **Context Assembler** (quản lý mảng `messages` + `stateless_bug_mode`)
   - **Output Parser & Validator** (phân tích `tool_calls` và parse JSON an toàn)
   - **Tool Router / Dispatcher** (ánh xạ tên tool, hỗ trợ parallel tool calls)
   - **Loop Detector** (băm MD5 phát hiện gọi lặp **liên tiếp** vượt ngưỡng)
   - **Budget & Termination Guard** (kiểm soát `max_steps` và `max_total_tokens`, thu hồi `tools`)

## Cấu trúc thư mục

```text
.
├── .env.example
├── requirements.txt
├── README.md
├── data/
│   └── expenses.json         # Tự khởi tạo 3 bản ghi mẫu nếu chưa tồn tại
├── src/
│   ├── __init__.py
│   ├── storage.py            # Đọc/ghi nguyên tử file expenses.json
│   ├── tools.py              # 3 tool chuẩn ACI + Pydantic + AST evaluator an toàn
│   ├── llm_client.py         # OpenAICompatibleClient + MockLLMClient
│   ├── engine.py             # MinimalAgentEngine (5 thành phần + Rich trace log)
│   └── demos.py              # 3 kịch bản demo minh họa
├── main.py                   # Menu CLI tương tác
└── tests/
    └── test_agent.py         # Bộ kiểm thử tự động bằng pytest + MockLLMClient
```

## Cài đặt

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện
pip install -r requirements.txt
```

## Cấu hình API Key (tùy chọn cho Chat tự do)

Sao chép `.env.example` thành `.env` và điền thông tin:

```powershell
Copy-Item .env.example .env
```

```env
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.5-flash-lite
```

> Lưu ý: Bạn có thể chạy **Demo 1, Demo 2, Demo 3** và **`pytest`** hoàn toàn offline bằng `MockLLMClient` mà không cần API key. Khi đã điền `LLM_API_KEY`, các demo sẽ tự động dùng LLM thật (riêng Phần B của Demo 3 luôn dùng mock để đảm bảo tái hiện chắc chắn Loop Detector).

## Chạy chương trình

```powershell
python main.py
```

Menu CLI gồm 5 chức năng:
1. **Chat tự do:** Hỏi đáp với sổ chi tiêu (gợi ý sẵn câu mẫu khi nhấn Enter trống).
2. **Demo 1 – Chứng minh Stateless:** Bật `stateless_bug_mode=True` để thấy LLM quên ngữ cảnh sau vòng 1.
3. **Demo 2 – Chứng minh ACI tự sửa lỗi:** Ẩn `enum` danh mục để LLM đoán `"food"`, nhận lỗi hướng dẫn và tự sửa thành `"an_uong"`.
4. **Demo 3 – Chứng minh Phanh:** Minh họa `Budget Guard` (`max_steps=2`) và `Loop Detector` (`max_consecutive_repeats=2`).
5. **Xem nhanh `data/expenses.json`.**

## Chạy kiểm thử tự động

```powershell
pytest tests/test_agent.py -v
```

## Chạy giao diện Web (Streamlit) & Deploy công khai

### 1. Chạy thử trên máy
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 2. Đẩy code lên GitHub (không lộ API key)
File `.env`, `.venv/` và `.streamlit/secrets.toml` đã được chặn trong `.gitignore`.

```powershell
# Tạo một repo trống trên GitHub (ví dụ: https://github.com/<tai_khoan>/mini-expense-agent.git)
git remote add origin https://github.com/<tai_khoan>/mini-expense-agent.git
git push -u origin main
```

### 3. Deploy miễn phí lên Streamlit Community Cloud
1. Truy cập https://share.streamlit.io và đăng nhập bằng tài khoản GitHub.
2. Nhấn **Create app** → chọn repo GitHub vừa đẩy.
3. Đặt:
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. (Tùy chọn) Vào **Advanced settings → Secrets** nếu muốn cấp sẵn API key mặc định cho khách truy cập:
   ```toml
   LLM_API_KEY = "your_api_key_here"
   LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
   LLM_MODEL = "gemini-3.5-flash-lite"
   ```
   Nếu không điền Secrets, người dùng vẫn tự nhập API key của họ ở thanh bên hoặc chạy ngay **3 Demo cốt lõi** ở chế độ offline!
5. Nhấn **Deploy!** và chia sẻ đường link `https://*.streamlit.app` cho mọi người.

