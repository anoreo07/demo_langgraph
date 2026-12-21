# LangGraph v1.x Demo — Agentic Tool-Calling & Multi-Step RCA

Dự án minh họa cách xây dựng **AI Agent chạy thật bằng LangGraph v1.x (`StateGraph`)** với vòng lặp gọi tool tự chủ và **cơ chế dự phòng đa LLM** (**Anthropic Claude 5.5** làm chính, tự động fallback sang **Google Gemini**).

Dự án gồm **2 mức độ demo**:
1. **Demo 1 — Hello World (`hello_langgraph.py`):** Vòng lặp 1 tool tối giản (`agent -> tools -> agent`) để kiểm chứng kiến trúc LangGraph v1.x và cơ chế fallback.
2. **Demo 2 — Multi-Step RCA (`rca_demo.py`):** Kịch bản **điều tra nguyên nhân gốc sự cố (Root Cause Analysis)** nhiều bước trên kiến trúc microservices mô phỏng **Google Cloud Online Boutique**, kèm **đối chiếu kết quả chạy thật với Ground Truth**.

---

## 1. Kiến trúc chung của Agent (`StateGraph`)

Cả hai demo dùng chung kiến trúc đồ thị có chu trình chuẩn LangGraph v1.x (`StateGraph`, `MessagesState`, `START`, `END`, `ToolNode`):

```mermaid
flowchart LR
    START([START]) --> agent[Node: agent<br/>LLM + bind_tools]
    agent -->|Còn tool_calls| tools[Node: tools<br/>ToolNode thực thi tool Python]
    tools -->|Trả ToolMessage vào state| agent
    agent -->|Đủ bằng chứng / không còn tool_calls| END([END])
```

- **Điểm mạnh của LangGraph:** Không hard-code số bước hay thứ tự gọi tool. LLM tự quyết định gọi tool nào, gọi song song nhiều tool cùng lúc, đọc kết quả, rồi tự lặp lại cho đến khi đủ bằng chứng kết luận.
- **Stream minh bạch:** Dùng `.stream(..., stream_mode="updates")` để in theo thời gian thực từng bước node, danh sách tool được gọi, kết quả trả về và `usage_metadata` (input/output/total tokens).

---

## 2. Demo 1: Hello World (`hello_langgraph.py`)

Dùng để kiểm chứng nhanh kết nối API thật, vòng lặp tool cơ bản và fallback provider.

- **Prompt:** *"Kiểm tra giúp trạng thái service checkoutservice và tóm tắt ngắn gọn bằng tiếng Việt."*
- **Tool:** `get_service_health(service_name)` (trả JSON CPU, RAM, p95 latency, tỷ lệ lỗi, ghi chú).
- **Luồng thực thi:** `agent -> tools -> agent -> END` (3 bước, 1 lần gọi tool).

```bash
.venv/bin/python hello_langgraph.py
```

---

## 3. Demo 2: Multi-Step Root Cause Analysis (`rca_demo.py`)

Đây là trọng tâm của dự án: kiểm chứng khả năng của LangGraph Agent khi xử lý một **sự cố lan truyền dây chuyền (cascading failure)** có nhiều dấu hiệu đánh lạc hướng giống môi trường production thực tế.

### 3.1. Bối cảnh sự cố (`INC-2026-1221-01`)

Dựa trên mô hình hệ thống thương mại điện tử **Online Boutique** (`frontend` → `checkoutservice` → `paymentservice` / `cartservice` / `currencyservice` / `shippingservice` → `payments-postgres-db`):

```mermaid
flowchart LR
    gw[api-gateway] --> fe[frontend<br/>HTTP 504: 18.5%<br/>p99: 4950ms]
    fe --> co[checkoutservice<br/>CPU: 84.2% ⚠️ bẫy hiểu nhầm<br/>retry: 190/s, p99: 4900ms]
    fe --> cart[cartservice<br/>healthy]
    fe --> curr[currencyservice<br/>healthy]
    co --> cart
    co --> curr
    co --> ship[shippingservice<br/>healthy]
    co --> pay[paymentservice v2.14.0 ❌ ROOT CAUSE<br/>pool: 5/5, waiting: 142<br/>error: 22.0%]
    pay --> db[(payments-postgres-db<br/>healthy: 15/200 conn<br/>p95 query: 14ms)]
```

- **Thông tin đầu vào duy nhất cung cấp cho Agent (Alert lúc `07:45 UTC`):**
  > Service `frontend` đang có tỷ lệ lỗi **HTTP 504 Gateway Timeout 18.5%** và **p99 latency 4950ms** trên `POST /cart/checkout`. Khách hàng không thể hoàn tất thanh toán.
- **4 công cụ quan sát (Observability Tools) cấp cho Agent:**
  1. `get_service_metrics(service_name)` — lấy trạng thái, CPU, RAM, RPS, latency, error rate, thông số pool/retry.
  2. `get_service_dependencies(service_name)` — lấy danh sách upstream/downstream để agent tự truy ngược đồ thị gọi dịch vụ.
  3. `get_recent_logs(service_name)` — lấy log lỗi/cảnh báo trong khung `07:38–07:45 UTC`.
  4. `get_recent_deployments(service_name)` — lấy lịch sử deploy gần nhất (version, timestamp, commit, mô tả thay đổi).

### 3.2. Đáp án chuẩn (Ground Truth) để đối chiếu

| Hạng mục | Ground Truth |
| :--- | :--- |
| **Root Cause Service** | `paymentservice` |
| **Sự kiện kích hoạt (Trigger)** | Deploy `paymentservice v2.14.0` (commit `a8f3c21`) lúc `07:38 UTC` (7 phút trước alert). |
| **Cơ chế kỹ thuật** | Giảm `db_pool_max` từ `50` xuống `5` và bật `sync_fraud_check=true` (trung bình `620ms`/request) → bão hòa connection pool (`active=5/5`, `waiting=142`) → lỗi `DBConnectionPoolExhausted`. |
| **Chuỗi lan truyền lỗi** | `paymentservice` (bão hòa DB pool) → `checkoutservice` (timeout + retry 3 lần gây retry storm `190/s`, `1420` goroutines, đẩy CPU lên `84.2%`, `DeadlineExceeded`) → `frontend` (chờ vượt deadline `5000ms` → HTTP `504` `18.5%`). |
| **Các "bẫy" cần loại trừ** | - `frontend`: chỉ là nơi báo triệu chứng (CPU bình thường `41.2%`).<br>- `checkoutservice`: CPU `84.2%` là **hệ quả** của retry storm, không phải nguyên nhân gốc.<br>- `payments-postgres-db`: DB server khỏe (`15/200` connections, `p95=14ms`), lỗi nằm ở client pool của `paymentservice`.<br>- `cartservice`, `currencyservice`, `shippingservice`: đều khỏe mạnh. |
| **Khắc phục ngay** | Rollback `paymentservice` về `v2.13.4` (commit `5e2a990`, `db_pool_max=50`, async fraud check). |
| **Phòng ngừa lâu dài** | Tách fraud-check bất đồng bộ, thêm circuit breaker / backoff có jitter trên `checkoutservice`, canary gate / guardrail kiểm tra cấu hình DB pool trước rollout. |

### 3.3. Diễn biến điều tra thực tế của Agent

Khi chạy `.venv/bin/python rca_demo.py --provider auto` (chạy trên **Anthropic `claude-haiku-5-5`**), agent **tự động lặp 4 chu kỳ `agent -> tools`** (tổng **9 bước StateGraph**, **14 lần gọi tool**):

1. **Bước 1–2 (`frontend`):** Gọi song song cả 4 tool cho `frontend` → phát hiện CPU bình thường (`41.2%`), không có deploy mới, log chỉ rõ timeout khi chờ `checkoutservice.PlaceOrder`.
2. **Bước 3–4 (`checkoutservice`):** Truy tiếp sang `checkoutservice` (4 tool) → phát hiện CPU `84.2%`, `1420` goroutines, retry `190/s`, log báo `paymentservice.Charge failed after 3 attempts`; deploy `v2.5.1` từ ngày 19/12 không liên quan.
3. **Bước 5–6 (`paymentservice`):** Truy tiếp sang `paymentservice` (4 tool) → bắt trúng bản deploy `v2.14.0` lúc `07:38 UTC` (`db_pool_max=5`, `sync_fraud_check=true`) và lỗi `DBConnectionPoolExhausted (max=5, active=5, waiting=142)`.
4. **Bước 7–8 (`payments-postgres-db`):** Agent **chủ động kiểm chứng thêm tầng DB** (metrics + logs) → xác nhận PostgreSQL khỏe mạnh (`15/200` connections, `p95=14ms`, không lock contention) để loại trừ hoàn toàn lỗi phía DB server.
5. **Bước 9 (Kết luận):** Tổng hợp báo cáo RCA tiếng Việt kèm định lượng công suất pool (`5 / 0.62s ≈ 8 RPS`/replica so với tải `270 RPS`), đề xuất rollback `v2.13.4` và phương án chống tái diễn.

### 3.4. Bảng đối chiếu kết quả chạy thật với Ground Truth (Anthropic vs. Google Gemini)

Đã chạy thử cùng kịch bản `INC-2026-1221-01` trên cả hai provider để đối chiếu trực tiếp:

| Tiêu chí đối chiếu | Anthropic (`claude-haiku-5-5`) | Google (`gemini-3.5-flash-lite`) |
| :--- | :--- | :--- |
| **Số bước StateGraph** | `9 bước` (`agent -> tools` × 4 + kết luận) | `7 bước` (`agent -> tools` × 3 + kết luận) |
| **Số lần gọi tool** | `14` (`frontend`, `checkoutservice`, `paymentservice`, `payments-postgres-db`) | `12` (`frontend`, `checkoutservice`, `paymentservice`) |
| **Token sử dụng & Thời gian** | `20,256` tokens (`15,969` in / `4,287` out) · ~29s | `6,441` tokens (`5,161` in / `1,280` out) · ~15s |
| **Xác định đúng Root Cause & Trigger (`paymentservice v2.14.0`, `07:38 UTC`)** | ✅ Chính xác | ✅ Chính xác |
| **Giải thích đúng cơ chế (`db_pool_max=5` + `sync_fraud_check`)** | ✅ Chính xác (tự ước tính thêm thông lượng `5 / 0.62s ≈ 8 RPS`) | ✅ Chính xác |
| **Truy đúng chuỗi lan truyền (`payment -> checkout -> frontend`)** | ✅ Chính xác | ✅ Chính xác |
| **Không bị đánh lừa bởi CPU `84.2%` của `checkoutservice`** | ✅ Loại trừ chính xác | ✅ Loại trừ chính xác |
| **Kiểm chứng độc lập `payments-postgres-db`** | ✅ Chủ động gọi tool xác nhận DB khỏe | ⚠️ Chưa gọi tool kiểm tra DB server |
| **Độ trung thực bằng chứng (Evidence Groundedness)** | ✅ Trung thực 100%: tự ghi rõ *chưa gọi metrics của `cartservice`/`currencyservice`* | ⚠️ Có 1 nhận định vượt trace: nói đã kiểm tra metrics của `cartservice`/`currencyservice`/`shippingservice` dù trace chưa gọi tool cho 3 service này |
| **Đề xuất Immediate Mitigation & Prevention** | ✅ Đầy đủ (rollback `v2.13.4`, đối soát `tx_id=98214`, circuit breaker, timeout budget, canary gate) | ✅ Đầy đủ (rollback `v2.13.4`, lệnh `kubectl rollout undo`, CI/CD guardrail, circuit breaker) |

> **Nhận xét rút ra từ đối chiếu:** Cả 2 model đều giải đúng bài toán RCA đa bước bằng LangGraph. `claude-haiku-5-5` điều tra sâu hơn (kiểm chứng cả DB server) và bám sát bằng chứng tuyệt đối; `gemini-3.5-flash-lite` nhanh gấp đôi và tiết kiệm hơn ~3 lần token, nhưng cần có bước kiểm tra trace gọi tool nếu dùng trong hệ thống đánh giá tự động để tránh overclaim.

---

## 4. Cơ chế chọn Provider & Fallback

Cả `hello_langgraph.py` và `rca_demo.py` dùng chung bộ điều phối provider:

| Chế độ (`--provider` / `LLM_PROVIDER`) | Hành vi |
| :--- | :--- |
| `auto` *(mặc định)* | Ưu tiên chạy **Anthropic**. Nếu lỗi xác thực, hết credit, rate limit hoặc lỗi kết nối API thì in rõ lý do và tự động chạy lại graph từ đầu bằng **Google Gemini**. Nếu thiếu `ANTHROPIC_API_KEY` nhưng có `GOOGLE_API_KEY` thì chạy thẳng Google ở chế độ fallback. |
| `anthropic` | Chỉ chạy Anthropic, không fallback. |
| `google` | Ép chạy thẳng bằng Google Gemini. |

**Lưu ý kỹ thuật:**
- `ChatAnthropic` mặc định dùng `claude-haiku-5-5` và **không truyền** `temperature`, `top_p`, `top_k` (tránh lỗi HTTP 400 của Anthropic API mới).
- Khi `GOOGLE_MODEL=auto`, hệ thống tự truy vấn `google.genai.Client.models.list()` lọc model hỗ trợ `generateContent`, ưu tiên khớp **`gemini-3.5-flash-lite`** (dự phòng **`gemini-3.1-flash-lite`**) để tránh lỗi 404 do hậu tố preview.

---

## 5. Cấu trúc thư mục

```text
langgraph_demo/
├── hello_langgraph.py   # Demo 1: Hello World 1-tool + bộ khởi tạo Anthropic/Google fallback dùng chung
├── rca_demo.py          # Demo 2: Multi-step RCA Agent (4 observability tools, sự cố INC-2026-1221-01)
├── requirements.txt     # Danh sách gói trực tiếp kèm version cố định
├── .env.example         # Mẫu biến môi trường (an toàn để commit)
├── .env                 # File chứa API key thật (đã ignore bởi git)
├── .gitignore           # Bỏ qua .env, .venv/, __pycache__/, *.pyc
├── .venv/               # Python virtual environment cục bộ
└── README.md            # Tài liệu dự án & đối chiếu kết quả demo
```

---

## 6. Cài đặt & Cách chạy (Ubuntu)

**Yêu cầu:** Python `>= 3.10` (đã kiểm chứng trên Python `3.14.4`). Không dùng `sudo`, không cài vào Python hệ thống.

```bash
# 1. Tạo môi trường ảo và cài thư viện
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# 2. Tạo file .env từ mẫu và điền API key thật
cp .env.example .env
```

Biến môi trường trong `.env`:

| Biến | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `ANTHROPIC_API_KEY` | *(bắt buộc cho nhánh Anthropic)* | API key Anthropic |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | Model Anthropic (`claude-haiku-5-5`, `claude-sonnet-5-5`, ...) |
| `LLM_PROVIDER` | `auto` | `auto` \| `anthropic` \| `google` |
| `GOOGLE_API_KEY` | *(bắt buộc cho nhánh Google / fallback)* | API key Google AI Studio |
| `GOOGLE_MODEL` | `auto` | `auto` (tự khớp `gemini-3.5-flash-lite` / `3.1-flash-lite`) hoặc `model_id` cụ thể |

### Các lệnh chạy demo & kiểm thử

```bash
# --- Demo 2: Multi-Step RCA (khuyên chạy) ---
.venv/bin/python rca_demo.py                                                  # Chế độ auto (Anthropic -> Google fallback)
.venv/bin/python rca_demo.py --provider anthropic                             # Chỉ chạy Anthropic
.venv/bin/python rca_demo.py --provider google                                # Chỉ chạy Google Gemini
ANTHROPIC_API_KEY=invalid .venv/bin/python rca_demo.py --provider auto        # Mô phỏng lỗi Anthropic để test fallback thật

# --- Demo 1: Hello World 1-tool ---
.venv/bin/python hello_langgraph.py                                           # Chế độ auto
.venv/bin/python hello_langgraph.py --provider google                         # Ép chạy Google Gemini
ANTHROPIC_API_KEY=invalid .venv/bin/python hello_langgraph.py --provider auto # Test fallback trên Hello World
```
