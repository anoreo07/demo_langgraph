"""Multi-step RCA (Root Cause Analysis) Demo using LangGraph v1.x.

Scenario (based on Google Cloud Online Boutique microservices architecture):
- Symptom: At 07:45 UTC, `frontend` alerts with 18.5% HTTP 504 on `POST /cart/checkout`.
- Cascading effect: `checkoutservice` shows high CPU (84.2%) and timeouts due to retry storms.
- Ground Truth Root Cause: `paymentservice` release `v2.14.0` at 07:38 UTC shrank DB pool
  from 50 to 5 and added synchronous fraud-check queries, exhausting the DB pool.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from hello_langgraph import (
    ANTHROPIC_FALLBACK_ERRORS,
    DEFAULT_MODEL,
    VALID_PROVIDERS,
    create_google_llm,
    create_llm,
    extract_text,
    has_valid_anthropic_key,
    has_valid_google_key,
    resolve_provider,
    validate_api_key,
)

# ---------------------------------------------------------------------------
# Simulated production telemetry for Incident INC-2026-1221-01
# ---------------------------------------------------------------------------

SERVICE_METRICS: dict[str, dict[str, Any]] = {
    "frontend": {
        "service": "frontend",
        "window": "07:40-07:45 UTC",
        "status": "degraded",
        "cpu_percent": 41.2,
        "memory_percent": 52.0,
        "rps": 320,
        "p95_latency_ms": 4820,
        "p99_latency_ms": 4950,
        "error_rate_percent": 18.5,
        "top_failing_endpoint": "POST /cart/checkout (HTTP 504 Gateway Timeout)",
        "active_replicas": "4/4",
    },
    "checkoutservice": {
        "service": "checkoutservice",
        "window": "07:40-07:45 UTC",
        "status": "degraded",
        "cpu_percent": 84.2,
        "memory_percent": 68.5,
        "rps": 285,
        "p95_latency_ms": 4600,
        "p99_latency_ms": 4900,
        "error_rate_percent": 16.4,
        "active_replicas": "3/3",
        "extra": {
            "grpc_retry_rate_per_sec": 190,
            "inflight_goroutines": 1420,
        },
    },
    "cartservice": {
        "service": "cartservice",
        "window": "07:40-07:45 UTC",
        "status": "healthy",
        "cpu_percent": 22.0,
        "memory_percent": 39.4,
        "rps": 410,
        "p95_latency_ms": 28,
        "p99_latency_ms": 45,
        "error_rate_percent": 0.01,
        "active_replicas": "2/2",
    },
    "currencyservice": {
        "service": "currencyservice",
        "window": "07:40-07:45 UTC",
        "status": "healthy",
        "cpu_percent": 19.5,
        "memory_percent": 34.1,
        "rps": 520,
        "p95_latency_ms": 18,
        "p99_latency_ms": 31,
        "error_rate_percent": 0.0,
        "active_replicas": "2/2",
    },
    "shippingservice": {
        "service": "shippingservice",
        "window": "07:40-07:45 UTC",
        "status": "healthy",
        "cpu_percent": 17.8,
        "memory_percent": 31.0,
        "rps": 140,
        "p95_latency_ms": 35,
        "p99_latency_ms": 58,
        "error_rate_percent": 0.0,
        "active_replicas": "2/2",
    },
    "paymentservice": {
        "service": "paymentservice",
        "window": "07:40-07:45 UTC",
        "status": "critical",
        "cpu_percent": 38.6,
        "memory_percent": 57.3,
        "rps": 270,
        "p95_latency_ms": 4200,
        "p99_latency_ms": 4850,
        "error_rate_percent": 22.0,
        "active_replicas": "3/3",
        "extra": {
            "db_connection_pool_max": 5,
            "db_connection_pool_active": 5,
            "db_connection_pool_waiting": 142,
            "fraud_check_avg_ms": 620,
        },
    },
    "payments-postgres-db": {
        "service": "payments-postgres-db",
        "window": "07:40-07:45 UTC",
        "status": "healthy",
        "cpu_percent": 29.4,
        "memory_percent": 61.0,
        "active_connections": "15/200",
        "p95_query_ms": 14,
        "note": "Database server itself is healthy with ample connection capacity.",
    },
}

SERVICE_DEPENDENCIES: dict[str, dict[str, list[str]]] = {
    "frontend": {
        "upstream": ["api-gateway"],
        "downstream": ["checkoutservice", "cartservice", "currencyservice"],
    },
    "checkoutservice": {
        "upstream": ["frontend"],
        "downstream": ["cartservice", "currencyservice", "shippingservice", "paymentservice"],
    },
    "cartservice": {
        "upstream": ["frontend", "checkoutservice"],
        "downstream": ["redis-cart"],
    },
    "currencyservice": {
        "upstream": ["frontend", "checkoutservice"],
        "downstream": [],
    },
    "shippingservice": {
        "upstream": ["checkoutservice"],
        "downstream": [],
    },
    "paymentservice": {
        "upstream": ["checkoutservice"],
        "downstream": ["payments-postgres-db"],
    },
    "payments-postgres-db": {
        "upstream": ["paymentservice"],
        "downstream": [],
    },
}

SERVICE_LOGS: dict[str, list[str]] = {
    "frontend": [
        "07:42:11 UTC WARN  [POST /cart/checkout] upstream checkoutservice slow: 4710ms",
        "07:43:04 UTC ERROR [POST /cart/checkout] 504 Gateway Timeout waiting for checkoutservice.PlaceOrder (deadline=5000ms)",
        "07:44:52 UTC ERROR [POST /cart/checkout] 504 Gateway Timeout waiting for checkoutservice.PlaceOrder (deadline=5000ms)",
    ],
    "checkoutservice": [
        "07:41:09 UTC WARN  paymentservice.Charge timed out after 1500ms; retrying attempt=2/3",
        "07:41:11 UTC WARN  paymentservice.Charge timed out after 1500ms; retrying attempt=3/3",
        "07:41:12 UTC ERROR PlaceOrder failed: rpc error: code = DeadlineExceeded desc = paymentservice.Charge failed after 3 attempts",
        "07:43:20 UTC WARN  goroutine count elevated (1420) due to concurrent retries to paymentservice",
    ],
    "cartservice": [
        "07:42:00 UTC INFO  GetCart p95=28ms, Redis hit rate 99.4%",
    ],
    "currencyservice": [
        "07:42:00 UTC INFO  Convert completed normally, error_rate=0%",
    ],
    "shippingservice": [
        "07:42:00 UTC INFO  GetQuote completed normally, error_rate=0%",
    ],
    "paymentservice": [
        "07:38:15 UTC INFO  Started paymentservice version=v2.14.0 (db_pool_max=5, sync_fraud_check=true)",
        "07:39:48 UTC WARN  DB connection pool saturated: active=5/5, waiting=38",
        "07:41:10 UTC ERROR DBConnectionPoolExhausted: timeout waiting 1500ms for connection from pool (max=5, active=5, waiting=142)",
        "07:42:05 UTC ERROR Charge failed for tx_id=98214: DBConnectionPoolExhausted during synchronous fraud-check query",
    ],
    "payments-postgres-db": [
        "07:42:00 UTC INFO  PostgreSQL healthy: 15/200 connections active, no lock contention, p95_query=14ms",
    ],
}

SERVICE_DEPLOYMENTS: dict[str, list[dict[str, str]]] = {
    "frontend": [
        {
            "version": "v3.8.2",
            "deployed_at": "2026-12-18 14:10 UTC",
            "commit": "c19e40b",
            "summary": "Update checkout button copy",
        }
    ],
    "checkoutservice": [
        {
            "version": "v2.5.1",
            "deployed_at": "2026-12-19 09:30 UTC",
            "commit": "7d2b11a",
            "summary": "Add trace_id to order audit logs",
        }
    ],
    "cartservice": [
        {
            "version": "v1.9.0",
            "deployed_at": "2026-12-15 11:00 UTC",
            "commit": "3f0c82e",
            "summary": "Upgrade Redis client library",
        }
    ],
    "currencyservice": [
        {
            "version": "v1.4.3",
            "deployed_at": "2026-12-10 08:20 UTC",
            "commit": "9a1e55d",
            "summary": "Refresh ECB FX rate table",
        }
    ],
    "shippingservice": [
        {
            "version": "v1.7.0",
            "deployed_at": "2026-12-12 16:45 UTC",
            "commit": "4b8d10c",
            "summary": "Add express shipping tier",
        }
    ],
    "paymentservice": [
        {
            "version": "v2.14.0",
            "deployed_at": "2026-12-21 07:38 UTC",
            "commit": "a8f3c21",
            "summary": "Enable strict synchronous fraud-check DB query and set db_pool_max=5 (reduced from 50)",
        },
        {
            "version": "v2.13.4",
            "deployed_at": "2026-12-17 10:15 UTC",
            "commit": "5e2a990",
            "summary": "Previous stable release (db_pool_max=50, async fraud check)",
        },
    ],
    "payments-postgres-db": [],
}

INCIDENT_ALERT_PROMPT = (
    "Cảnh báo sự cố INC-2026-1221-01 lúc 07:45 UTC: service `frontend` đang có "
    "tỷ lệ lỗi HTTP 504 Gateway Timeout đạt 18.5% và độ trễ p99 đạt 4950ms trên "
    "endpoint `POST /cart/checkout`. Khách hàng không thể hoàn tất thanh toán.\n\n"
    "Hãy dùng các công cụ quan sát để tự điều tra từ triệu chứng đến nguyên nhân gốc "
    "(Root Cause Analysis) và báo cáo ngắn gọn, có cấu trúc bằng tiếng Việt gồm:\n"
    "1. Nguyên nhân gốc (Root Cause) & sự kiện kích hoạt (Trigger)\n"
    "2. Chuỗi lan truyền lỗi (Propagation Chain)\n"
    "3. Bằng chứng chính từ metrics, logs, deployments (và lý do loại trừ các service bị hiểu nhầm)\n"
    "4. Phương án khắc phục ngay (Immediate Mitigation) & phòng ngừa lâu dài (Long-term Prevention)"
)

RCA_SYSTEM_PROMPT = (
    "Bạn là kỹ sư SRE chuyên điều tra sự cố (Root Cause Analysis - RCA) cho hệ thống microservices. "
    "Luôn thu thập đủ bằng chứng qua các tool quan sát (metrics, dependencies, logs, deployments) "
    "trước khi kết luận; không đoán mò. Khi thấy một service bị timeout hoặc CPU cao, hãy kiểm tra "
    "tiếp các downstream dependency và lịch sử deploy gần nhất để tìm đúng nguyên nhân gốc."
)


# ---------------------------------------------------------------------------
# Observability tools
# ---------------------------------------------------------------------------


@tool
def get_service_metrics(service_name: str) -> str:
    """Get runtime metrics (status, CPU, memory, latency, error rate, pool stats) for a service."""
    key = service_name.strip().lower()
    data = SERVICE_METRICS.get(key)
    if not data:
        return json.dumps(
            {
                "error": f"Unknown service '{service_name}'",
                "known_services": sorted(SERVICE_METRICS.keys()),
            },
            ensure_ascii=False,
        )
    return json.dumps(data, ensure_ascii=False)


@tool
def get_service_dependencies(service_name: str) -> str:
    """Get upstream callers and downstream dependencies of a service."""
    key = service_name.strip().lower()
    data = SERVICE_DEPENDENCIES.get(key)
    if not data:
        return json.dumps(
            {
                "error": f"Unknown service '{service_name}'",
                "known_services": sorted(SERVICE_DEPENDENCIES.keys()),
            },
            ensure_ascii=False,
        )
    return json.dumps({"service": key, **data}, ensure_ascii=False)


@tool
def get_recent_logs(service_name: str) -> str:
    """Get recent error/warning logs (07:38-07:45 UTC) for a service."""
    key = service_name.strip().lower()
    logs = SERVICE_LOGS.get(key)
    if logs is None:
        return json.dumps(
            {
                "error": f"Unknown service '{service_name}'",
                "known_services": sorted(SERVICE_LOGS.keys()),
            },
            ensure_ascii=False,
        )
    return json.dumps({"service": key, "logs": logs}, ensure_ascii=False)


@tool
def get_recent_deployments(service_name: str) -> str:
    """Get recent deployment history (version, timestamp, commit, summary) for a service."""
    key = service_name.strip().lower()
    deploys = SERVICE_DEPLOYMENTS.get(key)
    if deploys is None:
        return json.dumps(
            {
                "error": f"Unknown service '{service_name}'",
                "known_services": sorted(SERVICE_DEPLOYMENTS.keys()),
            },
            ensure_ascii=False,
        )
    return json.dumps({"service": key, "deployments": deploys}, ensure_ascii=False)


RCA_TOOLS = [
    get_service_metrics,
    get_service_dependencies,
    get_recent_logs,
    get_recent_deployments,
]


def build_rca_graph(llm: BaseChatModel) -> StateGraph:
    """Build the cyclic RCA StateGraph: START -> agent -> (tools -> agent | END)."""
    model_with_tools = llm.bind_tools(RCA_TOOLS)
    tool_node = ToolNode(RCA_TOOLS)

    def agent(state: MessagesState) -> dict[str, list[Any]]:
        response = model_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph


def run_rca_graph(provider_label: str, model_id: str, llm: BaseChatModel) -> None:
    app = build_rca_graph(llm).compile()

    print(f"Incident: INC-2026-1221-01 (Online Boutique Checkout Outage)")
    print(f"Provider: {provider_label}")
    print(f"Model: {model_id}")
    print("-" * 70)

    executed_nodes: list[str] = []
    called_tools: list[str] = []
    final_answer = ""
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0

    initial_messages = [
        SystemMessage(content=RCA_SYSTEM_PROMPT),
        HumanMessage(content=INCIDENT_ALERT_PROMPT),
    ]

    for step_idx, chunk in enumerate(
        app.stream({"messages": initial_messages}, stream_mode="updates"),
        start=1,
    ):
        for node_name, update in chunk.items():
            executed_nodes.append(node_name)
            print(f"[Bước {step_idx}] Node: {node_name}")

            for msg in update.get("messages", []):
                if isinstance(msg, AIMessage):
                    if msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_name = tc.get("name", "<unknown>")
                            tool_args = tc.get("args", {})
                            called_tools.append(f"{tool_name}({tool_args.get('service_name', '')})")
                            print(f"  -> Gọi tool: {tool_name}({tool_args})")
                    text = extract_text(msg.content)
                    if text:
                        final_answer = text
                    usage = getattr(msg, "usage_metadata", None)
                    if usage:
                        in_tok = int(usage.get("input_tokens", 0))
                        out_tok = int(usage.get("output_tokens", 0))
                        tot_tok = int(usage.get("total_tokens", in_tok + out_tok))
                        total_input_tokens += in_tok
                        total_output_tokens += out_tok
                        total_tokens += tot_tok
                        print(
                            f"  -> usage_metadata: input={in_tok}, output={out_tok}, total={tot_tok}"
                        )
                elif isinstance(msg, ToolMessage):
                    print(f"  -> Kết quả [{msg.name}]: {msg.content}")

    print("-" * 70)
    print(f"Chuỗi node ({len(executed_nodes)} bước): {' -> '.join(executed_nodes)}")
    print(f"Tổng số lần gọi tool ({len(called_tools)}): {', '.join(called_tools)}")
    print(
        f"Tổng usage_metadata: input_tokens={total_input_tokens}, "
        f"output_tokens={total_output_tokens}, total_tokens={total_tokens}"
    )
    print("\n=== BÁO CÁO RCA TỪ AGENT ===")
    print(final_answer)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demo điều tra sự cố đa bước (RCA) bằng LangGraph v1.x."
    )
    parser.add_argument(
        "--provider",
        choices=VALID_PROVIDERS,
        default=None,
        help="Chọn LLM provider (ghi đè LLM_PROVIDER): auto | anthropic | google",
    )
    return parser.parse_args(argv)


def run_google_rca(provider_label: str) -> None:
    if not has_valid_google_key():
        print(
            "Lỗi: Thiếu GOOGLE_API_KEY hợp lệ trong .env.",
            file=sys.stderr,
        )
        sys.exit(1)
    google_llm, google_model_id = create_google_llm()
    run_rca_graph(provider_label, google_model_id, google_llm)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parse_args(argv)
    provider = resolve_provider(args.provider)

    if provider == "anthropic":
        validate_api_key()
        model_id = (os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL).strip()
        run_rca_graph("anthropic", model_id, create_llm(model_id))
        return

    if provider == "google":
        run_google_rca("google")
        return

    if has_valid_anthropic_key():
        model_id = (os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL).strip()
        try:
            run_rca_graph("anthropic", model_id, create_llm(model_id))
            return
        except ANTHROPIC_FALLBACK_ERRORS as exc:
            print(
                f"\n[Fallback] Anthropic gặp lỗi ({type(exc).__name__}: {exc}).",
                file=sys.stderr,
            )
            if has_valid_google_key():
                print(
                    "[Fallback] Chuyển sang Google Gemini và chạy lại RCA graph từ đầu...\n",
                    file=sys.stderr,
                )
                run_google_rca("google (fallback)")
                return
            print(
                "Lỗi: Không thể fallback vì thiếu GOOGLE_API_KEY trong .env.",
                file=sys.stderr,
            )
            sys.exit(1)

    if has_valid_google_key():
        print(
            "[Fallback] Thiếu ANTHROPIC_API_KEY — chạy RCA ở chế độ fallback Google Gemini.\n",
            file=sys.stderr,
        )
        run_google_rca("google (fallback)")
        return

    print(
        "Lỗi: Chưa cấu hình ANTHROPIC_API_KEY hoặc GOOGLE_API_KEY hợp lệ trong .env.",
        file=sys.stderr,
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
