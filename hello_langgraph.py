"""Hello World LangGraph v1.x with Anthropic Claude 5.5 + Google Gemini fallback."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Literal

import anthropic
import httpx
from dotenv import load_dotenv
from google import genai
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_GOOGLE_MODEL = "auto"
DEFAULT_PROVIDER = "auto"
VALID_PROVIDERS = ("auto", "anthropic", "google")
GOOGLE_FALLBACK_MODEL_FAMILIES = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
PLACEHOLDER_API_KEY = "your_anthropic_api_key_here"
PLACEHOLDER_GOOGLE_API_KEY = "your_google_api_key_here"
ANTHROPIC_FALLBACK_ERRORS = (
    anthropic.APIError,
    httpx.HTTPError,
    ConnectionError,
    TimeoutError,
)

MOCK_SERVICE_METRICS: dict[str, dict[str, Any]] = {
    "checkoutservice": {
        "service": "checkoutservice",
        "status": "degraded",
        "cpu_percent": 78.4,
        "memory_percent": 64.2,
        "p95_latency_ms": 412,
        "error_rate_percent": 1.8,
        "active_replicas": "3/3",
        "note": "Latency elevated due to payment-gateway retry spikes.",
    },
    "cartservice": {
        "service": "cartservice",
        "status": "healthy",
        "cpu_percent": 24.1,
        "memory_percent": 41.0,
        "p95_latency_ms": 38,
        "error_rate_percent": 0.02,
        "active_replicas": "2/2",
        "note": "Operating within normal SLO.",
    },
}


@tool
def get_service_health(service_name: str) -> str:
    """Return simulated runtime health metrics (status, CPU, memory, latency) for a microservice."""
    normalized = service_name.strip().lower()
    metrics = MOCK_SERVICE_METRICS.get(
        normalized,
        {
            "service": normalized,
            "status": "healthy",
            "cpu_percent": 31.5,
            "memory_percent": 48.0,
            "p95_latency_ms": 65,
            "error_rate_percent": 0.1,
            "active_replicas": "2/2",
            "note": "Simulated default metrics.",
        },
    )
    return json.dumps(metrics, ensure_ascii=False)


TOOLS = [get_service_health]


def create_llm(model_name: str | None = None) -> ChatAnthropic:
    """Create ChatAnthropic without passing sampling parameters (temperature/top_p/top_k)."""
    selected_model = (model_name or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL).strip()
    # IMPORTANT: Do not pass temperature, top_p, or top_k (Anthropic API / Claude 5.5 rejects them with HTTP 400).
    return ChatAnthropic(model=selected_model)


def resolve_google_model(api_key: str, configured_model: str | None = None) -> str:
    """Resolve Google Gemini model_id, auto-discovering 3.5 Flash Lite (or 3.1 Flash Lite) when set to 'auto'."""
    requested = (
        configured_model
        if configured_model is not None
        else (os.getenv("GOOGLE_MODEL") or DEFAULT_GOOGLE_MODEL)
    ).strip()
    if requested and requested.lower() != "auto":
        return requested.removeprefix("models/")

    client = genai.Client(api_key=api_key)
    available_ids: list[str] = []
    for model in client.models.list():
        actions = [str(action).lower() for action in (model.supported_actions or [])]
        if "generatecontent" not in actions:
            continue
        raw_name = (model.name or "").strip()
        if not raw_name:
            continue
        available_ids.append(raw_name.removeprefix("models/"))

    specialized_tags = ("tts", "audio", "image", "robotics", "computer-use", "live")
    for family in GOOGLE_FALLBACK_MODEL_FAMILIES:
        matches = [
            mid
            for mid in available_ids
            if mid == family or mid.startswith(f"{family}-") or family in mid
        ]
        if not matches:
            continue
        general_matches = [
            mid for mid in matches if not any(tag in mid for tag in specialized_tags)
        ]
        candidates = general_matches or matches
        if family in candidates:
            return family
        preview_alias = f"{family}-preview"
        if preview_alias in candidates:
            return preview_alias
        return sorted(candidates, reverse=True)[0]

    raise RuntimeError(
        "Không tìm thấy model Google hỗ trợ generateContent khớp "
        f"{' hoặc '.join(GOOGLE_FALLBACK_MODEL_FAMILIES)}."
    )


def create_google_llm(
    model_name: str | None = None,
    api_key: str | None = None,
) -> tuple[ChatGoogleGenerativeAI, str]:
    """Create ChatGoogleGenerativeAI and return (llm, resolved_model_id)."""
    resolved_key = (api_key if api_key is not None else (os.getenv("GOOGLE_API_KEY") or "")).strip()
    resolved_model = resolve_google_model(resolved_key, configured_model=model_name)
    llm = ChatGoogleGenerativeAI(model=resolved_model, google_api_key=resolved_key)
    return llm, resolved_model


def build_graph(
    model_name: str | None = None,
    llm: BaseChatModel | None = None,
) -> StateGraph:
    """Build the cyclic StateGraph: START -> agent -> (tools -> agent | END)."""
    active_llm = llm if llm is not None else create_llm(model_name)
    model_with_tools = active_llm.bind_tools(TOOLS)
    tool_node = ToolNode(TOOLS)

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
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END,
        },
    )
    graph.add_edge("tools", "agent")
    return graph


def extract_text(content: Any) -> str:
    """Extract readable text from a LangChain message content (string or content blocks)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def has_valid_anthropic_key() -> bool:
    """Check whether ANTHROPIC_API_KEY is configured without ever exposing its value."""
    api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
    return bool(api_key and api_key != PLACEHOLDER_API_KEY)


def has_valid_google_key() -> bool:
    """Check whether GOOGLE_API_KEY is configured without ever exposing its value."""
    api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    return bool(api_key and api_key != PLACEHOLDER_GOOGLE_API_KEY)


def validate_api_key() -> None:
    """Ensure ANTHROPIC_API_KEY is configured without ever printing its value."""
    if not has_valid_anthropic_key():
        print(
            "Lỗi: Thiếu hoặc chưa cấu hình ANTHROPIC_API_KEY hợp lệ trong file .env.\n"
            "Vui lòng tạo/cập nhật file .env với ANTHROPIC_API_KEY thật (tham khảo .env.example) rồi chạy lại.",
            file=sys.stderr,
        )
        sys.exit(1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hello World LangGraph v1.x với Anthropic Claude và fallback Google Gemini."
    )
    parser.add_argument(
        "--provider",
        choices=VALID_PROVIDERS,
        default=None,
        help="Chọn LLM provider (ghi đè biến môi trường LLM_PROVIDER): auto | anthropic | google",
    )
    return parser.parse_args(argv)


def resolve_provider(cli_provider: str | None) -> str:
    provider = (cli_provider or os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if provider not in VALID_PROVIDERS:
        print(
            f"Lỗi: Giá trị LLM_PROVIDER='{provider}' không hợp lệ. "
            f"Chỉ chấp nhận: {', '.join(VALID_PROVIDERS)}.",
            file=sys.stderr,
        )
        sys.exit(1)
    return provider


def run_graph(provider_label: str, model_id: str, llm: BaseChatModel, prompt: str) -> None:
    app = build_graph(llm=llm).compile()

    print(f"Provider: {provider_label}")
    print(f"Model: {model_id}")
    print(f"Prompt: {prompt}")
    print("-" * 60)

    executed_nodes: list[str] = []
    called_tools: list[str] = []
    final_answer = ""
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0

    for step_idx, chunk in enumerate(
        app.stream({"messages": [HumanMessage(content=prompt)]}, stream_mode="updates"),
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
                            called_tools.append(tool_name)
                            print(f"  -> Yêu cầu gọi tool: {tool_name}({tool_args})")
                    text = extract_text(msg.content)
                    if text:
                        final_answer = text
                        print(f"  -> Phản hồi agent: {text}")
                    usage = getattr(msg, "usage_metadata", None)
                    if usage:
                        in_tok = int(usage.get("input_tokens", 0))
                        out_tok = int(usage.get("output_tokens", 0))
                        tot_tok = int(usage.get("total_tokens", in_tok + out_tok))
                        total_input_tokens += in_tok
                        total_output_tokens += out_tok
                        total_tokens += tot_tok
                        print(f"  -> usage_metadata: {usage}")
                elif isinstance(msg, ToolMessage):
                    print(f"  -> Kết quả tool [{msg.name}]: {msg.content}")

    print("-" * 60)
    print(f"Chuỗi node đã chạy: {' -> '.join(executed_nodes)}")
    print(f"Tool đã gọi: {', '.join(called_tools) if called_tools else '(không có)'}")
    print(
        f"Tổng usage_metadata: input_tokens={total_input_tokens}, "
        f"output_tokens={total_output_tokens}, total_tokens={total_tokens}"
    )
    print("\nCâu trả lời cuối cùng:")
    print(final_answer)


def run_google_branch(prompt: str, provider_label: str) -> None:
    if not has_valid_google_key():
        print(
            "Lỗi: Thiếu hoặc chưa cấu hình GOOGLE_API_KEY hợp lệ trong file .env.\n"
            "Vui lòng bổ sung GOOGLE_API_KEY vào .env (tham khảo .env.example) rồi chạy lại.",
            file=sys.stderr,
        )
        sys.exit(1)
    try:
        google_llm, google_model_id = create_google_llm()
        run_graph(provider_label, google_model_id, google_llm, prompt)
    except Exception as exc:
        print(f"Lỗi khi chạy Google Gemini: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parse_args(argv)
    provider = resolve_provider(args.provider)

    prompt = (
        "Kiểm tra giúp trạng thái service checkoutservice "
        "và tóm tắt ngắn gọn bằng tiếng Việt."
    )

    if provider == "anthropic":
        validate_api_key()
        anthropic_model = (os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL).strip()
        run_graph("anthropic", anthropic_model, create_llm(anthropic_model), prompt)
        return

    if provider == "google":
        run_google_branch(prompt, provider_label="google")
        return

    # provider == "auto"
    if has_valid_anthropic_key():
        anthropic_model = (os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL).strip()
        try:
            run_graph("anthropic", anthropic_model, create_llm(anthropic_model), prompt)
            return
        except ANTHROPIC_FALLBACK_ERRORS as exc:
            print(
                f"\n[Fallback] Anthropic gặp lỗi ({type(exc).__name__}: {exc}).",
                file=sys.stderr,
            )
            if has_valid_google_key():
                print(
                    "[Fallback] Tự động chuyển sang Google Gemini và chạy lại graph từ đầu...\n",
                    file=sys.stderr,
                )
                run_google_branch(prompt, provider_label="google (fallback)")
                return
            print(
                "Lỗi: Không thể fallback sang Google Gemini vì chưa cấu hình GOOGLE_API_KEY trong .env.",
                file=sys.stderr,
            )
            sys.exit(1)

    if has_valid_google_key():
        print(
            "[Fallback] Thiếu ANTHROPIC_API_KEY hợp lệ — đang chạy ở chế độ fallback bằng Google Gemini.\n",
            file=sys.stderr,
        )
        run_google_branch(prompt, provider_label="google (fallback)")
        return

    print(
        "Lỗi: Chưa cấu hình ANTHROPIC_API_KEY hoặc GOOGLE_API_KEY hợp lệ trong file .env.\n"
        "Vui lòng bổ sung ít nhất một API key vào .env (tham khảo .env.example) rồi chạy lại.",
        file=sys.stderr,
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
