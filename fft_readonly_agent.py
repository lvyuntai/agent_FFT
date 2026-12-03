"""First Deep Agents experiment: inspect selected KFR source files read-only."""
import os
from pathlib import Path

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "kfr-fft-old"
ALLOWED = (PROJECT / "tests", PROJECT / "include")
load_dotenv(HERE / ".env")


def allowed_file(path: Path) -> bool:
    path = path.resolve()
    return path.suffix in {".cpp", ".hpp", ".h"} and any(
        path.is_relative_to(root.resolve()) for root in ALLOWED
    )


@tool
def read_project_file(path: str, start_line: int = 1, count: int = 100) -> str:
    """Read numbered lines from a C++ source file under tests/ or include/. Path is relative to project root."""
    target = (PROJECT / path).resolve()
    if not allowed_file(target) or not target.is_file():
        return "Access denied or file not found. Only C++ source files under tests/ and include/ are allowed."
    if start_line < 1 or not 1 <= count <= 200:
        return "start_line must be >= 1 and count must be between 1 and 200."
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1)
                     if start_line <= i < start_line + count) or "No lines in this range."


@tool
def search_project_text(query: str) -> str:
    """Search for a literal string in C++ source files under tests/ and include/, returning paths and line numbers."""
    if not query or len(query) > 100 or "\n" in query:
        return "Provide a single nonempty search string of at most 100 characters."
    matches = []
    for root in ALLOWED:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or not allowed_file(path):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if query in line:
                    matches.append(f"{path.relative_to(PROJECT)}:{number}: {line[:300]}")
                    if len(matches) >= 60:
                        return "\n".join(matches) + "\n[Stopped after 60 matches; refine the query.]"
    return "\n".join(matches) or "No matches found."


def main() -> None:
    if not os.getenv("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY is missing; check langchain_test/.env without sharing its contents.")
    model = ChatOpenAI(model="deepseek-chat", api_key=os.environ["DEEPSEEK_API_KEY"],
                       base_url="https://api.deepseek.com/v1", temperature=0)
    agent = create_deep_agent(
        model=model,
        tools=[read_project_file, search_project_text],
        middleware=[ToolCallLimitMiddleware(run_limit=8, exit_behavior="end")],
        system_prompt=("You are a C++ code-reading assistant. Inspect actual project files using "
                       "read_project_file and search_project_text; cite relative paths and line numbers. "
                       "Never repeat a tool call with identical arguments; the earlier result remains available. "
                       "Once you have evidence, stop searching and answer. Clearly identify uncertainty. "
                       "Respond in Chinese. Do not change the project."),
    )
    question = ("只完成以下两步：1. 使用 read_project_file 读取 tests/dft_test.cpp；"
                "2. 使用 search_project_text 搜索 'dft.execute'。然后直接回答："
                "FFT 如何调用？测试覆盖哪些精度、方向和长度？如何验证结果？"
                "请引用文件和行号。不需要研究 FFT 算法内部。")
    print("开始运行；以下实时显示模型和工具的执行过程。", flush=True)
    final_answer = None
    try:
        for update in agent.stream(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": 80},
            stream_mode="updates",
        ):
            for node, data in update.items():
                if not isinstance(data, dict):
                    continue
                for message in data.get("messages", []):
                    if getattr(message, "type", "") == "tool":
                        content = str(message.content)
                        print(f"[工具返回] {message.name}: {content[:500]}", flush=True)
                    elif getattr(message, "type", "") == "ai":
                        for call in getattr(message, "tool_calls", []):
                            print(f"[调用工具] {call['name']}: {call['args']}", flush=True)
                        if message.content:
                            final_answer = message.content
                            print(f"[模型回复] {message.content}", flush=True)
        if final_answer is None:
            print("运行结束，但没有收到可显示的模型文本。", flush=True)
    except GraphRecursionError:
        print("\nAgent 达到了 80 步上限，尚未正常结束。"
              "请提供上面的工具调用和返回记录，以便定位循环原因。", flush=True)
        raise


if __name__ == "__main__":
    main()
