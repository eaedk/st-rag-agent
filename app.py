"""
Agentic RAG — Native LangChain Agents (Streamlit)
Fixes:
- Inline "Thinking…" under the latest user message (not at the top)
- User message renders immediately; reply follows after processing
- No blocking overlay; UI doesn't look frozen while generating
- Persistent sources (docs + web) per turn
- Per-turn tool logs + export

Agent modes:
1) Tool-Calling → create_tool_calling_agent (best with OpenAI tool-calling models)
2) ReAct       → create_react_agent (provider-agnostic via init_chat_model)

Tools:
- retrieve(query, k): vector retriever over selected docs (or all)
- web_search(query, k): Internet search (Tavily if available, else DuckDuckGo); toggle in sidebar

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations
import json
import re
from typing import List, Dict, Tuple, Callable, Optional, Any

import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import StructuredTool
from langchain.agents import create_tool_calling_agent, create_react_agent, AgentExecutor

# Web search tools
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.tools.ddg_search.tool import DuckDuckGoSearchRun

from rag_store import RAGStore, format_docs_for_context, DocMeta


APP_TITLE = "📚 Agentic RAG — Native LangChain (Persistent Sources + Logs)"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 5000
DEFAULT_SYSTEM_PROMPT = (
    "You are a concise research assistant. Use tools when needed. "
    "When you use retrieved document snippets, cite them inline as [S1], [S2], … corresponding to the snippet IDs. "
    "If the answer is not grounded in retrieved/search context, reply exactly: I don't know."
)
MAX_AGENT_STEPS = 4  # safety guard


# ------------------------------
# Session & Utilities
# ------------------------------
def init_session_state():
    ss = st.session_state
    # Full transcript (source of truth for UI/export):
    # each assistant turn keeps: sources_retrieval[], sources_web[], tools_log[]
    ss.setdefault("turns", [])           # [{role, content, ...}]
    ss.setdefault("lc_history", [])      # List[BaseMessage] for agents
    # Controls
    ss.setdefault("model_name", DEFAULT_MODEL)
    ss.setdefault("temperature", DEFAULT_TEMPERATURE)
    ss.setdefault("max_tokens", DEFAULT_MAX_TOKENS)
    ss.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
    ss.setdefault("selected_doc_ids", [])   # List[str]
    ss.setdefault("web_enabled", False)
    ss.setdefault("agent_mode", "Tool-Calling")  # or "ReAct"
    # Per-turn scratch (filled by tools)
    ss.setdefault("last_sources_retrieval", [])  # List[Dict]
    ss.setdefault("last_sources_web", [])        # List[Dict]


def clear_history():
    st.session_state.turns = []
    st.session_state.lc_history = []


def add_user_turn(text: str):
    st.session_state.turns.append({"role": "user", "content": text})
    st.session_state.lc_history.append(HumanMessage(text))


def add_assistant_turn(text: str, tools_log: List[Dict[str, Any]] | None = None):
    ss = st.session_state
    ss.turns.append(
        {
            "role": "assistant",
            "content": text,
            "sources_retrieval": ss.last_sources_retrieval,
            "sources_web": ss.last_sources_web,
            "tools_log": tools_log or [],
        }
    )
    ss.lc_history.append(AIMessage(text))
    # reset per-turn scratch
    ss.last_sources_retrieval = []
    ss.last_sources_web = []

# ------------------------------
# Math rendering helpers (SAFE)
# ------------------------------
# Simple token patterns that should be inline math if found outside $...$
_INLINE_LATEX_PATTERNS = [
    r"\\frac\{[^{}]+\}\{[^{}]+\}",
    r"\\sum(?:_[^{\s]+|\{[^{}]+\})?(?:\^\{[^{}]+\}|\^[^{\s]+)?",
    r"\\prod(?:_[^{\s]+|\{[^{}]+\})?(?:\^\{[^{}]+\}|\^[^{\s]+)?",
    r"\\int(?:_[^{\s]+|\{[^{}]+\})?(?:\^\{[^{}]+\}|\^[^{\s]+)?",
    r"\\mathcal\{[^{}]+\}",
    r"\\mathrm\{[^{}]+\}",
    r"\\mathbf\{[^{}]+\}",
    r"\\text\{[^{}]+\}",
    r"\\alpha|\\beta|\\gamma|\\theta|\\sigma|\\mu|\\lambda|\\nabla|\\cdot|\\times",
]

_CODE_FENCE_RE = re.compile(r"(^```.*?$)(.*?)(^```$)", re.MULTILINE | re.DOTALL)
_DOLLAR_REGION_RE = re.compile(r"\$(?:\\\$|[^\$])+\$|(?:\$\$[\s\S]*?\$\$)")
_PAREN_BRACKET_TO_DOLLARS = [
    (re.compile(r"\\\[(.*?)\\\]", re.DOTALL), r"$$\1$$"),
    (re.compile(r"\\\((.*?)\\\)", re.DOTALL), r"$\1$"),
]

def _wrap_inline_tokens(text: str) -> str:
    """Wrap obvious LaTeX tokens in $...$ if not already inside $...$ or code."""
    # First, protect code fences by replacing them with placeholders
    code_blocks = []
    def _code_replacer(m):
        code_blocks.append(m.group(0))
        return f"@@CODEBLOCK{len(code_blocks)-1}@@"
    protected = _CODE_FENCE_RE.sub(_code_replacer, text)

    # Convert \[...\] / \(...\)
    for rx, repl in _PAREN_BRACKET_TO_DOLLARS:
        protected = rx.sub(repl, protected)

    # Protect existing $...$ / $$...$$ regions so we don't re-wrap inside them
    regions = []
    def _region_replacer(m):
        regions.append(m.group(0))
        return f"@@MATHREGION{len(regions)-1}@@"
    protected = _DOLLAR_REGION_RE.sub(_region_replacer, protected)

    # Wrap inline tokens
    for pat in _INLINE_LATEX_PATTERNS:
        rx = re.compile(rf"(?<!\$)({pat})(?!\$)")
        protected = rx.sub(r"$\1$", protected)

    # Restore regions
    for i, content in enumerate(regions):
        protected = protected.replace(f"@@MATHREGION{i}@@", content)
    for i, content in enumerate(code_blocks):
        protected = protected.replace(f"@@CODEBLOCK{i}@@", content)

    return protected

def render_md_with_math(md: str):
    if not md:
        st.markdown(md)
        return
    text = _wrap_inline_tokens(md) if st.session_state.get("auto_wrap_math", True) else md
    st.markdown(text)

# ------------------------------
# Tools (implementations)
# ------------------------------
def make_retrieve_tool(store: RAGStore, get_selected_ids: Callable[[], List[str]]) -> Tuple[StructuredTool, Callable[..., str]]:
    """
    Retrieval tool → returns a readable CONTEXT block with [S#] tags.
    Also fills session_state.last_sources_retrieval for the UI.
    """
    def _retrieve(query: str, k: int = 6) -> str:
        retriever = store.get_retriever(selected_doc_ids=get_selected_ids(), k=k)
        docs = retriever.get_relevant_documents(query)
        context_text, numbered_sources = format_docs_for_context(docs)
        st.session_state.last_sources_retrieval = numbered_sources
        lines = ["CONTEXT BEGIN"]
        lines.append(context_text if context_text.strip() else "(no matching snippets)")
        lines.append("CONTEXT END")
        if numbered_sources:
            lines.append("CITATIONS:")
            for s in numbered_sources:
                lines.append(f"- [{s['sid']}] {s['name']} (p.{s['page']}) doc_id={s['doc_id']} score={s['score']:.3f}")
        return "\n".join(lines)

    tool = StructuredTool.from_function(
        name="retrieve",
        description=("Retrieve top-k relevant snippets from the user's documents. "
                     "Use this to ground answers. Returns a readable 'CONTEXT' section with [S#] tags."),
        func=_retrieve,
    )
    return tool, _retrieve


def make_web_search_tool(enabled: bool) -> Tuple[Optional[StructuredTool], Optional[Callable[..., str]]]:
    """
    Internet search tool → Tavily (if key present) else DuckDuckGo.
    Fills session_state.last_sources_web (list of {title,url,snippet,provider}).
    """
    if not enabled:
        return None, None

    def _search(query: str, k: int = 5) -> str:
        items: List[Dict[str, str]] = []
        provider = "tavily"
        try:
            tavily = TavilySearchResults(max_results=k)
            results = tavily.invoke({"query": query})
            for r in results:
                items.append({
                    "title": (r.get("title") or r.get("url") or "").strip(),
                    "url": r.get("url", "").strip(),
                    "snippet": (r.get("content") or "")[:400].strip(),
                    "provider": "tavily",
                })
        except Exception:
            provider = "duckduckgo"
            ddg = DuckDuckGoSearchRun()
            text = ddg.invoke(query)
            items.append({
                "title": "DuckDuckGo Results",
                "url": "",
                "snippet": (text[:800] if isinstance(text, str) else str(text)[:800]).strip(),
                "provider": "duckduckgo",
            })

        st.session_state.last_sources_web = items

        if not items:
            return "WEB RESULTS: (none)"
        lines = ["WEB RESULTS:"]
        for it in items[:k]:
            title = it["title"] or "(untitled)"
            url = f" {it['url']}" if it["url"] else ""
            lines.append(f"- {title}{url}\n  {it['snippet']}")
        lines.append(f"(provider: {provider})")
        return "\n".join(lines)

    tool = StructuredTool.from_function(
        name="web_search",
        description="Search the public internet for recent/background information. Returns a short textual digest.",
        func=_search,
    )
    return tool, _search


# ------------------------------
# Native LangChain Agents
# ------------------------------
def build_tool_calling_agent(llm, tools: List[StructuredTool], system_prompt: str) -> AgentExecutor:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=MAX_AGENT_STEPS,
        handle_parsing_errors=True,
        verbose=False,
        return_intermediate_steps=True,  # capture tool logs
    )


def build_react_agent(llm, tools: List[StructuredTool], system_prompt: str) -> AgentExecutor:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt + " Use tools via ReAct when helpful."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )
    agent = create_react_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=MAX_AGENT_STEPS,
        handle_parsing_errors=True,
        verbose=False,
        return_intermediate_steps=True,  # capture tool logs
    )


# ------------------------------
# Sidebar (Docs, Settings)
# ------------------------------
def sidebar(store: RAGStore):
    with st.sidebar:
        st.header("📁 Documents")

        uploaded = st.file_uploader("Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
        if uploaded:
            with st.status("Indexing…", expanded=True):
                for uf in uploaded:
                    doc_id, meta = store.index_streamlit_upload(uf)
                    st.write(f"Indexed: {meta['name']}  ({doc_id})")

        docs: List[DocMeta] = store.list_documents()
        label2id = {f"{d['name']}  •  {d['doc_id']}": d["doc_id"] for d in docs}
        selection = st.multiselect(
            "Restrict retrieval to selected docs (leave empty = all docs):",
            options=list(label2id.keys()),
            default=[k for k in label2id if label2id[k] in st.session_state.selected_doc_ids],
        )
        st.session_state.selected_doc_ids = [label2id[k] for k in selection]

        if docs:
            del_choice = st.selectbox("Delete a document", ["—"] + list(label2id.keys()))
            if st.button("🗑️ Delete", use_container_width=True) and del_choice != "—":
                store.delete_document(label2id[del_choice])
                st.rerun()

        # # Delete
        # options = ["—"] + list(by_label.keys())   # the list of names + "—"
        # if docs:
        #     # del_choice = st.selectbox("Delete a document", ["—"] + [d["doc_id"] for d in docs])
        #     del_choice = st.selectbox("Delete a document", options)
        #     if st.button("🗑️ Delete", use_container_width=True) and del_choice != "—":
        #         store.delete_document(by_label[del_choice])
        #         st.rerun()

        st.divider()
        st.header("🧠 Agent Mode")
        st.session_state.agent_mode = st.radio(
            "Choose:",
            ["Tool-Calling", "ReAct"],
            help="Tool-Calling = structured tool calls (best with OpenAI). ReAct = provider-agnostic.",
        )

        st.header("🌐 Internet Search")
        st.session_state.web_enabled = st.checkbox("Enable web_search tool", value=False)

        st.header("⚙️ Model Settings")
        st.session_state.system_prompt = st.text_area("System Prompt", value=st.session_state.system_prompt, height=120)
        st.session_state.model_name = st.text_input("Model Name", value=st.session_state.model_name)
        st.session_state.temperature = st.slider("Temperature", 0.0, 1.0, float(st.session_state.temperature), 0.05)
        st.session_state.max_tokens = st.number_input("Max Tokens", 64, 8192, int(st.session_state.max_tokens), 64)

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🧹 Clear chat", use_container_width=True):
                clear_history()
                st.rerun()
        with c2:
            # Export full transcript with sources + logs
            st.download_button(
                "⬇️ Export transcript (.json)",
                data=json.dumps(st.session_state.turns, ensure_ascii=False, indent=2),
                file_name="chat_transcript_with_sources_and_logs.json",
                mime="application/json",
                use_container_width=True,
            )


# ------------------------------
# Rendering helpers
# ------------------------------
def render_transcript():
    """Draw the entire transcript including persistent sources + logs."""
    for turn in st.session_state.turns:
        with st.chat_message("user" if turn["role"] == "user" else "assistant"):
            # st.markdown(turn["content"])
            render_md_with_math(turn["content"])

            if turn["role"] == "assistant":
                has_ret = bool(turn.get("sources_retrieval"))
                has_web = bool(turn.get("sources_web"))
                if has_ret or has_web:
                    with st.expander("Sources used"):
                        if has_ret:
                            st.markdown("**Document snippets**")
                            for s in turn["sources_retrieval"]:
                                st.markdown(
                                    f"- **[{s['sid']}]** {s['name']} (p. {s['page']}) — `doc_id={s['doc_id']}` • score={s['score']:.3f}"
                                )
                        if has_web:
                            st.markdown("**Web results**")
                            for idx, w in enumerate(turn["sources_web"], start=1):
                                title = w.get("title") or "(untitled)"
                                url = w.get("url", "")
                                snippet = w.get("snippet", "")
                                provider = w.get("provider", "")
                                st.markdown(f"- **[W{idx}]** {title}  {url}\n  {snippet}\n  _provider: {provider}_")

                logs = turn.get("tools_log") or []
                if logs:
                    with st.expander("Tool log"):
                        st.json(logs)


# ------------------------------
# Main UI
# ------------------------------
def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🕸️", layout="wide")
    st.title(APP_TITLE)
    st.caption("Retriever & Web Search as tools • Native LangChain Agents • Persistent sources + logs • Select docs or search all")

    init_session_state()
    store = RAGStore()
    sidebar(store)

    # 1) Render existing transcript first
    render_transcript()

    # 2) Capture new input
    question = st.chat_input("Ask a question…")
    if not question:
        # Small hint for OpenAI keys with gpt-*
        if st.session_state.model_name.startswith(("gpt-", "o")):
            if "OPENAI_API_KEY" not in st.secrets and not st.session_state.get("_openai_env_hint", False):
                st.info("Set OPENAI_API_KEY in env or `.streamlit/secrets.toml` for OpenAI models.", icon="🔑")
                st.session_state["_openai_env_hint"] = True
        return

    # 3) Show the new user message immediately
    add_user_turn(question)
    with st.chat_message("user"):
        st.markdown(question)

    # 4) Create an inline assistant placeholder (no global/top spinner)
    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown("⌛ *Thinking…*")

        # Build LLM + tools + agent
        llm = init_chat_model(
            model=st.session_state.model_name,
            model_provider="openai",
            temperature=float(st.session_state.temperature),# if st.session_state.model_name.startswith(("gpt-",)) else 1,
            max_tokens=int(st.session_state.max_tokens),
            streaming=False,
        )
        get_selected_ids = lambda: st.session_state.selected_doc_ids
        retrieve_tool, _ = make_retrieve_tool(store, get_selected_ids)
        web_tool, _ = make_web_search_tool(st.session_state.web_enabled)
        tools: List[StructuredTool] = [retrieve_tool] + ([web_tool] if web_tool else [])
        agent_exec = (
            build_tool_calling_agent(llm, tools, st.session_state.system_prompt)
            if st.session_state.agent_mode == "Tool-Calling"
            else build_react_agent(llm, tools, st.session_state.system_prompt)
        )

        # Run agent using lc_history EXCLUDING the just-added user message (passed via input)
        result = agent_exec.invoke(
            {
                "input": question,
                "chat_history": st.session_state.lc_history[:-1],
            }
        )
        final = result.get("output", "") if isinstance(result, dict) else str(result)

        # Collect tool logs
        tools_log: List[Dict[str, Any]] = []
        try:
            steps = result.get("intermediate_steps", [])
            for step in steps:
                action, observation = step  # (AgentAction, str|Any)
                tools_log.append(
                    {
                        "tool": getattr(action, "tool", ""),
                        "tool_input": getattr(action, "tool_input", ""),
                        "log": getattr(action, "log", ""),
                        "observation": (observation if isinstance(observation, str) else str(observation))[:2000],
                    }
                )
        except Exception:
            pass

        # Replace placeholder with final text
        # thinking.markdown(final)

        thinking.empty()
        render_md_with_math(final)

        # 5) Persist assistant turn (sources + logs)
        add_assistant_turn(final, tools_log=tools_log)

    # 6) (Optional) You can force a light rerun to redraw transcript with the persisted turn
    # st.rerun()


if __name__ == "__main__":
    main()
