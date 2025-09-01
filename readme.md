# 📚 Agentic RAG — Native LangChain (Persistent Sources + Logs)

![Chat grounded in docs](assets/imgs/chat_with_doc.png)

Production-ready **agentic RAG** app built with **Streamlit + LangChain**.  
Highlights:
- **Retriever as a tool** + optional **Internet Search** tool (Tavily → DuckDuckGo fallback)
- **Two agent modes**: Tool-Calling (OpenAI-style) and ReAct (provider-agnostic)
- **Persistent “Sources used”** per reply (documents **and** web)
- **Per-turn Tool Logs** (inputs + observations) with **one-click export**
- **Safe LaTeX auto-wrap** + Markdown math → clean equations

---

## ✨ Features

- Upload **PDF/TXT/MD**; chunks embedded into **Chroma** (persisted to `./chroma`)
- **Select specific docs** to constrain retrieval, or search all when none selected
- **Web search toggle** in sidebar (Tavily if `TAVILY_API_KEY`, otherwise DuckDuckGo)
- **Agent choice**:  
  - **Tool-Calling** → `create_tool_calling_agent` (best with OpenAI tool-calling models)  
  - **ReAct** → `create_react_agent` (works with any provider via `init_chat_model`)
- **Math rendering**: model instructed to use `$...$`/`$$...$$`; plus **Auto-wrap common LaTeX tokens** to avoid parse errors
- **Export transcript** with content, sources, and logs as JSON

---

## 🗂️ Project Structure

```

.
├── app.py
├── assets
│   ├── convs
│   │   ├── chat_transcript_with_sources_and_logs-2.json
│   │   └── chat_transcript_with_sources_and_logs.json
│   └── imgs
│       ├── chat_with_doc.png
│       ├── indexed_doc.png
│       ├── latex_rendering.png
│       ├── no_source_websearch_on.png
│       └── no_source_webserch_off_with_logs.png
├── chroma
│   └── chroma.sqlite3
├── data
│   └── registry.json
├── LICENSE
├── rag_store.py
└── requirements.txt

````

---

## 🚀 Quickstart

### 1) Install

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
# .venv\Scripts\activate
pip install -r requirements.txt
````

### 2) Configure keys

This app uses:

* **LLM** via `init_chat_model` (e.g., `gpt-4o-mini`)
* **OpenAI Embeddings** (`text-embedding-3-small`)
* **Tavily** (optional) for web search

**Env vars**

```bash
export OPENAI_API_KEY="sk-..."     # required for gpt-* and embeddings
export TAVILY_API_KEY="tvly-..."   # optional; falls back to DuckDuckGo if absent
```

**or** `.streamlit/secrets.toml`

```toml
OPENAI_API_KEY = "sk-..."
TAVILY_API_KEY = "tvly-..."   # optional
```

### 3) Run

```bash
streamlit run app.py
```

---

## 🧭 Using the App

1. **Upload documents** (PDF/TXT/MD). They’re chunked and embedded into Chroma.
   ![Doc indexed](assets/imgs/indexed_doc.png)

2. **Select documents** in the sidebar to restrict retrieval. Leave empty to search all.

3. Toggle **Internet Search**:

   * **Off** → answers grounded only in your docs; if nothing relevant: *“I don't know.”*
     ![No source; web off (with logs)](assets/imgs/no_source_webserch_off_with_logs.png)
   * **On** → agent may combine retriever + web; web sources appear under “Sources used”.
     ![No local source; web on](assets/imgs/no_source_websearch_on.png)

4. **Agent Mode**:

   * **Tool-Calling** for OpenAI tool-calling capable models.
   * **ReAct** for any provider supported by `init_chat_model`.

5. **Math** renders cleanly. Keep formulas in `$...$` or `$$...$$`.
   Auto-wrap helps inline tokens like `\sigma`, `\mathcal{N}(v)`, `\frac{…}{…}`.
   ![LaTeX rendering](assets/imgs/latex_rendering.png)

6. **Sources & Logs** are persisted per assistant reply:

   * **Sources used** → document snippets `[S#]` and web items `[W#]`
   * **Tool log** → tool name, inputs, and observation for each step

7. **Export transcript** (JSON) with content + sources + logs (see `assets/convs/` for examples).

---

## ⚙️ Sidebar Settings

* **Agent Mode**: Tool-Calling / ReAct
* **Internet Search**: enable/disable `web_search` tool
* **Math Rendering**: *Auto-wrap common LaTeX tokens* (toggle)
* **Model Settings**: System Prompt, Model Name, Temperature, Max Tokens
* **Clear chat**: resets transcript & history
* **Export transcript**: downloads full conversation with metadata

---

## 🔧 Configuration & Customization

* `app.py`

  * `DEFAULT_MODEL`, `MAX_AGENT_STEPS`, system prompt text
  * Swap model names supported by `init_chat_model`
* `rag_store.py`

  * **Chunking**: `CHUNK_SIZE`, `CHUNK_OVERLAP`
  * **Embeddings**: replace `OpenAIEmbeddings` in `openai_embeddings()`
  * **Vector store**: swap Chroma for any LangChain vector store
* **Math**: Toggle *Auto-wrap* in sidebar. Leave it **on** for mixed prose/math answers.

---

## 🧪 Troubleshooting

* **“I don't know.”** → no sufficient grounding found. Enable Web Search or broaden document selection.
* **No output** → check API keys, model name, and Max Tokens.
* **Math parse errors** → keep formulas inside `$...$`/`$$...$$` or enable auto-wrap (default on).
* **Reset index** → stop the app, delete the `./chroma` folder to rebuild from scratch.

---

## 📦 Requirements

```
streamlit                 ==1.49.1
langchain                 ==0.3.27
langchain-core            ==0.3.75
langchain-openai          ==0.3.32
langchain-chroma          ==0.2.5
langchain-community       ==0.3.29
pypdf                     ==6.0.0
duckduckgo-search         ==8.1.1
langchain-tavily          ==0.2.11
```

---

## 📝 License

MIT — see `LICENSE`.

---

## 🙌 Screenshots

* Chat grounded in docs — `assets/imgs/chat_with_doc.png`
* Indexed document — `assets/imgs/indexed_doc.png`
* LaTeX rendering — `assets/imgs/latex_rendering.png`
* No source, Web OFF (with logs) — `assets/imgs/no_source_webserch_off_with_logs.png`
* No local source, Web ON — `assets/imgs/no_source_websearch_on.png`