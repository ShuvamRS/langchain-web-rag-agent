# LangChain Web RAG Agent

This project is a LangChain app that routes user questions to the best answer path.

The app supports four paths:

1. **Direct Answer** — answers simple or stable questions directly.
2. **WebSearch** — searches the web for current or recent information.
3. **WebSummary** — summarizes information from web search results.
4. **Website Query** — answers questions from an indexed website using RAG.

## Architecture

![Architecture](assets/architecture.png)

For the Website Query path, the app loads a website page, splits it into chunks, creates embeddings, stores them in Chroma, retrieves relevant chunks, and sends that context to the LLM.

## Tech Stack

- Python
- LangChain
- OpenAI
- Tavily Search
- Chroma
- Gradio

## Setup

```bash
git clone https://github.com/ShuvamRS/langchain-web-rag-agent.git
cd langchain-web-rag-agent

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
```

Add your keys to `.env`:

```text
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
USER_AGENT=langchain-web-rag-agent/1.0
```

## Option 1: Test with the Gradio App

Run the app:

```bash
python -m app.web_rag_ui
```

Then open the local Gradio URL shown in the terminal.

In the app:

1. Go to the **Website Ingestion** tab.
2. Paste a website URL.
3. Click **Ingest Website**.
4. Go to the **Ask Agent** tab.
5. Ask a question.

For questions that should use the indexed website, mention the indexed website in the question so the router selects the Website Query path.

## Option 2: Test with the Notebook

Open:

```text
web_rag_agent_demo.ipynb
```

Run the notebook cells from top to bottom. The notebook demonstrates:

- website ingestion
- direct answer
- web search
- web summary
- website query
- memory follow-up

## Main Files

```text
agent/web_rag_coordinator.py     # Main coordinator
decision/router.py               # Route selection
app/web_rag_ui.py                # Gradio app
data/ingest.py                   # Website ingestion
data/vector_store.py             # Chroma vector database
website_query/website_query.py   # Website RAG path
web/web_search.py                # Web search path
web/web_summary.py               # Web summary path
llm_only/direct_answer.py        # Direct answer path
agent/memory.py                  # Session memory
```
