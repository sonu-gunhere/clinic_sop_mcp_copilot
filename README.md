# MCP Clinic SOP Copilot

## Quickstart

1. Create and activate a virtual environment:
```bash
   git clone <your-repo-url> mcp-copilot
   python -m venv venv
   source venv/bin/activate    # macOS/Linux
   venv\Scripts\activate       # Windows
   pip install -r requirements.txt
```

2. ## Build indexes (KG + RAG)
 ```bash
    python .\indexes/indexer.py
```
3. ## Start MCP server

```bash
uvicorn mcp_server:app --reload --port 8000
```

4. ## Use the CLI client(optional)
```bash
python client/cli.py -q "How to prep patient for MRI with contrast?"
```

5. ## Use the Web UI
```bash
streamlit run ui/app.py
```

6. ## Run Evaluator
```bash
python eval/evaluator.py
```

