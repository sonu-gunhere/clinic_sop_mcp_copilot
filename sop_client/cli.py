# import requests
# import os
# import json
# import time

# MCP_URL = os.environ.get("MCP_URL", "http://127.0.0.1:8000")


# def call_tool_search(q, k=5):
#     r = requests.post(MCP_URL + "/tool/sop.search", json={"query": q, "k": k})
#     return r.json()


# def call_tool_read(section_id):
#     r = requests.post(MCP_URL + "/tool/sop.read",
#                       json={"section_id": section_id})
#     return r.json()


# def call_tool_web(q, k=5):
#     r = requests.post(MCP_URL + "/tool/web.search", json={"query": q, "k": k})
#     return r.json()


# def call_tool_cite_validate(text, citations):
#     r = requests.post(MCP_URL + "/tool/cite.validate",
#                       json={"text": text, "citations": citations})
#     return r.json()

# # A very small 'LLM' wrapper: use OpenAI if key configured, else template response


# def llm_generate(system_prompt, user_prompt):
#     OPENAI_KEY = os.environ.get("OPENAI_API_KEY")
#     if OPENAI_KEY:
#         import openai
#         openai.api_key = OPENAI_KEY
#         resp = openai.ChatCompletion.create(
#             model="gpt-4o-mini",  # replace if necessary
#             messages=[
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": user_prompt}
#             ],
#             max_tokens=600
#         )
#         return resp["choices"][0]["message"]["content"]
#     else:
#         # fallback: simple template using retrieved sections
#         return "SYNTHESIZED ANSWER (no remote LLM configured):\n\n" + user_prompt


# def respond_to_query(query):
#     # Force-tool-use system: always call sop.search first
#     search = call_tool_search(query, k=5)
#     results = search.get("results", [])
#     # Gather the top section_ids to read
#     top_sections = [r["section_id"] for r in results][:3]
#     texts = []
#     for s in top_sections:
#         r = call_tool_read(s)
#         texts.append((s, r.get("text", "")))
#     # Optionally call web
#     web = call_tool_web(query, k=3)
#     web_results = web.get("results", [])
#     # Build system prompt that includes retrieved context and force citations
#     system_prompt = "You are an SOP-compliant assistant. You MUST base answers on the provided SOP sections and cite them."
#     user_prompt = f"User query: {query}\n\nRetrieved SOP sections:\n"
#     citations = []
#     for sid, t in texts:
#         user_prompt += f"\n--- {sid} ---\n{t[:800]}\n"
#         citations.append(sid)
#     if web_results:
#         user_prompt += "\nWeb snippets:\n"
#         for w in web_results:
#             user_prompt += f"- {w.get('title')} ({w.get('url')}): {w.get('snippet')}\n"
#     # Ask LLM or template to produce an answer with inline citations (we ask it to reference SOP-IDs)
#     answer = llm_generate(system_prompt, user_prompt)
#     # Validate citations
#     validate = call_tool_cite_validate(
#         answer, citations + [w.get('url') for w in web_results])
#     return {"answer": answer, "validate": validate, "search": search, "web": web}


# if __name__ == "__main__":
#     import argparse
#     p = argparse.ArgumentParser()
#     p.add_argument("--query", "-q", required=True)
#     args = p.parse_args()
#     out = respond_to_query(args.query)
#     print("=== ANSWER ===\n")
#     print(out["answer"])
#     print("\n=== VALIDATION ===\n")
#     print(json.dumps(out["validate"], indent=2))
#     print("\n=== TOP SEARCH RESULTS ===\n")
#     for r in out["search"]["results"]:
#         print(r["section_id"], "-", r["excerpt"][:120])
import requests
import os
import json
from dotenv import load_dotenv

load_dotenv()


MCP_URL = os.environ.get("MCP_URL", "http://127.0.0.1:8000")

# -------------------------------
# Tool Call Helpers
# -------------------------------


def call_tool_search(q, k=5):
    r = requests.post(MCP_URL + "/tool/sop.search", json={"query": q, "k": k})
    return r.json()


def call_tool_read(section_id):
    r = requests.post(MCP_URL + "/tool/sop.read",
                      json={"section_id": section_id})
    return r.json()


def call_tool_web(q, k=5):
    r = requests.post(MCP_URL + "/tool/web.search", json={"query": q, "k": k})
    return r.json()


def call_tool_cite_validate(text, citations):
    r = requests.post(MCP_URL + "/tool/cite.validate",
                      json={"text": text, "citations": citations})
    return r.json()

# -------------------------------
# LLM Wrapper (Azure OpenAI / OpenAI / fallback)
# -------------------------------


def llm_generate(system_prompt, user_prompt):
    # Azure OpenAI config
    AZURE_KEY = os.environ.get("AZURE_OPENAI_API_KEY")
    AZURE_ENDPOINT = os.environ.get("AZURE_OPENAI_ENDPOINT")
    AZURE_DEPLOYMENT = os.environ.get("AZURE_OPENAI_MODEL_NAME")

    # OpenAI config
    OPENAI_KEY = os.environ.get("OPENAI_API_KEY")

    if AZURE_KEY and AZURE_ENDPOINT and AZURE_DEPLOYMENT:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            api_key=AZURE_KEY,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION",
                                  "2023-03-15-preview"),  # adjust if needed
            azure_endpoint=AZURE_ENDPOINT
        )
        resp = client.chat.completions.create(
            model=AZURE_DEPLOYMENT,  # deployment name
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=600
        )
        return resp.choices[0].message.content

    elif OPENAI_KEY:
        import openai
        openai.api_key = OPENAI_KEY
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",  # you can change model here
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=600
        )
        return resp["choices"][0]["message"]["content"]

    else:
        # fallback if no LLM configured
        return "SYNTHESIZED ANSWER (no LLM configured):\n\n" + user_prompt

# -------------------------------
# Main query flow
# -------------------------------


def respond_to_query(query):
    # Step 1: Force-tool-use (sop.search)
    search = call_tool_search(query, k=5)
    results = search.get("results", [])

    # Step 2: Read top results
    top_sections = [r["section_id"] for r in results][:3]
    texts = []
    for s in top_sections:
        r = call_tool_read(s)
        texts.append((s, r.get("text", "")))

    # Step 3: Optional web search
    web = call_tool_web(query, k=3)
    web_results = web.get("results", [])

    # Step 4: Build prompt for LLM
    system_prompt = (
        "You are an SOP-compliant assistant. "
        "Always answer using SOP content provided. "
        "Include inline citations using section IDs (e.g., SOP-001::PROCEDURE)."
    )

    user_prompt = f"User query: {query}\n\nRetrieved SOP sections:\n"
    citations = []
    for sid, t in texts:
        user_prompt += f"\n--- {sid} ---\n{t[:800]}\n"
        citations.append(sid)

    if web_results:
        user_prompt += "\nWeb snippets:\n"
        for w in web_results:
            user_prompt += f"- {w.get('title')} ({w.get('url')}): {w.get('snippet')}\n"

    # Step 5: Generate answer
    answer = llm_generate(system_prompt, user_prompt)

    # Step 6: Validate citations
    validate = call_tool_cite_validate(
        answer, citations + [w.get('url') for w in web_results])

    return {"answer": answer, "validate": validate, "search": search, "web": web}

# -------------------------------
# CLI Entry
# -------------------------------


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--query", "-q", required=True)
    args = p.parse_args()

    out = respond_to_query(args.query)

    print("=== ANSWER ===\n")
    print(out["answer"])

    print("\n=== VALIDATION ===\n")
    print(json.dumps(out["validate"], indent=2))

    print("\n=== TOP SEARCH RESULTS ===\n")
    for r in out["search"]["results"]:
        print(r["section_id"], "-", r["excerpt"][:120])
