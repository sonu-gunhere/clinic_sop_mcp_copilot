import streamlit as st
import requests
import os

MCP_URL = os.environ.get("MCP_URL", "http://127.0.0.1:8000")


def call_tool_search(query, k=5):
    r = requests.post(f"{MCP_URL}/tool/sop.search",
                      json={"query": query, "k": k})
    return r.json()


def call_tool_read(section_id):
    r = requests.post(f"{MCP_URL}/tool/sop.read",
                      json={"section_id": section_id})
    return r.json()


def call_tool_web(query, k=3):
    r = requests.post(f"{MCP_URL}/tool/web.search",
                      json={"query": query, "k": k})
    return r.json()


def call_tool_cite_validate(text, citations):
    r = requests.post(f"{MCP_URL}/tool/cite.validate",
                      json={"text": text, "citations": citations})
    return r.json()


st.set_page_config(page_title="MCP SOP Copilot", page_icon="📑", layout="wide")
st.title("📑 MCP SOP Copilot")
st.write("Ask questions about SOPs and get answers with citations.")

query = st.text_input(
    "Enter your query:", placeholder="e.g. How to prep patient for MRI with contrast?")

if st.button("Search") and query:
    with st.spinner("Retrieving answer..."):
        search = call_tool_search(query, k=5)
        results = search.get("results", [])
        st.subheader("🔎 Search Results")
        for r in results:
            st.markdown(f"**{r['section_id']}**: {r['excerpt']}")

        top_sections = [r["section_id"] for r in results][:2]
        texts = []
        for sid in top_sections:
            res = call_tool_read(sid)
            texts.append((sid, res.get("text", "")))

        web = call_tool_web(query)
        web_results = web.get("results", [])

        answer = "### 📝 Answer\n"
        for sid, txt in texts:
            answer += f"\n**From {sid}:**\n{txt[:500]}...\n"
        if web_results:
            answer += "\n**Web references:**\n"
            for w in web_results:
                answer += f"- {w.get('title')} ({w.get('url')})\n"

        st.subheader("📝 Synthesized Answer")
        st.markdown(answer)

        citations = top_sections + [w.get("url") for w in web_results]
        validation = call_tool_cite_validate(answer, citations)
        st.subheader("✅ Citation Validation")
        st.json(validation)
