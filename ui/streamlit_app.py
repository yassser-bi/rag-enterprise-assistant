"""Interface de démonstration : chat avec les documents via l'API FastAPI."""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
HEADERS = {"X-API-Key": os.getenv("API_KEY", "")} if os.getenv("API_KEY") else {}

st.set_page_config(page_title="RAG Enterprise Assistant", page_icon="📚")
st.title("📚 RAG Enterprise Assistant")

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Ajouter un document", type=["pdf", "txt", "md"])
    if uploaded and st.button("Indexer"):
        r = requests.post(
            f"{API_URL}/ingest", files={"file": (uploaded.name, uploaded.getvalue())}, headers=HEADERS, timeout=300
        )
        st.success(r.json()) if r.ok else st.error(r.text)
    try:
        st.json(requests.get(f"{API_URL}/health", timeout=5).json())
    except requests.RequestException:
        st.warning("API injoignable")
    top_k = st.slider("Nombre d'extraits (top-k)", 1, 10, 4)

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    st.chat_message(role).markdown(content)

if question := st.chat_input("Pose une question sur tes documents…"):
    st.chat_message("user").markdown(question)
    r = requests.post(f"{API_URL}/ask", json={"question": question, "top_k": top_k}, headers=HEADERS, timeout=120)
    if r.ok:
        data = r.json()
        answer = data["answer"]
        with st.chat_message("assistant"):
            st.markdown(answer)
            with st.expander(f"Sources ({len(data['sources'])}) – {data['latency_ms']:.0f} ms"):
                for s in data["sources"]:
                    st.markdown(f"**[{s['index']}] {s['source']}** (p. {s['page']}, score {s['score']})")
                    st.caption(s["excerpt"])
        st.session_state.history += [("user", question), ("assistant", answer)]
    else:
        st.error(r.text)
