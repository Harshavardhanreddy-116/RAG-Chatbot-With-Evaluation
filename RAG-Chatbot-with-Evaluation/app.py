"""Streamlit chat interface.  Run:  streamlit run app.py   (needs GEMINI_API_KEY in .env)"""
import os

import streamlit as st

from rag import RAGBot

st.set_page_config(page_title="CartKart Support Bot", page_icon="💬")
st.title("CartKart Support Bot")
st.caption("Answers only from the (fictional) CartKart help centre, with the sections it used.")

mode = st.sidebar.selectbox("Retrieval", ["hybrid", "bm25", "embeddings"], index=0)
k = st.sidebar.slider("Sections to retrieve", 1, 5, 3)


@st.cache_resource
def get_bot(mode: str, k: int) -> RAGBot:
    return RAGBot(mode=mode, k=k)


if not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
    st.stop()

bot = get_bot(mode, k)
if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if question := st.chat_input("Ask about returns, refunds, delivery, payments…"):
    st.chat_message("user").write(question)
    with st.spinner("Searching the help centre…"):
        out = bot.ask(question)
    with st.chat_message("assistant"):
        st.write(out["answer"])
        st.caption("Retrieved sections: " + ", ".join(out["retrieved"]))
    st.session_state.history += [("user", question), ("assistant", out["answer"])]
