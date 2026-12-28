"""
app.py — Chatbot RAG (Streamlit)
=================================
Interface web do Chatbot RAG do projetão ESPECIALISTA_EM_IA.

Executar:
    streamlit run app.py
"""

import sys
from pathlib import Path

# Bootstrap para encontrar `shared/`
_HERE = Path(__file__).resolve().parent
_p = _HERE
while _p != _p.parent and not (_p / 'shared').is_dir():
    _p = _p.parent
sys.path.insert(0, str(_p))

import shared.bootstrap as bs
bs.setup()

from dotenv import load_dotenv
load_dotenv(bs.get_project_root() / '.env')

import streamlit as st
from chatbot_lib import ChatbotRAG


# ── Configuração da página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chatbot RAG — Projetão",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Chatbot RAG — Projetão ESPECIALISTA_EM_IA")
st.caption("Pergunte sobre qualquer módulo do projeto. O chatbot busca nos AGENT_CONTEXT.md.")


# ── Session state ─────────────────────────────────────────────────────────────
if 'bot' not in st.session_state:
    st.session_state.bot = ChatbotRAG()
    st.session_state.bot.carregar_historico()

if 'historico_ui' not in st.session_state:
    st.session_state.historico_ui = []


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configurações")

    top_k = st.slider("Chunks por busca", min_value=3, max_value=10, value=5)
    st.session_state.bot.top_k = top_k

    filtro = st.selectbox(
        "Filtrar por módulo (opcional)",
        options=[None, "EAI_00_Install_Config", "EAI_01_Fundamentos_Matemática_para_IA",
                 "EAI_02_Machine_Learning", "EAI_03_Deep_Learning",
                 "EAI_04_NLP_Classico", "EAI_05_NLP_com_Transformers",
                 "EAI_06_Visao_Computacional", "EAI_07_GenAI_e_LLM",
                 "EAI_09_Agentes_e_MCP", "EAI_10_MLOps_LLMOps_AgentOps"],
        format_func=lambda x: "Todos" if x is None else x,
    )
    st.session_state.bot.filtro_modulo = filtro

    st.divider()

    if st.button("🧹 Limpar conversa", use_container_width=True):
        st.session_state.bot.limpar_historico()
        st.session_state.historico_ui = []
        st.rerun()

    st.divider()
    st.caption(f"Chunks no banco: {st.session_state.bot._get_collection().count()}")


# ── Área principal: chat ─────────────────────────────────────────────────────
for msg in st.session_state.historico_ui:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])


# ── Input ─────────────────────────────────────────────────────────────────────
if pergunta := st.chat_input("Pergunte sobre o projetão..."):
    # Adiciona pergunta
    st.session_state.historico_ui.append({'role': 'user', 'content': pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    # Resposta
    with st.chat_message("assistant"):
        with st.spinner("Buscando e gerando..."):
            resultado = st.session_state.bot.perguntar(pergunta)

        st.markdown(resultado['resposta'])

        # Fontes
        with st.expander(f"📚 Fontes ({len(resultado['fontes'])} chunks)"):
            for f in resultado['fontes']:
                st.markdown(
                    f"**[{f['score']:.3f}]** `{f['modulo']}` — {f['titulo']}"
                )

        st.caption(
            f"⏱️ {resultado['tempo_busca']}s busca + "
            f"{resultado['tempo_geracao']}s geração"
        )

    # Atualiza histórico
    st.session_state.historico_ui.append({'role': 'assistant', 'content': resultado['resposta']})
    st.session_state.bot.salvar_historico()
    