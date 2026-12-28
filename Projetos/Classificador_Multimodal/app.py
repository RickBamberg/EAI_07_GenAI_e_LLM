"""
app.py — Classificador Multimodal (Streamlit)
==============================================
Interface web do Classificador Multimodal do projetão ESPECIALISTA_EM_IA.

3 modos:
1. Classificar (zero-shot com CLIP)
2. Buscar por texto (CLIP)
3. Descrever (BLIP)

Executar:
    streamlit run app.py
"""

import sys
from pathlib import Path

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
from PIL import Image
from classificador_lib import (
    ClassificadorMultimodal,
    CATEGORIAS_DEFAULT,
    IMAGENS_BUSCA_DEFAULT,
)


# ── Configuração da página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Classificador Multimodal — Projetão",
    page_icon="🖼️",
    layout="wide",
)

st.title("🖼️ Classificador Multimodal")
st.caption("Classifique, busque ou descreva imagens usando CLIP e BLIP.")


# ── Session state ─────────────────────────────────────────────────────────────
if 'clf' not in st.session_state:
    st.session_state.clf = ClassificadorMultimodal()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configurações")

    categorias_input = st.text_area(
        "Categorias (uma por linha)",
        value="\n".join(CATEGORIAS_DEFAULT),
        height=150,
    )
    categorias = [c.strip() for c in categorias_input.split("\n") if c.strip()]

    st.divider()
    st.caption(
        "**Dica**: CLIP base é inglês-cêntrico. "
        "Para melhores resultados, use categorias em inglês. "
        "Para português, use termos simples (ex: 'um cachorro')."
    )


# ── Upload de imagem ──────────────────────────────────────────────────────────
st.subheader("📤 Imagem")
arquivo = st.file_uploader("Envie uma imagem", type=["jpg", "jpeg", "png"])

if arquivo:
    imagem = Image.open(arquivo).convert("RGB")
    st.image(imagem, caption="Imagem enviada", width=400)

    # ── 3 abas ──────────────────────────────────────────────────────────────
    tab_classificar, tab_buscar, tab_descrever = st.tabs(
        ["🏷️ Classificar", "🔍 Buscar similares", "📝 Descrever"]
    )

    # ── Aba 1: Classificar ──────────────────────────────────────────────────
    with tab_classificar:
        st.markdown("### Classificação (zero-shot)")
        st.caption(f"Categorias: {len(categorias)}")

        if st.button("Classificar", type="primary"):
            with st.spinner("Classificando..."):
                resultado = st.session_state.clf.classificar(imagem, categorias)

            for cat, prob in sorted(resultado.items(), key=lambda x: x[1], reverse=True):
                st.progress(prob, text=f"{cat}: {prob:.1%}")

    # ── Aba 2: Buscar similares ─────────────────────────────────────────────
    with tab_buscar:
        st.markdown("### Busca por similaridade")
        st.caption("Encontra imagens similares na base indexada.")

        if st.button("Buscar similares", type="primary"):
            with st.spinner("Buscando..."):
                # Garante que o índice está criado
                if st.session_state.clf._embeddings_idx is None:
                    st.session_state.clf.indexar_imagens()

                # Busca usando a imagem como query
                emb = st.session_state.clf.embedding_imagem(imagem)
                import numpy as np
                from classificador_lib import normalizar

                emb_norm = normalizar(emb)
                scores = [
                    np.dot(emb_norm, e)
                    for e in st.session_state.clf._embeddings_idx
                ]
                top_idx = np.argsort(scores)[::-1][:3]

            cols = st.columns(3)
            for col, i in zip(cols, top_idx):
                with col:
                    st.image(
                        st.session_state.clf._imagens_idx[i],
                        caption=f"Similar: {scores[i]:.3f}",
                    )

    # ── Aba 3: Descrever ────────────────────────────────────────────────────
    with tab_descrever:
        st.markdown("### Descrição (BLIP)")

        if st.button("Descrever", type="primary"):
            with st.spinner("Descrevendo..."):
                descricao = st.session_state.clf.descrever(imagem)

            st.success(descricao)

else:
    st.info("Envie uma imagem para começar.")
    