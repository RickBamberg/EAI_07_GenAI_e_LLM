"""
app.py — Gerador de Resumos (Streamlit)
========================================
Interface web do Gerador de Resumos do projetão ESPECIALISTA_EM_IA.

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
from gerador_lib import resumir, extrair_texto, TECNICAS


# ── Configuração da página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gerador de Resumos — Projetão",
    page_icon="📝",
    layout="wide",
)

st.title("📝 Gerador de Resumos")
st.caption("Resuma textos com diferentes níveis e técnicas de prompt engineering.")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configurações")

    nivel = st.selectbox(
        "Nível do resumo",
        options=["curto", "medio", "longo"],
        format_func=lambda x: {"curto": "Curto (1 parágrafo)",
                               "medio": "Médio (3 parágrafos)",
                               "longo": "Longo (~1 página)"}[x],
    )

    tecnica = st.selectbox(
        "Técnica de prompt",
        options=["auto"] + list(TECNICAS.keys()),
        format_func=lambda x: "Automática (por nível)" if x == "auto" else x,
    )

    st.divider()
    st.caption(
        "**Técnica automática**:\n"
        "- Curto → zero-shot\n"
        "- Médio → few-shot\n"
        "- Longo → CoT"
    )


# ── Área principal: input ─────────────────────────────────────────────────────
st.subheader("📄 Texto de entrada")

tab_colar, tab_upload = st.tabs(["Colar texto", "Upload de arquivo"])

texto = None

with tab_colar:
    texto_colado = st.text_area(
        "Cole o texto aqui",
        height=300,
        placeholder="Cole um texto longo para resumir...",
    )
    if texto_colado:
        texto = texto_colado

with tab_upload:
    arquivo = st.file_uploader(
        "Ou envie um arquivo (.txt ou .pdf)",
        type=["txt", "pdf"],
    )
    if arquivo:
        # Salva temporariamente
        temp_path = Path("/tmp") / arquivo.name if sys.platform != "win32" else Path(".") / arquivo.name
        temp_path.write_bytes(arquivo.getbuffer())
        try:
            texto = extrair_texto(temp_path)
            st.success(f"Arquivo extraído: {len(texto)} caracteres")
        except Exception as e:
            st.error(f"Erro ao extrair: {e}")
        finally:
            temp_path.unlink(missing_ok=True)


# ── Botão de resumir ──────────────────────────────────────────────────────────
if texto:
    st.divider()
    col1, col2 = st.columns([1, 3])
    with col1:
        botao_resumir = st.button("🚀 Resumir", type="primary", use_container_width=True)
    with col2:
        comparar = st.checkbox("Comparar as 3 técnicas")

    if botao_resumir:
        if comparar:
            st.subheader("🔬 Comparação das 3 técnicas")
            resultados = []
            for nome_tec in TECNICAS.keys():
                with st.spinner(f"Rodando {nome_tec}..."):
                    r = resumir(texto, nivel=nivel, tecnica=nome_tec)
                resultados.append(r)

            # Tabela comparativa
            import pandas as pd
            df = pd.DataFrame([
                {"técnica": r["tecnica"], "tempo": f"{r['tempo_s']}s", "tamanho": f"{r['tamanho']} chars"}
                for r in resultados
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Abas com os resumos
            tabs = st.tabs([r["tecnica"] for r in resultados])
            for tab, r in zip(tabs, resultados):
                with tab:
                    st.markdown(r["resumo"])
                    st.caption(f"⏱️ {r['tempo_s']}s | {r['tamanho']} chars")

        else:
            with st.spinner(f"Resumindo com {tecnica}..."):
                resultado = resumir(texto, nivel=nivel, tecnica=tecnica)

            st.subheader(f"📝 Resumo ({resultado['tecnica']}, nível {nivel})")
            st.markdown(resultado["resumo"])
            st.caption(f"⏱️ {resultado['tempo_s']}s | {resultado['tamanho']} chars")

else:
    st.info("Cole um texto ou envie um arquivo para começar.")
    