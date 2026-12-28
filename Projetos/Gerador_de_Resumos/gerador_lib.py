"""
gerador_lib.py
==============
Lógica do Gerador de Resumos do projetão ESPECIALISTA_EM_IA.

Extraído do notebook `notebook/gerador_resumos.ipynb` para ser reutilizado
pelo `app.py` (Streamlit) e por scripts.

Uso:
    from gerador_lib import resumir, extrair_texto
    
    texto = extrair_texto(Path("documento.pdf"))
    resultado = resumir(texto, nivel="medio", tecnica="auto")
    print(resultado['resumo'])
"""

import time
from pathlib import Path

from shared.llm_factory import chat


# ── Prompts por nível ─────────────────────────────────────────────────────────
PROMPTS_POR_NIVEL = {
    "curto": (
        "Resuma o texto abaixo em **1 parágrafo de até 100 palavras**. "
        "Foque na ideia central. Seja direto.\n\n"
        "Texto:\n{texto}\n\n"
        "Resumo:"
    ),
    "medio": (
        "Resuma o texto abaixo em **3 parágrafos de até 300 palavras no total**. "
        "Cubra: (1) a ideia principal, (2) os pontos-chave, (3) a conclusão. "
        "Seja claro e objetivo.\n\n"
        "Texto:\n{texto}\n\n"
        "Resumo:"
    ),
    "longo": (
        "Resuma o texto abaixo em **cerca de 800 palavras**. "
        "Cubra em detalhes: (1) contexto, (2) ideias principais, "
        "(3) exemplos, (4) implicações, (5) conclusão. "
        "Use uma estrutura clara com subtítulos.\n\n"
        "Texto:\n{texto}\n\n"
        "Resumo:"
    ),
}

# ── Técnica automática por nível ──────────────────────────────────────────────
TECNICA_POR_NIVEL = {
    "curto": "zero-shot",   # rápido, direto
    "medio": "few-shot",    # formato controlado
    "longo": "cot",         # raciocínio detalhado
}

SYSTEM_PROMPT = "Você é um especialista em resumir textos técnicos."


# ── Extração de texto ─────────────────────────────────────────────────────────
def extrair_texto_txt(caminho: Path) -> str:
    """Extrai texto de um arquivo .txt."""
    with open(caminho, 'r', encoding='utf-8') as f:
        return f.read()


def extrair_texto_pdf(caminho: Path) -> str:
    """Extrai texto de um arquivo .pdf."""
    import pdfplumber
    texto = []
    with pdfplumber.open(caminho) as pdf:
        for pagina in pdf.pages:
            t = pagina.extract_text()
            if t:
                texto.append(t)
    return '\n\n'.join(texto)


def extrair_texto(caminho: Path) -> str:
    """Extrai texto de um arquivo (.txt ou .pdf)."""
    caminho = Path(caminho)
    if caminho.suffix.lower() == '.txt':
        return extrair_texto_txt(caminho)
    elif caminho.suffix.lower() == '.pdf':
        return extrair_texto_pdf(caminho)
    else:
        raise ValueError(f"Formato não suportado: {caminho.suffix}")


# ── Técnicas de resumo ────────────────────────────────────────────────────────
FEW_SHOT_EXEMPLOS = """
Exemplo 1:
Texto: "O Sol é uma estrela que fornece energia à Terra. Sem ele, não haveria vida."
Resumo (curto): "O Sol é essencial para a vida na Terra, fornecendo energia."

Exemplo 2:
Texto: "A fotossíntese é o processo pelo qual plantas convertem luz solar em energia química."
Resumo (curto): "A fotossíntese converte luz solar em energia química nas plantas."

Agora resuma o texto abaixo seguindo o mesmo padrão.
"""


def resumir_zero_shot(texto: str, nivel: str = "medio") -> dict:
    """Resume com zero-shot (instrução direta)."""
    prompt = PROMPTS_POR_NIVEL[nivel].format(texto=texto)
    t0 = time.perf_counter()
    resposta = chat(prompt, system=SYSTEM_PROMPT, max_tokens=1500)
    t1 = time.perf_counter()
    return {
        "tecnica": "zero-shot",
        "nivel": nivel,
        "resumo": resposta,
        "tempo_s": round(t1 - t0, 2),
        "tamanho": len(resposta),
    }


def resumir_few_shot(texto: str, nivel: str = "medio") -> dict:
    """Resume com few-shot (exemplos antes)."""
    prompt = (
        f"{FEW_SHOT_EXEMPLOS}\n\n"
        f"Nível: {nivel}\n\n"
        f"Texto:\n{texto}\n\n"
        "Resumo:"
    )
    t0 = time.perf_counter()
    resposta = chat(prompt, system=SYSTEM_PROMPT, max_tokens=1500)
    t1 = time.perf_counter()
    return {
        "tecnica": "few-shot",
        "nivel": nivel,
        "resumo": resposta,
        "tempo_s": round(t1 - t0, 2),
        "tamanho": len(resposta),
    }


def resumir_cot(texto: str, nivel: str = "medio") -> dict:
    """Resume com Chain-of-Thought (passo a passo)."""
    prompt = (
        "Antes de resumir, pense passo a passo:\n"
        "1. Qual é a ideia principal do texto?\n"
        "2. Quais são os pontos-chave?\n"
        "3. Qual é a conclusão?\n\n"
        f"Depois, produza um resumo no nível '{nivel}'.\n\n"
        f"Texto:\n{texto}\n\n"
        "Análise passo a passo:\n"
    )
    t0 = time.perf_counter()
    resposta = chat(prompt, system=SYSTEM_PROMPT, max_tokens=2000)
    t1 = time.perf_counter()
    return {
        "tecnica": "cot",
        "nivel": nivel,
        "resumo": resposta,
        "tempo_s": round(t1 - t0, 2),
        "tamanho": len(resposta),
    }


# ── Dispatcher ────────────────────────────────────────────────────────────────
TECNICAS = {
    "zero-shot": resumir_zero_shot,
    "few-shot": resumir_few_shot,
    "cot": resumir_cot,
}


def resumir(texto: str, nivel: str = "medio", tecnica: str = "auto") -> dict:
    """
    Resume um texto.
    
    Args:
        texto: texto a resumir
        nivel: "curto" | "medio" | "longo"
        tecnica: "zero-shot" | "few-shot" | "cot" | "auto"
    
    Se tecnica == "auto", escolhe baseado no nível:
        curto → zero-shot
        medio → few-shot
        longo → cot
    """
    if nivel not in PROMPTS_POR_NIVEL:
        raise ValueError(f"Nível inválido: {nivel}. Use: {list(PROMPTS_POR_NIVEL.keys())}")

    if tecnica == "auto":
        tecnica = TECNICA_POR_NIVEL[nivel]

    if tecnica not in TECNICAS:
        raise ValueError(f"Técnica inválida: {tecnica}. Use: {list(TECNICAS.keys())}")

    return TECNICAS[tecnica](texto, nivel)
