# 03 — Prompt Engineering

Este submódulo cobre as **técnicas de prompting** que transformam um LLM genérico
em uma ferramenta precisa para o seu caso de uso. Vai desde o básico
(zero-shot, few-shot, CoT) até tópicos avançados (injection, versionamento,
avaliação sistemática).

É o complemento prático do `02_Modelos_e_APIs`: lá você aprendeu **como chamar**
o LLM; aqui você aprende **o que pedir** e **como pedir bem**.

---

## 🎯 Objetivo de aprendizado

Ao final deste submódulo, você será capaz de:

- Aplicar **zero-shot**, **few-shot**, **Chain-of-Thought** e **role prompting**.
- Controlar o **formato da saída** (JSON, markdown, tabelas).
- Reutilizar **prompts como templates** versionados.
- Reconhecer e defender contra **prompt injection** (direto e indireto).
- **Versionar prompts** como código (metadados, A/B, rollback).
- **Avaliar prompts** com métricas objetivas (BLEU, ROUGE, LLM-as-judge).

---

## 📚 Notebooks

| # | Notebook | O que cobre |
|---|---|---|
| 01 | `01_prompt_engineering.ipynb` | Zero-shot, few-shot, CoT, role prompting, output formatting, `PromptTemplate` simples |
| 02 | `02_prompt_injection_e_defesas.ipynb` | Ataques (role hijacking, prompt leaking, RAG envenenado) e defesas (system robusto, delimitadores, validação, dupla checagem) |
| 03 | `03_versionamento_de_prompts.ipynb` | Versionamento manual, JSON estruturado, classe `PromptTemplate` rica, testes A/B, rollback |
| 04 | `04_avaliacao_de_prompts.ipynb` | BLEU, ROUGE, LLM-as-judge, métricas específicas (relevância, fidelidade, formato, concisão) |

---

## ⚙️ Pré-requisitos

- Python 3.10+
- `shared/llm_factory.py` configurado (provider no `.env`)
- **Nenhuma dependência externa adicional** — as métricas são implementadas
  didaticamente no próprio notebook.

---

## 🚀 Como executar

Os notebooks usam o **bootstrap padrão** do projetão:

```python
import sys
from pathlib import Path

_p = Path.cwd().resolve()
while _p != _p.parent and not (_p / 'shared').is_dir():
    _p = _p.parent
sys.path.insert(0, str(_p))

import shared.bootstrap as bs
bs.setup()

from dotenv import load_dotenv
load_dotenv(bs.get_project_root() / '.env')

PROJETO_BASE = bs.get_project_root()
```

## Provider padrão

DeepSeek (deepseek-chat), configurado no .env da raiz. Os notebooks 02,
03 e 04 fazem chamadas reais ao provider (custo irrisório).

## Pasta prompts/

O notebook 03_versionamento_de_prompts.ipynb cria automaticamente a pasta
prompts/ com os exemplos versionados:

prompts/  
├── prompt_rag_v1.txt  
├── prompt_rag_v2.txt  
├── prompt_rag_v3.txt  
├── prompt_rag_v1.json  
├── prompt_rag_v2.json  
└── prompt_rag_v3.json  

Cada .json contém metadados (nome, versao, autor, data, descricao,
template, variaveis).

---

## 📖 Recursos recomendados

* **Prompt Engineering Guide:** https://www.promptingguide.ai

* **OpenAI Prompt Engineering:** https://platform.openai.com/docs/guides/prompt-engineering

* **OWASP Top 10 for LLM Applications:** https://owasp.org/www-project-top-10-for-large-language-model-applications/

---
