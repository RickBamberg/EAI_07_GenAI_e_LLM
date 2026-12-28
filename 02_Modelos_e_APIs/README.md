# 02 — Modelos e APIs

Este submódulo cobre o **uso prático de LLMs**, tanto via **API** (DeepSeek,
OpenAI, Anthropic) quanto via **modelos locais** (Hugging Face, Ollama).
É a ponte entre a teoria do `01_Fundamentos_LLM` e a prática dos módulos
seguintes (`03_Prompt_Engineering`, `04_RAG`, `05_Fine_Tuning`).

---

## 🎯 Objetivo de aprendizado

Ao final deste submódulo, você será capaz de:

- Fazer chamadas a LLMs via API com **arquitetura provider-agnóstica**.
- Entender e controlar **parâmetros** (`temperature`, `max_tokens`, streaming).
- Carregar **modelos locais** com Hugging Face `transformers`.
- Rodar modelos locais via **Ollama**.
- Aplicar **técnicas de inferência eficiente** para hardware limitado.
- **Rotear** entre múltiplos providers e usar **LiteLLM** como abstração.

---

## 📚 Notebooks

| # | Notebook | O que cobre |
|---|---|---|
| 01 | `01_uso_apis_llm.ipynb` | Chamadas básicas, mensagens, `temperature`, streaming, multi-turno, custo |
| 02 | `02_modelos_locais.ipynb` | Ollama, instalação, gerenciamento, comparativo API vs local |
| 03 | `03_huggingface_introducao.ipynb` | Hugging Face, GPT-2 PT, quantização 4-bit, GPU 2GB |
| 04 | `04_carregando_modelos.ipynb` | `device_map='auto'`, BERT jurídico, pipeline de análise contratual |
| 05 | `05_inferencia_eficiente.ipynb` | `float16`, chunking, quantização 8-bit, pipeline jurídico otimizado |
| 06 | `06_multi_provider_routing.ipynb` | Roteamento entre providers, fallback, `deepseek-chat` vs `deepseek-reasoner` |
| 07 | `07_litellm_e_abstracao.ipynb` | LiteLLM, interface única, fallbacks nativos, tracking de custo |

---

## ⚙️ Pré-requisitos

- Python 3.10+
- `torch`, `transformers`, `openai`, `litellm`, `python-dotenv`, `matplotlib`, `pandas`
- **GPU opcional**: os notebooks `03`, `04` e `05` foram desenhados para uma
  GPU de 2 GB (NVIDIA GeForce 930M), mas rodam em CPU com ajustes.
  Os notebooks `06` e `07` rodam **em CPU**.
- **Ollama instalado** (para o notebook `02`): [ollama.com/download](https://ollama.com/download)

---

## 🚀 Como executar

Os notebooks novos (`06`, `07`) usam o **bootstrap padrão** do projetão:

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

## Configuração do provider

O provider é definido no .env da raiz do projetão — nenhum notebook muda:

```env
# DeepSeek (padrão)
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...

# Ollama (local, gratuito)
# LLM_PROVIDER=ollama
# LLM_MODEL=llama3.2
```

## Arquivos compartilhados

| Arquivo					| O que faz												| 
|---------------------------|-------------------------------------------------------|
| shared/llm_factory.py		| chat(), chat_stream(), get_provider_info()			| 
| shared/tool_runner.py		| ToolRunner, executar_com_tools() — com fallback DSML	| 

---

## 📖 Recursos recomendados

* **Hugging Face Transformers:** https://huggingface.co/docs/transformers

* **LiteLLM:** https://docs.litellm.ai

* **Ollama:**  https://ollama.com

* **DeepSeek API:** https://api-docs.deepseek.com

