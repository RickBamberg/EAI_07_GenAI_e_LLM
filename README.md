# EAI_07 — IA Generativa e LLMs

Este é o módulo de **IA Generativa** do curso Especialista em IA. Cobre desde os
**fundamentos de LLMs** até **aplicações práticas** com RAG, fine-tuning e modelos
multimodais.

É o módulo mais extenso do curso: **6 submódulos**, **37 notebooks + 3 projetos práticos**, e um
**assistente técnico** que responde perguntas sobre todo o conteúdo via RAG.

---

## 🎯 O que você vai aprender

- **Fundamentos**: como LLMs funcionam (atenção, tokenização, quantização)
- **Uso prático**: APIs de LLM com arquitetura provider-agnóstica
- **Prompt engineering**: técnicas avançadas de prompting e defesas contra injection
- **RAG**: sistemas de recuperação aumentada por geração (ChromaDB, LangChain, LlamaIndex)
- **Fine-tuning**: LoRA, QLoRA, full fine-tuning, avaliação
- **Multimodal**: visão, áudio e linguagem (BLIP, CLIP, Whisper)

---

## 📚 Submódulos

| # | Submódulo | Notebooks | Foco |
|---|---|---|---|
| 01 | `01_Fundamentos_LLM` | 5 | Atenção, tokenização, Transformer, amostragem, quantização |
| 02 | `02_Modelos_e_APIs` | 7 | APIs, modelos locais, Hugging Face, Ollama, LiteLLM |
| 03 | `03_Prompt_Engineering` | 4 | Zero-shot, few-shot, CoT, injection, versionamento, avaliação |
| 04 | `04_RAG` | 10 | Embeddings, chunking, ChromaDB, LangChain, LlamaIndex, avaliação |
| 05 | `05_Fine_Tuning` | 6 | Dataset sintético, LoRA, full FT, LLM-as-judge |
| 06 | `06_Multimodal` | 5 | BLIP, CLIP, Whisper, gTTS, difusão |

**Total**: 37 notebooks.

---

## 🚀 Projetos Práticos

Além dos notebooks, o módulo tem **3 projetos** em `Projetos/` — aplicações reais
que consolidam o aprendizado dos submódulos:

| Projeto | O que faz | Técnicas usadas |
|---|---|---|
| **Chatbot_RAG_Documentacao** | Chatbot que responde sobre o projetão | RAG + ChromaDB + Streamlit |
| **Gerador_de_Resumos** | Resume textos em 3 níveis (curto, médio, longo) | Prompt engineering + Streamlit |
| **Classificador_Multimodal** | Classifica, busca e descreve imagens | CLIP + BLIP + Streamlit |

**Como rodar qualquer projeto**:

```bash
cd Projetos/<NomeDoProjeto>
pip install -r requirements.txt
streamlit run app.py
```

---

## ⚙️ Pré-requisitos

- Ambiente `esp_ai` ativo (Python 3.11)
- **`requirements_eai07.txt`** instalado (complementa o `requirements_fixed.txt`)
- **`.env`** configurado na raiz do projetão:

  ```env
  LLM_PROVIDER=deepseek
  LLM_MODEL=deepseek-chat
  DEEPSEEK_API_KEY=sk-...
  ```

* **FFmpeg** instalado (obrigatório para o submódulo 06_Multimodal):

```powershell
winget install --id Gyan.FFmpeg --source winget
```

---

## 🚀 Como executar

Cada notebook é independente. Para rodar, use o bootstrap padrão:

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

## ⚠️ GPU não suportada

A GPU GeForce 930M (Maxwell) não é suportada pelo `PyTorch 2.9.1+cu128`.
Todos os notebooks usam `DEVICE = 'cpu'`. Modelos maiores (LLaVA, CLIP large,
Whisper large) não rodam.

---

## 🔄 Reindexar o RAG

O RAG é construído sobre os `AGENT_CONTEXT.md` do módulo. Sempre que criar
ou editar um, reindexe:

```powershell
# 1. Apagar o banco (recomendado após criar AGENT_CONTEXT.md novo)
rmdir /s /q data\chroma_db
```

E rodar no notebook `04_RAG/05_rag_avancado_chromadb.ipynb`:

```python
indexar_projeto(PROJETO_BASE, collection, force=True)
```

**Verificar:**

```python
todos = collection.get(include=['metadatas'])
from collections import Counter
arquivos = Counter(m.get('arquivo', '?') for m in todos['metadatas'] if m['modulo'].startswith('EAI_07'))
for arq, n in sorted(arquivos.items()):
    print(f"  {arq:70} {n:3} chunks")
```

---

## 📖 Recursos recomendados

* `Hugging Face Transformers`

* `LangChain`

* `LlamaIndex`

* `ChromaDB`

* `DeepSeek API`

* `PEFT — Parameter-Efficient Fine-Tuning`

* `OpenAI Whisper`

* `CLIP — OpenAI`

---



