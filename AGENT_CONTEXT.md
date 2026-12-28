# AGENT_CONTEXT — EAI_07_GenAI_e_LLM

> **Propósito**: Contexto estruturado do módulo `EAI_07` para o Assistente Técnico responder questões sobre o módulo inteiro via RAG.
> **Última atualização**: Outubro 2026
> **Versão**: 2.0
> **Ambiente**: `esp_ai` (Python 3.11, conda)
> **Device**: CPU (GPU não suportada)

---

## 1. VISÃO GERAL

O **`EAI_07_GenAI_e_LLM`** é o módulo de **IA Generativa** do curso Especialista em IA. Cobre desde os **fundamentos de LLMs** até **aplicações práticas** com RAG, fine-tuning e modelos multimodais.

**6 submódulos**, **37 notebooks**, **3 projetos práticos**, e **~237 chunks** no índice RAG.

### Propósito

Ensinar a usar LLMs de forma **prática e consciente**:

- Entender como LLMs funcionam (atenção, tokenização, quantização)
- Usar LLMs via API com **arquitetura provider-agnóstica**
- Aplicar **prompt engineering** com técnicas avançadas
- Construir sistemas **RAG** (Retrieval-Augmented Generation)
- Fazer **fine-tuning** com LoRA e full FT
- Integrar **modelos multimodais** (visão, áudio)

### Estrutura do módulo

EAI_07_GenAI_e_LLM/  
├── AGENT_CONTEXT.md ← este arquivo (raiz)  
├── README.md ← versão humana (se existir)  
├── 01_Fundamentos_LLM/ ← 5 notebooks  
├── 02_Modelos_e_APIs/ ← 7 notebooks  
├── 03_Prompt_Engineering/ ← 4 notebooks  
├── 04_RAG/ ← 10 notebooks  
├── 05_Fine_Tuning/ ← 6 notebooks  
└── 06_Multimodal/ ← 5 notebooks   


---

## 2. DECISÕES DE ARQUITETURA

### 2.1. Provider-agnóstico via `.env`

Todos os notebooks usam o `shared/llm_factory.py`, que abstrai o provider:

```python
from shared.llm_factory import chat, chat_stream, get_provider_info
resposta = chat("O que é RAG?")
```

**Provider controlado pelo .env na raiz do projetão:**

```env
LLM_PROVIDER=deepseek      # deepseek | anthropic | openai | ollama
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
```
Nenhum notebook muda ao trocar de provider.

### 2.2. Dados centralizados

**Regra do projetão:**

* Dados gerados → `<raiz>/data/ (centralizado)`

* Dados de entrada → `<módulo>/data/ (local)`

Caminhos canônicos via `shared/bootstrap.py`:

```python
import shared.bootstrap as bs
bs.get_project_root()          # <raiz>
bs.get_data_root()             # <raiz>/data/
bs.get_cache_path()            # <raiz>/data/cache/
bs.get_chroma_path()           # <raiz>/data/chroma_db/
bs.get_historico_path()        # <raiz>/data/historico/
bs.get_finetune_path()         # <raiz>/data/finetune/
```

### 2.3. `DEVICE = 'cpu'` forçado

A **GPU GeForce 930M** (Maxwell, compute capability 5.x) não é suportada pelo `PyTorch 2.9.1+cu128` (que exige compute capability ≥ 7.0).

Solução aplicada: `DEVICE = 'cpu'` em todos os notebooks que usam `torch`.

Consequência: modelos maiores (LLaVA, CLIP large, Whisper large) não rodam. Geração de imagem é teórica.

### 2.4. Bootstrap padrão nos notebooks

**Todos os notebooks começam com:**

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

### 2.5. Imports no topo

**Convenção do módulo:** todos os imports no topo da primeira célula. Nada de imports espalhados.

---

## 3. SUBMÓDULOS

### 3.1. `01_Fundamentos_LLM` (5 notebooks, 16 chunks)

Base teórica e prática dos LLMs. Cobre **atenção, tokenização, arquitetura Transformer, amostragem/decodificação e quantização**.

| Notebook	| Foco  | 
|---|---|
| `01_attention_mecanismo.ipynb`	| Q/K/V, multi-head, atenção causal | 
| `02_tokenizacao.ipynb`	| BPE, WordPiece, tokens especiais, PT-BR   | 
| `03_transformers_basico.ipynb`	| Arquitetura Transformer, positional encoding  | 
| `04_amostragem_e_decodificacao.ipynb`	| Temperature, top-k, top-p, penalidades    | 
| `05_quantizacao_conceitos.ipynb`	| FP32→INT4, quantização afim, dynamic quantization | 

**Modelo:** Qwen2.5-0.5B-Instruct (CPU).
**Status:** ✅ Completo.

### 3.2. `02_Modelos_e_APIs` (7 notebooks, 27 chunks)

Uso prático de LLMs via **API e modelos locais**. Ponte entre teoria e aplicação.

| Notebook	| Foco  | 
|---|---|
| `01_uso_apis_llm.ipynb`	| Chamadas básicas, mensagens, streaming    | 
| `02_modelos_locais.ipynb`	| Ollama, comparativo API vs local  | 
| `03_huggingface_introducao.ipynb`	| HF, GPT-2 PT, quantização 4-bit   | 
| `04_carregando_modelos.ipynb`	| device_map, BERT jurídico | 
| `05_inferencia_eficiente.ipynb`	| float16, chunking, 8-bit  | 
| `06_multi_provider_routing.ipynb` [NOVO]	| Roteamento entre providers, fallback  | 
| `07_litellm_e_abstracao.ipynb` [NOVO]	| LiteLLM, interface única  | 

**Status:** ✅ Completo.

### 3.3. `03_Prompt_Engineering` (4 notebooks, 21 chunks)

**Técnicas de prompting** — do básico ao avançado.

| Notebook	| Foco  | 
|---|---|
| `01_prompt_engineering.ipynb`	| Zero-shot, few-shot, CoT, role    | 
| `02_prompt_injection_e_defesas.ipynb`	| Ataques e defesas | 
| `03_versionamento_de_prompts.ipynb`	| Versionamento, A/B, rollback  | 
| `04_avaliacao_de_prompts.ipynb`	| BLEU, ROUGE, LLM-as-judge | 

**Status:** ✅ Completo.

### 3.4. `04_RAG` (10 notebooks, 24 chunks)

**Retrieval-Augmented Generation** — do básico ao especializado.

| Notebook	| Foco  | 
|---|---|
| `01_embeddings_vetores.ipynb`	| SentenceTransformer, FAISS    | 
| `02_chunking_estrategias.ipynb`	| 4 estratégias de chunking | 
| `03_rag_basico.ipynb`	| Pipeline completo | 
| `04_rag_avancado.ipynb`	| Cache, filtro, query expansion, reranking | 
| `05_rag_avancado_chromadb.ipynb`	| ChromaDB persistente  | 
| `06_rag_avancado_langchain.ipynb`	| LangChain 1.x (LCEL)  | 
| `07_rag_codigo_especializado.ipynb`	| AST, BM25, híbrido    | 
| `08_rag_com_llamaindex.ipynb` [NOVO]	| LlamaIndex    | 
| `09_avaliacao_de_rag.ipynb` [NOVO]	| Métricas RAG  | 
| `10_reranking_e_hybrid_search.ipynb` [NOVO]	| Cross-encoder + BM25  | 

**Corpus:** 32 AGENT_CONTEXT.md → 1.707 chunks.
**Status:** ✅ Completo.

### 3.5. `05_Fine_Tuning` (6 notebooks, 25 chunks)

**Fine-tuning** supervisionado com synthetic data.

| Notebook	| Foco  | 
|---|---|
| `01_preparacao_dados.ipynb`	| Geração de dataset Q&A    | 
| `02_fine_tuning_deepseek.ipynb`	| ❌ Não funciona (DeepSeek não suporta API)    | 
| `03_fine_tuning_openai.ipynb`	| Demo conceitual (requer créditos) | 
| `04_lora_e_qlora.ipynb` [NOVO]	| LoRA em CPU   | 
| `05_fine_tuning_local_hf.ipynb` [NOVO]	| Full FT com Trainer   | 
| `06_avaliacao_pos_finetuning.ipynb` [NOVO]	| LLM-as-judge + BLEU   | 

**Dataset:** 3.474 pares → 3.131 treino / 343 validação.
**Status:** ✅ Completo (didático).

### 3.6. `06_Multimodal` (5 notebooks, 51 chunks)

**Modelos multimodais** — visão, áudio e linguagem.

| Notebook	| Foco  | 
|---|---|
| 01_vision_language_models.ipynb [NOVO]	| BLIP (captioning, VQA)    | 
| 02_geracao_de_imagem.ipynb [NOVO]	| Diffusion (teórico)   | 
| 03_audio_stt_tts.ipynb [NOVO]	| Whisper (STT) + gTTS (TTS)    | 
| 04_embeddings_clip.ipynb [NOVO]	| CLIP (busca multimodal, zero-shot)    | 
| 05_casos_de_uso_multimodal.ipynb [NOVO]	| Busca em imagens locais   | 

**Status:** ✅ Completo.

## 4. ARQUITETURA SHARED

### 4.1. `shared/llm_factory.py`

Abstração de provider para inferência.

**Funções:**

* `chat(prompt`, `system=None`, `temperature=None`, `max_tokens=None) -> str`

* `chat_stream(...)` — gerador

* `get_provider_info() -> dict`

**Providers:** `deepseek`, `openai`, `anthropic`, `ollama`.

**Implementação:** `openai.OpenAI()` com base_url diferente para cada provider (exceto `Anthropic`).

### 4.2. `shared/bootstrap.py`

Resolução de caminhos canônicos.

**Funções:**

 `setup()`, `get_project_root()`, `get_data_root()`, `get_cache_path()`, `get_chroma_path()`, `get_historico_path()`, `get_finetune_path()`.

### 4.3. `shared/tool_runner.py`

Function calling com tratamento de DSML (`DeepSeek`).

**Funções:** `executar_com_tools()`, classe `ToolRunner`.

**DSML:** formato proprietário do DeepSeek que "vaza" tool calls no campo content em vez de `tool_calls`. Tratado com regex + normalização.

### 4.4. Estrutura de chunk (RAG)

```python
{
    'chunk_busca'   : str,   # texto curto enriquecido (embedding)
    'chunk_contexto': str,   # texto completo (LLM)
    'titulo'        : str,
    'modulo'        : str,
    'modulo_prefixo': str,
    'tipo'          : str,   # 'doc' | 'codigo'
    'arquivo'       : str,
}
```

---

## 5. DEPENDÊNCIAS

### 5.1. `requirements_eai07.txt`

Arquivo separado para o `EAI_07` (complementa o `requirements_fixed.txt`).

**Principais pacotes:**

| Pacote	| Versão    | 
|---|---|
| `transformers`	| 5.20.1    | 
| `torch`	| 2.9.1+cu128   | 
| `torchaudio`	| 2.9.1+cu128   | 
| `torchvision`	| 0.24.1    | 
| `chromadb`	| 1.5.9 | 
| `faiss-cpu`	| 1.8.0 | 
| `sentence-transformers`	| 2.7.0 | 
| `langchain`	| 0.2.1 | 
| `llama-index`	| 0.14.25   | 
| `litellm`	| 1.105.0   | 
| `peft`	| 0.21.2    | 
| `accelerate`	| 1.15.0    | 
| `openai-whisper`	| 20250625  | 
| `gTTS`	| 2.5.4 | 
| `pyttsx3`	| 2.99  | 
| `soundfile`	| 0.14.0    | 
| `diffusers`	| 0.41.0    | 

### 5.2. Dependências de sistema

**FFmpeg** (obrigatório para Whisper):

```powershell
winget install --id Gyan.FFmpeg --source winget
```

### 5.3. Variáveis de ambiente (`.env`)

```env
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=2048
```

---

## 6. LIMITAÇÕES CONHECIDAS

### 6.1. GPU não suportada

A GeForce 930M (Maxwell, compute capability 5.x) não é suportada pelo PyTorch `2.9.1+cu128` (exige ≥ 7.0).

Sintoma: `torch.cuda.is_available()` retorna `True`, mas ao rodar modelos dá `CUDA error: no kernel image is available`.

**Solução:** `DEVICE = 'cpu'` em todos os notebooks.

**Consequências:**

* ❌ QLoRA não roda (`bitsandbytes` exige CUDA)

* ❌ Geração de imagem é inviável (teórica)

* ❌ Modelos grandes (LLaVA, CLIP large, Whisper large)

### 6.2. `transformers 5.20.1` (versão de desenvolvimento)

O ambiente tem `transformers 5.x`, que tem breaking changes:

* `get_image_features()` retorna `BaseModelOutputWithPooling` (não tensor) — acessar .pooler_output.

* `get_text_features()` idem.

* Mudanças no `lazy loading` de processadores.

**Solução:** código adaptado no `06_Multimodal`.

### 6.3. `torchaudio incompatível`

Se o `torchaudio` não tiver mesma versão + variante CUDA do `torch`, dá `partially initialized module 'torchaudio' has no attribute 'lib'`.

**Solução:** `pip install torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128 --force-reinstall.4`

### 6.4. `atualizar_modulo` não indexa arquivos novos

O `atualizar_modulo(PROJETO_BASE, 'EAI_XX')` não detecta `AGENT_CONTEXT.md` novos. Só funciona para editar arquivos que já estão no banco.

Regra: sempre que criar um `AGENT_CONTEXT.md` novo → matar o banco (`rmdir /s /q data/chroma_db`) e rodar `indexar_projeto(force=True)`.

### 6.5. DeepSeek não suporta fine-tuning via API

Endpoints `/files` e `/fine_tuning/jobs` retornam 404. O dataset gerado é compatível com OpenAI, Together AI, Fireworks AI, ou fine-tuning local.

### 6.6. Whisper alucina em áudio ruidoso

Whisper pode inventar texto em áudios com ruído ou silêncio. Solução: VAD (Voice Activity Detection) ou pré-processar o áudio.

###6.7. CLIP base é inglês-cêntrico

`openai/clip-vit-base-patch32` foi treinado em inglês. Queries em português funcionam, mas com scores mais baixos.

### 6.8. Fine-tuning com poucos dados não funciona bem

Com 100 exemplos e 1 época, nenhum modelo ficou bom. **LoRA aprende o estilo antes do conteúdo** — mas não o conteúdo.

---

## 7. COMO EXECUTAR

### 7.1. Bootstrap padrão

Todos os notebooks começam com o snippet da seção 2.4. É só copiar.

### 7.2. Ordem recomendada

1. `01_Fundamentos_LLM` → base teórica

2. `02_Modelos_e_APIs` → uso prático

3. `03_Prompt_Engineering` → técnicas de prompting

4. `04_RAG` → sistemas de recuperação

5. `05_Fine_Tuning` → fine-tuning

6. `06_Multimodal` → visão e áudio

### 7.3. Configuração do `.env`

Antes de rodar qualquer notebook, configure o `.env` na raiz do projetão:

```env
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
```

### 7.4. Reindexar o RAG

Sempre que criar um `AGENT_CONTEXT.md` novo:

```powershell
rmdir /s /q data\chroma_db
```

E rodar o notebook `04_RAG/05_rag_avancado_chromadb.ipynb` com `indexar_projeto(force=True)`.

---

## 8. ROADMAP

### 8.1. O que está completo

* ✅ Todos os 6 submódulos

* ✅ 37 notebooks (migrados + novos)

* ✅ 164 chunks no RAG

* ✅ READMEs + AGENT_CONTEXTs por submódulo

* ✅ AGENT_CONTEXT.md da raiz (este arquivo)

### 8.2. O que falta / pode melhorar

| Item	| Descrição |
|---|---| 
| **Fine-tuning "que funciona"**	| Usar modelo Instruct (Qwen2.5), dataset maior (5.000+), GPU, 3-5 épocas   | 
| **RAG multimodal**	| Adicionar imagens ao ChromaDB com CLIP    | 
| **Chunking melhorado**	| Cortar em `##` (não `###`), aumentar resumo, quebrar FAQ|     
| **Reranking real**	| Implementar cross-encoder como padrão no assistente   | 
| **Testes automatizados**	| pytest para o `shared/` | 
| **Notebook de integração**	| Um projeto final que use todos os submódulos  | 

### 8.3. GPU futura

Se você tiver GPU (≥ 8 GB VRAM):

* **Geração de imagem:** descomentar código do `02_geracao_de_imagem`

* **Fine-tuning real:** QLoRA com Qwen2.5-7B

* **Modelos maiores:** LLaVA, CLIP large, Whisper large

---

## 9. CONEXÕES COM OUTROS MÓDULOS

* `EAI_00_Install_Config` → ambiente `esp_ai`, `requirements_eai07.txt`

* `EAI_01–EAI_06` → base teórica (matemática, ML, DL, NLP, visão)

* `EAI_08_AI_Engineering` → deploy, FastAPI, monitoramento

* `EAI_09_Agentes_e_MCP` → agentes e function calling

* `EAI_10_MLOps_LLMOps_AgentOps` → MLOps e LLMOps

* `EAI_11_Harness_Engineering` → harness engineering

---

## 10 PROJETOS

Além dos 6 submódulos, o `EAI_07` tem **3 projetos práticos** em `Projetos/`.
Cada um consolida o aprendizado de um ou mais submódulos numa aplicação real.

### 10.1. `Chatbot_RAG_Documentacao`

- **Função**: chatbot que responde perguntas sobre o projetão, usando os `AGENT_CONTEXT.md` como base de conhecimento.
- **Stack**: Streamlit + ChromaDB + Sentence Transformers + DeepSeek.
- **Técnicas**: RAG (do `04_RAG`), API (do `02_Modelos_e_APIs`).
- **Arquivos**: `chatbot_lib.py`, `app.py`, `notebook/chatbot_rag.ipynb`.

### 10.2. `Gerador_de_Resumos`

- **Função**: gera resumos de textos em 3 níveis (curto, médio, longo) com 3 técnicas de prompt (zero-shot, few-shot, CoT).
- **Stack**: Streamlit + pdfplumber + DeepSeek.
- **Técnicas**: Prompt engineering (do `03_Prompt_Engineering`), API (do `02_Modelos_e_APIs`).
- **Arquivos**: `gerador_lib.py`, `app.py`, `notebook/gerador_resumos.ipynb`.

### 10.3. `Classificador_Multimodal`

- **Função**: classifica, busca e descreve imagens usando CLIP e BLIP.
- **Stack**: Streamlit + CLIP + BLIP.
- **Técnicas**: Multimodal (do `06_Multimodal`).
- **Arquivos**: `classificador_lib.py`, `app.py`, `notebook/classificador_multimodal.ipynb`.

### 10.4. Documentação dos projetos

Cada projeto tem:
- `AGENT_CONTEXT.md` (contexto para RAG)
- `README.md` (versão humana)
- `requirements.txt`
- `notebook/` (prototipagem)

O `Projetos/AGENT_CONTEXT.md` (raiz) cobre a visão geral dos 3.

### 10.5. Como executar qualquer projeto

```bash
cd EAI_07_GenAI_e_LLM/Projetos/<NomeDoProjeto>
pip install -r requirements.txt
streamlit run app.py
```

---

## 11. FAQ

**Q: O que é o `EAI_07`?**
A: Módulo de IA Generativa do curso. Cobre fundamentos de LLMs, APIs, prompt engineering, RAG, fine-tuning e modelos multimodais.

**Q: Quantos notebooks tem?**
A: 37 no total — 6 submódulos, com 164 chunks no índice RAG.

**Q: Qual é o modelo padrão?**
A: `deepseek-chat` (via API), configurado no .env. Para modelos locais, `Qwen2.5-0.5B-Instruct (CPU)`.

**Q: Por que os notebooks usam `DEVICE = 'cpu'`?**
A: A GeForce 930M não é suportada pelo PyTorch 2.9.1+cu128 (compute capability < 7.0). Usar `'cuda'` causa `CUDA error: no kernel image is available`.

**Q: Como trocar de provider?**
A: Editar o `.env`: `LLM_PROVIDER=ollama`, `LLM_MODEL=llama3.2`. O `shared/llm_factory.py` lê automaticamente.

**Q: O que é o `shared/bootstrap.py`?**
A: Resolve os caminhos canônicos (`get_project_root()`, `get_chroma_path()`, etc.). Todos os notebooks usam.

**Q: O que é o `shared/llm_factory.py`?**
A: Abstrai o provider de LLM. Funções: `chat()`, `chat_stream()`, `get_provider_info()`.

**Q: O que é o `shared/tool_runner.py`?**
A: Function calling com tratamento de DSML (`DeepSeek`). Usado no `EAI_09`.

**Q: Como reindexar o RAG?**
A: Se criou `AGENT_CONTEXT.md` novo → `rmdir /s /q data\chroma_db` + `indexar_projeto(force=True)`. Se `editou → atualizar_modulo()`.

**Q: Por que o `atualizar_modulo` não funciona para arquivos novos?**
A: Bug do script de indexação. Ele só detecta arquivos que já estavam no banco na primeira indexação. A solução é matar o banco e reindexar do zero.

**Q: O que é DSML?**
A: Formato proprietário do DeepSeek que "vaza" tool calls no campo `content` em vez de `tool_calls`. Tratado pelo `shared/tool_runner.py`.

**Q: O que é o `transformers 5.20.1`?**
A: Versão de desenvolvimento do `transformers (5.x)`. Tem breaking changes (`BaseModelOutputWithPooling`, `lazy loading`). O código foi adaptado para ela.

**Q: Como instalar o torchaudio corretamente?**
A: pip install `torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128 --force-reinstall` (mesma versão + variante do torch).

**Q: O que fazer se `partially initialized module 'torchaudio'`?**
A: Reinstalar o `torchaudio` com a versão e variante CUDA corretas (ver acima).

**Q: Por que o Whisper precisa do `FFmpeg`?**
A: O `FFmpeg` é o "motor" de decodificação de áudio do Whisper. Sem ele, dá `FileNotFoundError`. Instalar com `winget install --id Gyan.FFmpeg`.

**Q: O que é o `EAI_07_GenAI_e_LLM no RAG`?**
A: 164 chunks indexados dos 6 `AGENT_CONTEXT.md`. O assistente pode responder perguntas sobre qualquer submódulo.

**Q: Como consultar o RAG sobre o `EAI_07`?**
A: Perguntar no assistente (`POST /chat)` com `filtro_modulo='EAI_07`' (se quiser só o módulo).

**Q: Por que o `fine-tuning` "não funcionou"?**
A: Múltiplos fatores: modelo base não-Instruct, 100 exemplos, 1 época, CPU, DeepSeek sem API. O fluxo foi demonstrado, mas o modelo final não é útil.

**Q: O que é o `AGENT_CONTEXT.md` da raiz?**
A: Este arquivo. Contexto do módulo inteiro para o RAG. Denso, técnico, com sinônimos PT/EN.

**Q: Qual a diferença entre `AGENT_CONTEXT.md` da raiz e dos submódulos?**
A: O da raiz cobre o módulo inteiro (6 submódulos, arquitetura shared, decisões). O de cada submódulo cobre os notebooks daquele submódulo.

**Q: Como adicionar um novo submódulo?**
A: 1) Criar pasta, 2) Criar notebooks, 3) Criar `README.md`, 4) Criar `AGENT_CONTEXT.md`, 5) Matar o banco e reindexar, 6) Testar.

**Q: O que é o `esp_ai`?**
A: Ambiente conda Python 3.11 do projetão. Tem ~250 pacotes (`TensorFlow`, `PyTorch`, `ML clássico`, etc.). As dependências do `EAI_07` estão no `requirements_eai07.txt`.

**Q: Qual a diferença entre `requirements_fixed.txt` e `requirements_eai07.txt`?**
A: O `requirements_fixed.txt` é a base do `esp_ai` (todos os módulos). O `requirements_eai07.txt` são as dependências específicas do `EAI_07` (complementa o base).

**Q: Onde ficam os dados gerados?**
A: Em `<raiz>/data/` (centralizado). Subpastas: `cache/`, `chroma_db/`, `historico/`, `finetune/`.

**Q: Onde ficam os dados de entrada?**
A: Em `<módulo>/data/` (local). Ex: `06_Multimodal/data/audio/`, `06_Multimodal/data/imagens/`.

---

## 12. TAGS DE BUSCA

`#eai-07 #genai #llm #ia-generativa #generative-ai`
`#fundamentos-llm #attention #tokenizacao #transformer #quantizacao`
`#modelos-e-apis #api-llm #deepseek #openai #anthropic #ollama #litellm`
`#prompt-engineering #few-shot #chain-of-thought #prompt-injection`
`#rag #retrieval-augmented-generation #embeddings #chromadb #faiss`
`#langchain #llama-index #chunking #reranking #hybrid-search`
`#fine-tuning #lora #qlora #peft #full-fine-tuning`
`#multimodal #clip #blip #whisper #gtts #diffusion`
`#shared #llm-factory #bootstrap #tool-runner #dsml`
`#device-cpu #gpu-nao-suportada #geforce-930m`
`#transformers-5-x #torchaudio #ffmpeg #reindexar-rag`
`#esp-ai #requirements-eai07 #provider-agnostico`

---

**Versão:** `2.0`
**Módulo pai:** `Especialista_em_AI_New`
**Submódulo:** `EAI_07_GenAI_e_LLM`
**Última atualização:** `Outubro 2026`

---
