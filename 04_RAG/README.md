# 04 — RAG (Retrieval Augmented Generation)

**Submódulo de** `EAI_07_GenAI_e_LLM`  
**Ambiente:** `esp_ai` (Python 3.11)

---

## O que você vai aprender

RAG é a técnica de conectar um LLM a uma base de conhecimento externa via
busca semântica. Em vez de depender apenas do que o modelo aprendeu no
treinamento, o RAG recupera informação relevante em tempo real e injeta no
prompt antes de gerar a resposta.

Este submódulo cobre o RAG **do básico ao especializado em código**, em
**10 notebooks progressivos** — dos embeddings puros ao reranking com
cross-encoder, passando por ChromaDB, LangChain, LlamaIndex, avaliação e
busca híbrida.

| # | Notebook | Foco |
|---|---|---|
| 01 | `01_embeddings_vetores.ipynb` | SentenceTransformer, cosine similarity, FAISS `IndexFlatIP`, busca semântica vs keyword |
| 02 | `02_chunking_estrategias.ipynb` | Chunk fixo, semântico, enriquecido, hierárquico (`chunk_busca` + `chunk_contexto`) |
| 03 | `03_rag_basico.ipynb` | Pipeline completo: embedding → índice → busca → geração. `IndiceRAG`, `responder_com_rag()` |
| 04 | `04_rag_avancado.ipynb` | Cache pickle, filtro por módulo, query expansion, reranking, histórico (FAISS) |
| 05 | `05_rag_avancado_chromadb.ipynb` | Mesmas técnicas do 04, com ChromaDB `PersistentClient` e `where` nativo |
| 06 | `06_rag_avancado_langchain.ipynb` | Mesmo banco ChromaDB, reescrito com LangChain 1.x (LCEL) |
| 07 | `07_rag_codigo_especializado.ipynb` | AST chunking, índice híbrido código+docs, BM25, busca híbrida |
| 08 | `08_rag_com_llamaindex.ipynb` | LlamaIndex: `VectorStoreIndex`, `QueryEngine`, `OpenAILike`, persistência separada |
| 09 | `09_avaliacao_de_rag.ipynb` | Métricas de RAG: faithfulness, answer relevance, context precision/recall |
| 10 | `10_reranking_e_hybrid_search.ipynb` | Cross-encoder `ms-marco-MiniLM-L-6-v2` + BM25 + score híbrido |

---

## Pré-requisitos

- Submódulo `02_Modelos_e_APIs` concluído (conceito de embeddings e uso de LLMs)
- Ambiente `esp_ai` ativo com as dependências instaladas
- Arquivo `.env` configurado na raiz do projetão com `DEEPSEEK_API_KEY` e `LLM_MODEL`

---

## Instalação

```bash
conda activate esp_ai

# Dependências base (notebooks 01-05, 07, 09, 10)
pip install sentence-transformers faiss-cpu chromadb openai python-dotenv

# Notebook 06 (LangChain)
pip install langchain langchain-community langchain-chroma langchain-openai langchain-huggingface

# Notebook 08 (LlamaIndex)
pip install llama-index llama-index-embeddings-huggingface llama-index-llms-openai-like

# Notebook 10 (cross-encoder) — vem junto com sentence-transformers
```

**Verificar instalação:**

```python
from sentence_transformers import SentenceTransformer
import faiss, chromadb
model = SentenceTransformer('all-MiniLM-L6-v2')
print('OK')
```

**Nota:** o modelo all-MiniLM-L6-v2 (~90 MB) é baixado automaticamente na
primeira execução e fica em cache local. Conexão com internet necessária na
primeira vez.

**Corpus**

Os notebooks indexam os próprios arquivos AGENT_CONTEXT.md do projetão como
base de conhecimento:

* 32 arquivos coletados automaticamente de EAI_00 a EAI_10 (incluindo subpastas)

* 1.707 chunks no índice ChromaDB (estado atual)

* O número cresce conforme novos AGENT_CONTEXT.md são adicionados

* O assistente final consegue responder perguntas sobre qualquer módulo do projeto

**Importante:** os dados gerados ficam centralizados em
`Especialista_em_AI_New/data/`, seguindo o padrão do projetão. Os notebooks
usam `shared/bootstrap.py` para resolver os caminhos.

**Cache e persistência**

Os índices são salvos em disco para evitar reindexação a cada sessão:

Especialista_em_AI_New/  
└── data/  
    ├── cache/  
    │   ├── indice_rag.pkl         ← FAISS — notebooks 03 e 04 (5.4 MB)  
    │   └── indice_codigo.pkl      ← FAISS — notebook 07 (RAG código)  
    ├── chroma_db/                 ← ChromaDB — compartilhado entre 05, 06 e assistente  
    │   ├── chroma.sqlite3  
    │   └── <uuid>/  
    └── llama_index/               ← LlamaIndex — notebook 08 (índice separado)  
        └── ...  

**FAISS + pkl** (notebooks 03 e 04):

* Primeira execução: ~67s | Execuções seguintes: <1s

* Para reindexar: deletar o .pkl correspondente

**ChromaDB** (notebooks 05 e 06):

* Primeira execução: ~110s (1.707 chunks) | Execuções seguintes: <1s

* O banco chroma_db/ é compartilhado entre os notebooks e o assistente

* Suporta upsert incremental — atualiza apenas o módulo alterado

* Para reindexar tudo: resetar_banco(confirmar=True)

* Para um módulo: atualizar_modulo(base, 'EAI_07')

**LlamaIndex** (notebook 08):

* Índice separado em data/llama_index/ (não conflita com ChromaDB)

* Persistência via index.storage_context.persist()

---

## Arquitetura RAG

Pergunta do usuário  
        │  
        ▼  
  [Query Expansion]        ← LLM reformula em termos técnicos (04, 06, 07)  
        │  
        ▼  
  [Busca Semântica]        ← FAISS (01-04) / ChromaDB (05-06) / LlamaIndex (08)  
        │  
        ▼  
  [+ BM25 léxico]          ← notebooks 07 e 10 (busca híbrida)  
        │  
        ▼  
  [Reranking]              ← LLM reordena (04, 06) ou cross-encoder (10)  
        │  
        ▼  
  [Geração com contexto]   ← chunks recuperados + histórico → resposta  
        │  
        ▼  
  [Avaliação]              ← faithfulness, relevance, precision, recall (09)  

  ---

  ## Comparativo dos 3 frameworks

| Aspecto	                | chromadb puro	    | LangChain 1.x	                | LlamaIndex    | 
|---|---|---|---|
| Abstração	                | Baixa	            | Média	                        | Alta  | 
| Foco	                    | Banco vetorial    | Chains genéricas	            | RAG direto    | 
| Curva de aprendizado	    | Suave	            | Média	                        | Suave para RAG    | 
| Melhor para	            | Controle total	| Pipelines complexos	        | Prototipagem rápida   | 
| Notebook	                | 05	            | 06	                        | 08                | 
| Banco	                    | chroma_db/	    | chroma_db/ (compartilhado)	| llama_index/ (separado)   | 
| Chamadas LLM por query	| 1	                | 1	                            | 1-6 (depende do response_mode) | 
| Custo	                    | $	                | $	                            | $ a $$$$$$ | 

---

## LangChain 1.x — o que mudou

O notebook 06_rag_avancado_langchain.ipynb usa LangChain na versão 1.x,
que introduziu a LCEL e removeu os módulos legados da versão 0.x.

| Módulo removido (0.x)	| Substituto correto (1.x)
|---|---|
| langchain.memory.ConversationBufferWindowMemory	| langchain_community.chat_message_histories.ChatMessageHistory
| langchain.chains.ConversationalRetrievalChain	| LCEL: prompt | llm | StrOutputParser()
| langchain.prompts	| langchain_core.prompts
| langchain.schema (mensagens)	| langchain_core.messages

**A LCEL usa o operador | para encadear componentes:**

```python
chain = ChatPromptTemplate.from_messages([...]) | ChatOpenAI(...) | StrOutputParser()
resposta = chain.invoke({'pergunta': '...', 'contexto': '...'})
```

O histórico é gerenciado automaticamente pelo RunnableWithMessageHistory.

---

## Conceitos-chave

**Embedding semântico** — Transforma texto em vetor numérico (384 dimensões).
Textos com significado similar ficam próximos no espaço vetorial.

**FAISS** `IndexFlatIP` — Busca vetorial por produto interno. Com embeddings
normalizados, equivale a cosine similarity.

**ChromaDB** — Banco vetorial persistente com suporte a metadados e filtros.
Permite upsert incremental e filtros `where={"modulo_prefixo": {"$eq": "EAI_01"}}`.

**LlamaIndex** — Framework especializado em RAG. Abstrai o pipeline em
`VectorStoreIndex, Node, QueryEngine`.

**chunk_busca vs chunk_contexto** — `chunk_busca` é curto e enriquecido
com sinônimos para o embedding. `chunk_contexto` é o texto completo enviado ao LLM.

**Query Expansion** — Antes de buscar, o LLM reformula a pergunta em termos
técnicos. Com histórico, resolve referências anafóricas.

**Reranking** — Após a busca, reordena chunks por relevância real. Pode ser
feito com LLM (notebooks 04, 06) ou com cross-encoder (notebook 10).

**BM25** — Algoritmo clássico de busca léxica. Complementa o embedding
semântico para consultas com nomes exatos.

**Score híbrido** — `score = α × semântico + (1-α) × BM25`. α=0.7 para uso
geral; reduzir para nomes exatos.

**Chunking por AST** — Para código Python, usa a árvore sintática (`ast`) para
extrair funções e classes completas.

**Cross-encoder** — Modelo que recebe (`pergunta, chunk`) juntos e dá score de
relevância. Mais lento que bi-encoder, mas mais preciso.

**Métricas de RAG** — 4 principais:

* Faithfulness — a resposta é fiel ao contexto?

* Answer Relevance — a resposta responde à pergunta?

* Context Precision — os chunks recuperados são relevantes?

* Context Recall — o contexto cobre o necessário?

---

## Referências

* FAISS — Facebook AI Similarity Search

* Sentence Transformers

* all-MiniLM-L6-v2 no Hugging Face

* ChromaDB — documentação oficial

* LangChain 1.x — documentação

* LCEL — LangChain Expression Language

* LlamaIndex — documentação oficial

* BM25 — Wikipedia

* Python ast module

* RAGAS — avaliação de RAG

---
