# AGENT_CONTEXT — 04_RAG
# Submódulo do EAI_07_GenAI_e_LLM
# Para uso por agentes de IA. Versão legível: README.md

---

## IDENTIFICAÇÃO

- **Submódulo**: `04_RAG`
- **Módulo pai**: `EAI_07_GenAI_e_LLM`
- **Ambiente**: `esp_ai` (Python 3.11, conda)
- **Provider padrão**: DeepSeek (`deepseek-chat`)
- **Dependências base**: `sentence-transformers`, `faiss-cpu`, `chromadb`, `openai`, `python-dotenv`, `numpy`, `pandas`, `matplotlib`
- **Dependências LangChain** (notebook 06): `langchain`, `langchain-community`, `langchain-chroma`, `langchain-openai`, `langchain-huggingface`
- **Dependências LlamaIndex** (notebook 08): `llama-index`, `llama-index-embeddings-huggingface`, `llama-index-llms-openai-like`

---

## VISÃO GERAL

Implementação progressiva de **RAG (Retrieval Augmented Generation)** em **10 notebooks**,
do básico ao especializado. Cobre 3 frameworks (**chromadb** puro, **LangChain 1.x**,
**LlamaIndex**) e 4 famílias de técnicas:

1. **Indexação** — embeddings, chunking, banco vetorial (notebooks 01-03)
2. **Retrieval avançado** — cache, filtro, query expansion, reranking (04-06)
3. **RAG especializado** — código via AST + híbrido (07), LlamaIndex (08)
4. **Qualidade** — avaliação com métricas (09), reranking + cross-encoder (10)

O corpus indexado são os próprios `AGENT_CONTEXT.md` do projetão (`EAI_00` a `EAI_10`),
totalizando **1.707 chunks** de **32 arquivos** (estado atual — cresce conforme novos
`AGENT_CONTEXT.md` são adicionados).

Os dados gerados ficam **centralizados** em `Especialista_em_AI_New/data/`:
- `data/cache/` — índices FAISS (`.pkl`)
- `data/chroma_db/` — banco vetorial ChromaDB (compartilhado com o assistente)
- `data/llama_index/` — índice separado do LlamaIndex

---

## NOTEBOOKS

### 01_embeddings_vetores.ipynb

Fundamentos de embeddings e busca vetorial.

**Conceitos**:
- Embeddings via `sentence-transformers` (`all-MiniLM-L6-v2`, 384 dimensões)
- Similaridade de cosseno entre vetores
- `faiss.IndexFlatIP` — busca vetorial por produto interno
- Busca semântica vs busca por palavra-chave

**Classes/funções**:
- `IndiceVetorial` — índice FAISS com `adicionar()` e `buscar()`
- `similaridade_cosseno(v1, v2)` — cálculo direto

**Pontos-chave**:
- `normalize_embeddings=True` — simplifica cosine similarity para produto interno
- `IndexFlatIP` — busca exata, ideal para corpora < 100k chunks
- Demonstração: "como ajustar uma linha aos pontos de dados?" encontra regressão linear
  mesmo sem palavra-chave coincidente

**Bibliotecas**: `sentence-transformers`, `faiss`, `numpy`, `matplotlib`

---

### 02_chunking_estrategias.ipynb

4 estratégias de chunking e suas aplicações.

**Estratégias**:
1. **Chunk fixo** — divisão por número de palavras com overlap
2. **Chunk semântico** — divisão por seções (`##` / `###`) do markdown
3. **Chunk enriquecido** — adiciona sinônimos e termos técnicos ao `chunk_busca`
4. **Chunk hierárquico** — `chunk_busca` (curto, para embedding) + `chunk_contexto`
   (completo, para o LLM)

**Funções**:
- `chunk_fixo(texto, tamanho, overlap)`
- `chunk_por_secao(texto)` — divide por headers `#`
- `enriquecer_chunk(texto, modulo, arquivo)` — adiciona sinônimos do dicionário
  `ENRIQUECIMENTO`
- `processar_agent_context(conteudo, modulo)` — retorna lista de chunks com
  `chunk_busca` + `chunk_contexto`

**Dicionário `ENRIQUECIMENTO`** — mapa de termos técnicos → sinônimos:
```python
{
    'regressão linear' : 'regressão linear, ajuste de curva, mínimos quadrados...',
    'CNN'              : 'CNN, rede convolucional, convolutional neural network...',
    'RAG'              : 'RAG, Retrieval Augmented Generation, busca semântica...',
    # ... ~25 entradas
}
```

**Armadilhas:**

* Chunk muito pequeno perde contexto; muito grande dilui o embedding

* O resumo do chunk_busca foi ajustado de 40 → 150 palavras para melhorar o embedding

* FAQ com muitas perguntas juntas fica com embedding genérico

**Bibliotecas:** `sentence-transformers`, `faiss`, `numpy`

---

### 03_rag_basico.ipynb

Pipeline RAG completo pela primeira vez.

**Fluxo:**

AGENT_CONTEXT.md → chunks → embeddings → FAISS
                                          ↓
Pergunta → embedding → busca → top-K chunks → prompt + contexto → LLM

**Classes/funções:**

* IndiceRAG — índice com adicionar(), buscar(), __repr__

* responder_com_rag(pergunta, top_k=4, score_minimo=0.3, verbose=True)

* responder_sem_rag(pergunta) — para comparativo

**System prompt:**

```text
Você é o Assistente Técnico do projeto ESPECIALISTA_EM_IA de Carlos Henrique.
[lista de módulos]
Regras:
1. Responda SEMPRE em português do Brasil
2. Use o CONTEXTO fornecido como base principal da resposta
3. Se o contexto for insuficiente, diga claramente
...
```

**Resultados:**

* 1.553 chunks indexados (~30s para gerar embeddings)

* Comparativo RAG vs sem RAG demonstra a diferença em perguntas específicas

**Bibliotecas:** `sentence-transformers`, `faiss`, `openai`, `dotenv`

---

### 04_rag_avancado.ipynb

Técnicas avançadas sobre o índice FAISS do notebook 03.

**4 técnicas:**

**1. Cache em disco (pickle)**

* faiss.serialize_index() / faiss.deserialize_index()

* Cache: faiss_bytes + chunks + embs em pickle

* Recarregamento: <1s vs ~67s para reconstruir

* Arquivo: data/cache/indice_rag.pkl (5.4 MB)

**2. Filtro por módulo**

* Recria IndexFlatIP temporário só com embeddings do módulo filtrado

* Parâmetro: filtro_modulo='EAI_01' (prefixo)

**3. Query Expansion**

* LLM reformula a pergunta em termos técnicos antes de buscar

* Exemplo: "ajustar uma linha" → "regressão linear, mínimos quadrados, gradiente descendente"

* Prompt: instrução para gerar só a query expandida

**4. Reranking**

* Após busca vetorial, LLM reordena chunks por relevância real

* Prompt: lista numerada, pede ranking como JSON

**Classe AssistenteRAG:**

* Histórico: self.historico (lista de {role, content})

* System prompt: identidade + lista de módulos

* Parâmetros: filtro_modulo, usar_expansion, usar_reranking, verbose

**Armadilha:** o FAISS+pkl não faz upsert — para atualizar, reconstrói tudo.

**Bibliotecas:** `sentence-transformers`, `faiss`, `openai`, `pickle`, `dotenv`

---

### 05_rag_avancado_chromadb.ipynb
Mesmas técnicas do notebook 04, com ChromaDB como banco vetorial persistente.

**Diferenças vs notebook 04:**

| Aspecto	            | FAISS + pkl	| ChromaDB  | 
|---|---|---|
| Persistência	        | pickle.dump/load	| PersistentClient automático   | 
| Filtro módulo	        | Recria índice temporário	| where={"modulo_prefixo": {"$eq": "EAI_01"}}   | 
| Atualizar 1 módulo	| Reconstrói tudo	| collection.upsert() parcial   | 
| IDs dos chunks	    | modulo__chunk_NNNN	| arquivo_slug__chunk_NNNN  | 
| Espaço de distância	| Inner Product	| Cosine nativo (hnsw:space: cosine)    | 
| Score	                | Similaridade direta	| 1 - (distancia / 2)   |    

**Configuração:**

```python
chroma_client = chromadb.PersistentClient(path=str(bs.get_chroma_path()))
collection = chroma_client.get_or_create_collection(
    name='agent_contexts',
    metadata={'hnsw:space': 'cosine'}
)
```

**Metadados por chunk:**

```python
{
    'modulo'         : 'EAI_07_GenAI_e_LLM',
    'modulo_prefixo' : 'EAI_07',      # usado nos filtros where ($eq)
    'titulo'         : '5.8. Formato DSML do DeepSeek (detalhado)',
    'arquivo'        : 'EAI_07_GenAI_e_LLM/02_Modelos_e_APIs/AGENT_CONTEXT.md',
}
```

**Query Expansion com consciência de histórico:**

* expandir_query(pergunta, historico=None) — aceita últimas trocas

* LLM decide se a pergunta é CONTINUAÇÃO (resolve pronomes) ou INDEPENDENTE (ignora histórico)

* Evita contaminação entre módulos diferentes

**Operadores WHERE suportados:**

* ✅ $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin

* ❌ $contains — só funciona em where_document

**Utilitários:**

* inspecionar_colecao() — chunks por módulo

* atualizar_modulo(base, 'EAI_07') — upsert incremental

* resetar_banco(confirmar=True) — apaga e reconstrói

**Bibliotecas:** `chromadb`, `sentence-transformers`, `openai`, `dotenv`

---

### 06_rag_avancado_langchain.ipynb

Mesmo banco ChromaDB, reescrito com **LangChain 1.x (LCEL)**.

**Objetivo didático:** mostrar como o LangChain abstrai vectorstore, embeddings,
LLM e histórico.

** Breaking changes 0.x → 1.x:**

| Removido (0.x)	| Substituto (1.x)  | 
|---|---|
| langchain.memory.ConversationBufferWindowMemory	| langchain_community.chat_message_histories.ChatMessageHistory | 
| langchain.chains.ConversationalRetrievalChain	| LCEL: prompt / llm / StrOutputParser()| 
| langchain.prompts	| langchain_core.prompts    | 
| langchain.schema (mensagens)	| langchain_core.messages   | 

**Equivalências ChromaDB puro ↔ LangChain:**

| Componente	| ChromaDB puro	| LangChain 1.x | 
|---|---|---|
| Vectorstore	| PersistentClient + collection	| Chroma(persist_directory=...) | 
| Embeddings	| SentenceTransformer.encode()	| HuggingFaceEmbeddings | 
| Busca	| collection.query()	| vectorstore.similarity_search_with_score()    | 
| Filtro	| where={...}	| filter={...} (mesma sintaxe)  | 
| LLM	| openai.OpenAI()	| ChatOpenAI    | 
| Pipeline	| loop manual	| LCEL: prompt / llm / StrOutputParser()    | 
| Histórico	| lista self.historico	| ChatMessageHistory + RunnableWithMessageHistory   | 

**Imports corretos:**

```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
```

**LCEL:**

```python
# Query Expansion
expansion_chain = PromptTemplate.from_template("...{pergunta}...") | llm | StrOutputParser()
resultado = expansion_chain.invoke({'pergunta': pergunta, 'ctx_bloco': ctx})
```

**Histórico:**

```python
rag_chain = rag_prompt | llm | StrOutputParser()
chain_com_hist = RunnableWithMessageHistory(
    rag_chain, get_historico,
    input_messages_key='pergunta',
    history_messages_key='historico',
)
resposta = chain_com_hist.invoke(
    {'pergunta': p, 'contexto': ctx},
    config={'configurable': {'session_id': 'sessao_01'}},
)
```

**Armadilha descoberta:**

* Versão inicial de responder_simples() não chamava expandir_query() antes da busca

* Resultado: "Qual projeto classificou obras de arte?" retornava chunks de MNIST

* Solução: sempre passar por expansion + reranking

**Bibliotecas:** `langchain* (5 pacotes)`, `chromadb`, `dotenv`

---

### 07_rag_codigo_especializado.ipynb

RAG especializado em código-fonte com índice híbrido.

**Chunking por AST:**

* Usa ast.parse() para extrair FunctionDef, AsyncFunctionDef, ClassDef

* Cada função/classe vira 1 chunk completo

* Metadados: tipo_chunk, assinatura, docstring, arquivo, linhas

* Fallback: arquivo inteiro como chunk de módulo

**Índice híbrido:**

* Mesmo FAISS recebe: tipo='codigo' (AST) e tipo='doc' (AGENT_CONTEXT.md)

* Filtro pós-busca por tipo sem reindexar

* Cache: data/cache/indice_codigo.pkl

**BM25 from scratch:**

```python
class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        ...
    def buscar(self, query, top_k=20) -> list[tuple[int, float]]:
        ...
```

* Sem dependências externas (usa re, math, Counter)

* IDF: log((N - df + 0.5) / (df + 0.5) + 1)

**Busca híbrida:**

* score_final = α × score_semântico + (1-α) × score_bm25

* Ambos normalizados para [0, 1] antes de combinar

* α = 0.7 padrão para código

* Guia: nomes exatos → 0.4-0.5 | conceitos → 0.8-1.0 | geral → 0.6-0.7

**Classe AssistenteCodigoRAG:**

* Herda padrão do AssistenteRAG

* Parâmetros: alfa, top_k, filtro_tipo ('codigo' | 'doc' | None)

**Bibliotecas:** `ast`, `faiss`, `sentence-transformers`, `openai`, `pickle`

---

### 08_rag_com_llamaindex.ipynb

RAG com LlamaIndex — terceiro framework do submódulo.

**Conceitos:**

* `Document` — unidade de dados de entrada (1 por `AGENT_CONTEXT.md`)

* `Node` — unidade indexável (LlamaIndex divide automaticamente)

* `VectorStoreIndex` — estrutura que armazena Nodes + embeddings

* `QueryEngine` — pipeline pronto (retriever + synthesizer + LLM)

**Configuração:**

```python
llm = OpenAILike(
    model=os.getenv('LLM_MODEL', 'deepseek-chat'),
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    api_base='https://api.deepseek.com/v1',
    is_chat_model=True,
)
embed_model = HuggingFaceEmbedding(model_name='all-MiniLM-L6-v2')

Settings.llm = llm
Settings.embed_model = embed_model
Settings.chunk_size = 512
```

**Construção:**

```python
index = VectorStoreIndex.from_documents(documentos, show_progress=True)
query_engine = index.as_query_engine(similarity_top_k=5, response_mode="compact")
resposta = query_engine.query("O que é DSML?")
```

**Persistência:**

* `data/llama_index/` (separado do `chroma_db/`)

* `index.storage_context.persist`(persist_dir=...)

* `Recarga`: load_index_from_storage(StorageContext.from_defaults(...))

`response_mode`:

| Modo	| Chamadas LLM	| Custo | 
|---|---|---|
| `simple_summarize`	| 1	| Baixo | 
| `compact` (padrão)	| ~5-6	| Alto  | 
| `refine`	| ~5-6	| Alto  | 
| `tree_summarize`	| ~3-4	| Médio | 


**Resultados:**

* Tempo: 3-5.7s por query (depende do response_mode)

* Qualidade equivalente à v2/v3 do assistente

**Bibliotecas:** `llama-index`, `llama-index-embeddings-huggingface`, `llama-index-llms-openai-like`

---

### 09_avaliacao_de_rag.ipynb

Avaliação sistemática do RAG com 4 métricas.

**As 4 métricas** (implementadas com LLM-as-judge):

| Métrica	| O que mede	| Foco    | 
|---|---|---|
| Faithfulness	| A resposta é fiel ao contexto?	| Geração   | 
| Answer Relevance	| A resposta responde à pergunta?	   | Geração    | 
| Context Precision	| Os chunks recuperados são relevantes?	| Retrieval   | 
| Context Recall	| O contexto cobre o necessário?	| Retrieval   | 

**Padrão de implementação (aprendido no `03_Prompt_Engineering`):**

* System prompt de auditor

* Estrutura explícita: `TAREFA`:, `FORMATO`:

* Exemplo concreto do JSON

* `max_tokens=600` + fallback para vazio

**Funções:** 

* `avaliar_json(system, prompt, max_tokens=600)` — helper

* `metrica_faithfulness(pergunta, contexto, resposta)`

* `metrica_answer_relevance(pergunta, resposta)`

* `metrica_context_precision(pergunta, chunks)`

* `metrica_context_recall(contexto, resposta_esperada)`

**Dataset de teste** — 5 perguntas com respostas esperadas (ground truth)

**Motor de RAG** — importa a v2 do assistente via importlib.util

**Resultados obtidos** (execução real):

| Pergunta	| Faithfulness	| Relevance	| Precision	| Recall    | 
|---|---|---|---|---|
| DSML	| 10	| 10	| 6	| 10    | 
| Quantização	| 0	| 10	| 0	| 0 | 
| Atenção causal	| 1	| 10	| 0	| 0 | 
| Top-k vs top-p	| 9	| 10	| 4	| 10    | 
| Trocar provider	| 6	| 10	| 7	| 2 | 
| **Média**	| **5.20**	| **10.00**	| **3.40**	| **4.40**  | 

**Análise:**

* `relevance` sempre 10 → prompt do avaliador está permissivo

* `precision` baixa → retrieval traz ruído (problema de chunking, não de busca)

* `faithfulness` e `recall` caem juntos → quando o contexto não cobre, o LLM inventa

**Frameworks mencionados (teórico):**

* **RAGAS** — o mais usado para RAG

* **DeepEval** — suite geral

* **TruLens** — observabilidade + avaliação

* **LangSmith** — tracing + avaliação (LangChain)

**Bibliotecas:** `shared.llm_factory`, `openai`, `matplotlib`, `pandas`, `importlib`

---

### 10_reranking_e_hybrid_search.ipynb

Reranking com cross-encoder + busca híbrida.

**Cross-encoder:**

* Modelo: cross-encoder/ms-marco-MiniLM-L-6-v2 (~80MB)

* Recebe (pergunta, chunk) juntos → score de relevância

* Mais lento que bi-encoder, mas mais preciso

**Estratégia em 2 etapas:**

* Bi-encoder: pega top-20 (rápido)

* Cross-encoder: reranqueia top-20 → top-5 (lento mas preciso)

**BM25 (reimplementado):**

* Mesma classe do notebook 07

* k1=1.5, b=0.75

* Construído sobre os 1.707 chunks do ChromaDB

**Busca híbrida:**

```python
score_final = α × score_vetorial + (1-α) × score_bm25
```

* α=0.7 (padrão)

**3 modos testados:**

1. Puro (baseline) — busca vetorial pura

2. + Rerank — vetorial → cross-encoder

3. + Híbrido + Rerank — híbrido → cross-encoder

**Resultados obtidos (execução real):**

| Pergunta	| Puro	| Rerank	| Híbrido |
|---|---|---|---| 
| DSML	| 2.0	| 2.0	| 2.0 | 
| Quantização	| 0.0	| 0.0	| 2.0 | 
| Atenção causal	| 0.0	| 0.0	| 0.0 | 
| Top-k vs top-p	| 0.0	| 0.0	| 0.0 | 
| Trocar provider	| 5.0	| 4.0	| 7.0 | 
| **Média**	| **1.40**	| **1.20**	| **2.20**  | 

**Análise honesta (documentada no próprio notebook):**

* **Reranking** não melhorou — reordena mas não adiciona. Se os 5 chunks são ruins, reordenar não resolve.

* **Híbrido** melhorou em 2 casos (quantização, trocar provider) — BM25 captura nomes exatos.

* **Perguntas** em 0 têm característica comum: seções com muitos tópicos juntos (FAQ).

* **Causa raiz:** chunking, não retrieval.

**Bibliotecas:** `sentence-transformers (CrossEncoder)`, `chromadb`, `openai`, `matplotlib`, `pandas`, `numpy`

---

## ARQUITETURA SHARED

**`shared/llm_factory.py`**

Abstração de provider — usada por todos os notebooks.

**Funções:**

* `chat(prompt, system=None, temperature=None, max_tokens=None) -> str`

* `chat_stream(prompt, system=None, ...)` — gerador

* `get_provider_info() -> dict` — provider, model, temperature, max_tokens

**Provider controlado pelo .env:** `LLM_PROVIDER`, `LLM_MODEL`, `DEEPSEEK_API_KEY`

**Implementações:**

* `deepseek`, `openai`, `ollama` → via `openai.OpenAI()` com base_url diferente

* `anthropic` → `SDK próprio`

**`shared/bootstrap.py`**

Resolução de raiz e caminhos canônicos.

**Funções:**

* `bs.setup()` — configura sys.path para a raiz

* `bs.get_project_root()` — raiz do projetão

* `bs.get_data_root()` — data/ centralizado

* `bs.get_cache_path()` — data/cache/

* `bs.get_chroma_path()` — data/chroma_db/

* `bs.get_historico_path()` — data/historico/

* `bs.get_finetune_path()` — data/finetune/

**`shared/tool_runner.py`**

Function calling com tratamento de DSML. Usado pelos notebooks que fazem tool calling
(do `02_Modelos_e_APIs` e `EAI_09`).

**Estrutura de chunk (padrão unificado)**

```python
{
    'chunk_busca'   : str,   # texto curto enriquecido (embedding + BM25)
    'chunk_contexto': str,   # texto completo (enviado ao LLM)
    'titulo'        : str,   # título da seção ou nome da função
    'modulo'        : str,   # nome completo: 'EAI_07_GenAI_e_LLM'
    'modulo_prefixo': str,   # prefixo: 'EAI_07' (usado em filtros where)
    'tipo'          : str,   # 'doc' | 'codigo'
    'tipo_chunk'    : str,   # 'seção' | 'função' | 'classe' | 'módulo'
    'arquivo'       : str,   # caminho relativo ao PROJETO_BASE
    'assinatura'    : str,   # def/class (código) ou ''
    'docstring'     : str,   # docstring extraída (código) ou ''
    'linhas'        : tuple, # (linha_ini, linha_fim) no arquivo fonte
}
```

---

## PADRÕES DE CÓDIGO

**ChromaDB puro (notebooks 05, 07)**

```python
import chromadb
import shared.bootstrap as bs

chroma_client = chromadb.PersistentClient(path=str(bs.get_chroma_path()))
collection = chroma_client.get_or_create_collection(
    name='agent_contexts',
    metadata={'hnsw:space': 'cosine'}
)

# Busca com filtro
resultados = collection.query(
    query_embeddings=emb_q.tolist(),
    n_results=top_k,
    where={'modulo_prefixo': {'$eq': 'EAI_07'}},
    include=['documents', 'metadatas', 'distances']
)
```

**LangChain 1.x (notebook 06)**

```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

embedding_function = HuggingFaceEmbeddings(
    model_name='all-MiniLM-L6-v2',
    encode_kwargs={'normalize_embeddings': True}
)
llm = ChatOpenAI(model='deepseek-chat', api_key=..., base_url='https://api.deepseek.com')
vectorstore = Chroma(
    collection_name='agent_contexts',
    embedding_function=embedding_function,
    persist_directory=str(bs.get_chroma_path()),
)

# Busca
pares = vectorstore.similarity_search_with_score(
    query, k=5, filter={'modulo_prefixo': {'$eq': 'EAI_07'}}
)
for doc, dist in pares:
    score = 1.0 - (dist / 2.0)
    contexto = doc.metadata.get('_contexto', doc.page_content)

# LCEL
chain = ChatPromptTemplate.from_messages([...]) | llm | StrOutputParser()
resposta = chain.invoke({'pergunta': p, 'contexto': ctx})
```

**LlamaIndex (notebook 08)**

```python
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike

Settings.llm = OpenAILike(
    model='deepseek-chat',
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    api_base='https://api.deepseek.com/v1',
    is_chat_model=True,
)
Settings.embed_model = HuggingFaceEmbedding(model_name='all-MiniLM-L6-v2')

documentos = [Document(text=conteudo, metadata={...}) for ...]
index = VectorStoreIndex.from_documents(documentos)
query_engine = index.as_query_engine(similarity_top_k=5)
resposta = query_engine.query("...")
FAISS (notebooks 01-04)
python
import faiss
import numpy as np

embs = modelo_emb.encode(textos, normalize_embeddings=True).astype(np.float32)
indice = faiss.IndexFlatIP(embs.shape[1])
indice.add(embs)

# Busca
emb_q = modelo_emb.encode([query], normalize_embeddings=True).astype(np.float32)
scores, pos = indice.search(emb_q, top_k)
```

---

## LIMITAÇÕES CONHECIDAS

Seção honesta sobre o estado atual do RAG do projetão.

**1. `precision` baixa (0-7 no teste do notebook 09)**
Sintoma: o retrieval traz o chunk certo no top 1, mas os outros 4 chunks são ruins.
Exemplo (pergunta DSML): chunk correto com score 0.82, os 4 seguintes com score 0.75-0.76
mas conteúdo irrelevante.

Causa: o chunking atual corta em qualquer heading (#) e guarda apenas
150 palavras no `chunk_busca`. Resultado: chunks pequenos, com embedding diluído.

**2. `relevance` sempre 10 no teste do notebook 09**
Sintoma: todas as 5 perguntas tiveram `relevance = 10`.

Causa: o prompt da `metrica_answer_relevance` está permissivo — pergunta se a
resposta "aborda o tema", e quase sempre aborda.

Ajuste futuro: prompt mais rigoroso — "a resposta contém a informação específica
que a pergunta pede? Ou apenas tangencia o tema?"

**3. FAQ com 20 perguntas num só chunk**
Sintoma: perguntas cujas respostas estão na FAQ (`## 10. PERGUNTAS FREQUENTES`)
têm `precision = 0`.

Causa: o chunk da FAQ tem 20 perguntas juntas. O embedding fica genérico e não
captura nenhuma pergunta específica.

Ajuste futuro: quebrar a FAQ em chunks menores (1-3 perguntas por chunk).

**4. Reranking não melhora quando o pool já é ruim**
Sintoma: reranking com cross-encoder não melhorou o precision no notebook 10.

**Causa:** o cross-encoder **reordena**, não adiciona. Se os 5 chunks são ruins,
reordenar não resolve.

**Quando funciona:** quando o top-20 tem chunks bons mas mal rankeados.

**Ordem de intervenção recomendada**

```text
1. CHUNKING  ← maior impacto (mudar chunk_por_secao, aumentar resumo)
2. RETRIEVAL ← filtro por módulo, hybrid search
3. RERANKING ← último ajuste (ganho marginal quando pool é ruim)
```

**O que NÃO está documentado como problema**

* ✅ O retrieval em si funciona — o chunk certo está sempre no top-1 ou top-3.

* ✅ O LLM usa o contexto — quando o contexto é bom, a resposta é fiel.

* ✅ O BM25 funciona — híbrido melhorou precision em 2 dos 5 casos.

* ✅ O cross-encoder funciona — só não tem o que fazer quando o pool é ruim.

---

## DESCOBERTAS DE TESTES

Achados durante os testes do assistente com o RAG real.

**1. Modelo deepseek-v4-flash retornava vazio**

**Sintoma:** todas as chamadas ao LLM retornavam `""` com `finish_reason="length"`.

**Causa:** o modelo `deepseek-v4-flash` (não-oficial) gastava todos os tokens em
raciocínio interno antes de gerar resposta. Com `max_tokens=120` (query expansion),
consumia tudo pensando.

**Solução:** trocar para `deepseek-chat` no `.env`.

**Confirmação:** `teste_rapido.py` mostrou Resposta: `''` | `Finish reason: 'length'.`

**2. Caminhos hardcoded quebravam após centralização**

**Sintoma:** 
`[Errno 2] No such file or directory: '.../Assistente_Tecnico_IA/data/historico/v2_historico_global.json'`

**Causa:** o `assistente.py` da v2/v3 usava `_HERE.parent / 'data' / 'chroma_db'`,
mas os dados foram centralizados em `Especialista_em_AI_New/data/`.

**Solução:** trocar por `bs.get_chroma_path()` e `bs.get_historico_path()`.

**Padrão do projetão:** dados gerados → `data/` centralizado; dados de entrada →
`data/` local do projeto.

**3. EAI_07 não estava indexado**

**Sintoma:** o assistente não respondia perguntas sobre o `EAI_07` (`DSML`, `PromptTemplate`).

**Causa:** o `indexar_projeto()` tem uma proteção:

```python
if collection.count() > 0 and not force:
    print('Banco já populado. Pulando indexação.')
    return
```

Se o banco já tinha chunks (do `EAI_00` a `EAI_06`), os `AGENT_CONTEXT.md` do
`EAI_07` criados depois nunca foram indexados.

**Solução:** apagar `data/chroma_db/` e reindexar com `force=True`.

**4. `chromadb 0.5.0` tem bug `object of type 'int' has no len()`**

**Sintoma:** `Chroma(...)` falhava ao abrir a collection.

**Causa:** bug conhecido do `chromadb 0.5.0` ao ler metadados de collections criadas
em versões diferentes.

**Solução:** apagar `data/chroma_db/` e reindexar com a versão atual. Recomendação
**oficial:** usar `chromadb >= 1.5.3`.

**5. Query expansion vazia quebrava a busca**

**Sintoma:** `_expandir_query()` retornava `""`, e a busca usava query vazia,
trazendo chunks absurdos (`EAI_05`, `EAI_06`).

**Causa:** o modelo `deepseek-v4-flash` retornava vazio (ver descoberta #1).

**Solução em 2 partes:**

Trocar o modelo para `deepseek-chat`.

Adicionar fallback na `_expandir_query()`:

```python
expandida = chain.invoke(...)
if not expandida or len(expandida.strip()) < 5:
    return pergunta
return expandida
```

## FAQ

**Q: Por que `IndexFlatIP` e não `IndexFlatL2`?**
A: Com embeddings normalizados, produto interno (IP) = cosine similarity. `IndexFlatIP`
é mais rápido e o resultado é equivalente.

**Q: Por que separar `chunk_busca` de `chunk_contexto`?**
A: chunk_busca é curto e enriquecido para melhorar o recall do embedding.
`chunk_contexto` é completo para o LLM ter contexto suficiente.

**Q: Por que BM25 from scratch e não biblioteca?**
A: Evita adicionar dependência (`rank_bm25`, `elasticsearch`). A implementação cobre
o caso de uso completo em ~50 linhas.

**Q: Qual α usar na busca híbrida?**
A: 0.7 para uso geral. Reduzir para 0.4-0.5 quando a query tem nomes exatos.
Aumentar para 0.9+ para perguntas conceituais.

**Q: Os notebooks são independentes?**
A: Cada notebook copia as funções necessárias do anterior para ser executável
isoladamente. O cache em disco é o único estado compartilhado.

**Q: Qual a diferença entre `05_rag_avancado_chromadb` e `06_rag_avancado_langchain`?**
A: Mesmo banco ChromaDB em disco. A diferença é a camada de código: o LangChain usa
abstrações do framework (`Chroma`, `HuggingFaceEmbeddings`, `ChatOpenAI`, `LCEL`,
`RunnableWithMessageHistory`) em vez de chamar ChromaDB e OpenAI diretamente.

**Q: O banco chroma_db é compartilhado entre `05`, `06` e o assistente?**
A: Sim. Todos apontam para `data/chroma_db` com `collection_name='agent_contexts'`.
`add_texts()` com IDs fixos faz upsert, não duplica.

**Q: Por que usar LangChain 1.x?**
A: LangChain 0.x está descontinuado. Na 1.x, `langchain.memory` e `langchain.chains`
foram removidos. Substitutos: `ChatMessageHistory + RunnableWithMessageHistory`
e `LCEL` (`prompt | llm | parser`).

**Q: Qual a diferença entre chromadb puro, LangChain e LlamaIndex?**
A:

**chromadb puro:** controle total, código explícito, melhor para produção.

**LangChain:** abstração média, bom para pipelines complexos com chains/tools.

**LlamaIndex:** abstração alta, foco em RAG, melhor para prototipagem rápida.

**Q: Por que o `precision` do RAG é baixo?**
A: Problema de chunking, não de retrieval. Os chunks são pequenos (`~150 palavras`)
e o chunking corta em qualquer `#`, fragmentando sub-tópicos. O retrieval traz o
chunk certo no top-1, mas os outros 4 são ruído.

**Q: Por que a `relevance` sempre dá 10?**
A: O prompt do avaliador está permissivo. Pergunta se a resposta "aborda o tema" —
quase sempre aborda. Ajuste futuro: prompt mais rigoroso.

**Q: O que é `data/llama_index/`?**
A: Índice separado do LlamaIndex (notebook 08), em `data/llama_index/`. Não
conflita com o `data/chroma_db/` do assistente.

**Q: O que é `data/cache/indice_rag.pkl`?**
A: Cache FAISS em pickle usado pelos notebooks `03` e `04`. Recarrega em <1s vs ~67s
para reconstruir.

**Q: O modelo `deepseek-v4-flash` funciona?**
A: Não. Ele gasta todos os tokens em raciocínio interno e retorna `""` com
`finish_reason="length"`. Use `deepseek-chat` ou `deepseek-reasoner`.

**Q: Qual a diferença entre faithfulness e `answer_relevance`?**
A: `Faithfulness` mede se a resposta é fiel ao contexto (não inventou fatos).
`Answer Relevance` mede se a resposta responde à pergunta (não fugiu do tema).
Uma resposta pode ser relevante mas infiel (responde à pergunta com fatos inventados).

**Q: Quando usar `context_precision` vs `context_recall`?**
A: `Context Precision` mede se os chunks recuperados são relevantes (evita
ruído). `Context Recall` mede se o contexto cobre tudo que a resposta esperada
precisa. Precision alta + recall baixo = contexto enxuto mas incompleto.

**Q: Reranking sempre melhora o RAG?**
A: Não. Reranking reordena, não adiciona chunks. Se o top-20 já é ruim,
reordenar não resolve. Funciona quando há chunks bons mas mal rankeados.

**Q: Por que o híbrido (BM25 + vetorial) melhora em alguns casos?**
A: BM25 captura nomes exatos que o embedding perde. Ex: `LLM_PROVIDER`, `quantização`,
`chat_stream`. Quando a query tem termos técnicos específicos, o híbrido ganha.

**Q: Como adicionar um módulo novo ao índice?**
A: `atualizar_modulo(PROJETO_BASE, 'EAI_XX'`) faz upsert incremental só do módulo.
Ou `indexar_projeto(PROJETO_BASE, collection, force=True)` reindexa tudo.

**Q: O `AGENT_CONTEXT.md` foi indexado depois de editado?**
A: Só se você rodar atualizar_modulo() ou `indexar_projeto(force=True)`. O
`indexar_projeto()` tem proteção que pula se o banco já está populado.

**Q: Como avaliar se o RAG melhorou?**
A: Rodar o `09_avaliacao_de_rag.ipynb` antes e depois. Comparar as 4 métricas
(faithfulness, relevance, precision, recall). Aumento em precision indica melhor
retrieval; aumento em faithfulness indica melhor geração.

---

## TAGS DE BUSCA

`#rag #retrieval-augmented-generation #busca-semantica #embeddings`
`#sentence-transformers #all-MiniLM-L6-v2 #faiss #IndexFlatIP`
`#cosine-similarity #chromadb #PersistentClient #upsert #hnsw`
`#langchain #lcel #RunnableWithMessageHistory #ChatMessageHistory`
`#llamaindex #VectorStoreIndex #QueryEngine #OpenAILike`
`#chunking #chunk-por-secao #chunk-busca #chunk-contexto #enriquecimento`
`#ast #FunctionDef #ClassDef #chunking-por-ast`
`#bm25 #busca-hibrida #score-hibrido #alpha #cross-encoder`
`#ms-marco-MiniLM #reranking #query-expansion #historico`
`#avaliacao #faithfulness #answer-relevance #context-precision`
`#context-recall #ragas #deepeval #trulens #langsmith`
`#llm-as-judge #metricas-rag #precision-baixa #chunking-fragmentado`
`#deepseek #deepseek-chat #deepseek-v4-flash #modelo-invalido`
`#bootstrap #caminhos-centralizados #data-centralizado`
`#eai-07 #04-rag #submodulo-rag`
`#indice-codigo #indice-hibrido #shared-llm-factory`

---

**Versão:** `2.0`
**Módulo pai:** `EAI_07_GenAI_e_LLM`
**Submódulo:** `04_RAG`
**Última atualização:** `Outubro 2026`

---