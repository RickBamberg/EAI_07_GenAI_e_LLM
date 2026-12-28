# AGENT_CONTEXT — Chatbot_RAG_Documentacao
# Projeto do EAI_07_GenAI_e_LLM

---

## IDENTIFICAÇÃO

- **Projeto**: `Chatbot_RAG_Documentacao`
- **Módulo pai**: `EAI_07_GenAI_e_LLM`
- **Tipo**: Chatbot RAG para consultar os `AGENT_CONTEXT.md` do projetão
- **Ambiente**: `esp_ai` (Python 3.11)
- **Interface**: Streamlit
- **LLM**: DeepSeek (via `shared/llm_factory.py`)
- **Banco vetorial**: ChromaDB local (`data/chroma_db/`)

---

## VISÃO GERAL

Chatbot que responde perguntas sobre o projetão ESPECIALISTA_EM_IA.

**Fluxo**:
1. Indexação: 35 `AGENT_CONTEXT.md` → chunks → embeddings → ChromaDB
2. Busca: pergunta → embedding → busca no ChromaDB → top-K chunks
3. Geração: chunks + pergunta + histórico → DeepSeek → resposta
4. Retorno: `{resposta, fontes, tempo_busca, tempo_geracao}`

**Diferenciais**:
- Cita fontes (módulo + título + score)
- Mantém histórico (últimas 20 mensagens)
- Filtro por módulo (opcional, no sidebar)
- Interface Streamlit com chat

---

## ARQUIVOS

| Arquivo | Função |
|---|---|
| `chatbot_lib.py` | Lógica: `ChatbotRAG`, `buscar()`, `perguntar()`, `indexar()` |
| `app.py` | Interface Streamlit |
| `notebook/chatbot_rag.ipynb` | Prototipagem |
| `requirements.txt` | Dependências |
| `data/chroma_db/` | Banco vetorial |
| `data/historico.json` | Histórico persistido |

---

## PADRÕES DE CÓDIGO

### Uso da classe `ChatbotRAG`

```python
from chatbot_lib import ChatbotRAG

bot = ChatbotRAG(top_k=5, filtro_modulo=None)
bot.carregar_historico()
bot.indexar()  # só na primeira vez

resultado = bot.perguntar("O que é RAG?")
print(resultado['resposta'])
print(resultado['fontes'])
bot.salvar_historico()
```

### Indexação

```python
bot.indexar(force=False)   # pula se já populado
bot.indexar(force=True)    # força reindexação
```

### Configurações

```python
bot.top_k = 8                  # mais chunks por busca
bot.filtro_modulo = 'EAI_07_GenAI_e_LLM'   # só o EAI_07
bot.limpar_historico()         # apaga memória + disco
```

---

## LIMITAÇÕES CONHECIDAS

1. Só indexa `AGENT_CONTEXT.md` — não indexa código.

2. Sem tool calling — o LLM não pode executar funções.

3. Sem autenticação — interface local.

4. `DEVICE = 'cpu'` — SentenceTransformer forçado em CPU.

5. Pode recuperar chunks de outros módulos — o retrieval semântico prioriza similaridade, não módulo. Solução: usar `filtro_modulo`.

---

## FAQ

**Q: O que é o Chatbot RAG?**
A: Chatbot que responde perguntas sobre o projetão, usando RAG (ChromaDB + DeepSeek).

**Q: Qual o banco vetorial?**
A: ChromaDB local, em `data/chroma_db/`. Separado do banco do `Assistente_Tecnico_IA` (que é do `EAI_10`).

**Q: Quantos chunks?**
A: 35 `AGENT_CONTEXT.md` → ~500 chunks (depende da reindexação).

**Q: Como rodar o app?**
A: streamlit run `app.py` (depois de instalar `requirements.txt`).

**Q: Por que o chatbot recuperou chunks do EAI_10 quando perguntei "O que é RAG?"**
A: Porque o retrieval semântico prioriza similaridade, não módulo. O chunk do `EAI_10` (que descreve o RAG em ação) tem mais similaridade com "O que é RAG?" do que o do `EAI_07/04_RAG`. Para forçar, use `filtro_modulo='EAI_07_GenAI_e_LLM'`.

**Q: Como adicionar um novo `AGENT_CONTEXT.md`?**
A: Rodar `bot.indexar(force=True)` (ou `force=False` se já tiver indexado).

**Q: Onde fica o histórico?**
A: `data/historico.json` (local do projeto).

---

## TAGS DE BUSCA

`#chatbot #rag #chromadb #streamlit #sentence-transformers`
`#deepseek #llm-factory #agent-context #projeto-eai07`
`#chatbot-rag-documentacao #rag-local`

---
