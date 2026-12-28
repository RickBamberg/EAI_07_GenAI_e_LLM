# Chatbot RAG — Documentação

**Projeto do** `EAI_07_GenAI_e_LLM`

Chatbot que responde perguntas sobre o projetão ESPECIALISTA_EM_IA, usando
os `AGENT_CONTEXT.md` como base de conhecimento via RAG.

---

## 🎯 O que faz

- Recebe uma pergunta
- Busca os trechos mais relevantes no ChromaDB
- Gera resposta com DeepSeek, usando o contexto recuperado
- Cita as fontes (módulo + título)
- Mantém histórico de conversa

---

## 📂 Estrutura

Chatbot_RAG_Documentacao/  
├── AGENT_CONTEXT.md ← contexto para RAG 
├── README.md ← este arquivo  
├── requirements.txt  
├── app.py ← Streamlit  
├── chatbot_lib.py ← lógica (RAG + LLM)  
├── notebook/  
│ └── chatbot_rag.ipynb ← prototipagem  
└── data/  
├── chroma_db/ ← banco vetorial local  
└── historico.json ← histórico persistido    


---

## 🚀 Como executar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Configurar .env (raiz do projetão)

```env
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
```

### 3. Indexar os documentos (primeira vez)

No notebook notebook/chatbot_rag.ipynb, rodar a célula de indexação.
Ou via Python:

```python
from chatbot_lib import ChatbotRAG
bot = ChatbotRAG()
bot.indexar()
```

### 4. Rodar o app

```bash
streamlit run app.py
```

Abrir `http://localhost:8501`.

---

# 💡 Como funciona

[Indexação — uma vez]  
35 AGENT_CONTEXT.md → chunks → embeddings → ChromaDB local  

[Busca — a cada pergunta]  
Pergunta → embedding → busca no ChromaDB → top-K chunks  
                                                ↓  
                        chunks + pergunta + histórico → DeepSeek → resposta  

---

## ⚠️ Limitações

* Só indexa `AGENT_CONTEXT.md` — não indexa código (`.py`, `.ipynb`)

* Não usa tools (function calling) — só geração de texto

* Sem autenticação — é local

* Sem GPU — CLIP/Whisper não são usados aqui

Para um sistema mais completo (com Docker, FastAPI, monitoramento),
ver `EAI_10_MLOps_LLMOps_AgentOps/Projetos/Assistente_Tecnico_IA/`.

---

## 📖 Referências

* `ChromaDB`

* `Sentence Transformers`

* `Streamlit`

---
