# Gerador de Resumos

**Projeto do** `EAI_07_GenAI_e_LLM`

Recebe um texto longo e produz resumos em **3 níveis** (curto, médio, longo)
com **3 técnicas de prompt engineering** (zero-shot, few-shot, CoT).

---

## 🎯 O que faz

- Aceita **texto colado** ou **upload de arquivo** (`.txt`, `.pdf`)
- Resume em **3 níveis**: curto (1 parágrafo), médio (3 parágrafos), longo (~1 página)
- Aplica **3 técnicas**: zero-shot, few-shot, CoT
- Pode **comparar as 3 técnicas** lado a lado
- **Técnica automática** por nível (curto → zero-shot, médio → few-shot, longo → CoT)

---

## 📂 Estrutura

Gerador_de_Resumos/  
├── AGENT_CONTEXT.md  
├── README.md  
├── requirements.txt  
├── app.py ← Streamlit  
├── gerador_lib.py ← lógica  
├── notebook/  
│ └── gerador_resumos.ipynb  
└── data/ ← dados de entrada (opcional)  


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

### 3. Rodar o app

```bash
streamlit run app.py
```

Abrir `http://localhost:8501`.

---

## 💡 Como funciona

**3 níveis**

| Nível	| Tamanho	| Técnica automática    | 
|---|---|---|
| Curto	| 1 parágrafo (~100 palavras)	| zero-shot | 
| Médio	| 3 parágrafos (~300 palavras)	| few-shot  | 
| Longo	| ~1 página (~800 palavras)	| CoT   | 

**3 técnicas**

| Técnica	| Como funciona	| Tempo | 
|---|---|---|
| Zero-shot	| Instrução direta	| ~3s | 
| Few-shot	| Exemplos antes do texto	| ~3s | 
| CoT	| Pede passo a passo antes	| ~4-5s   | 

---

## ⚠️ Limitações

* PDFs escaneados (imagem) não funcionam — pdfplumber só extrai texto.

* CoT gasta mais tokens (gera análise + resumo).

* Few-shot com exemplos curtos tende a gerar resumos curtos.

---

## 📖 Referências

* `Prompt Engineering Guide`

* `Streamlit`

* `pdfplumber`

---