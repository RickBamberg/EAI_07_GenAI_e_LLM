# Classificador Multimodal

**Projeto do** `EAI_07_GenAI_e_LLM`

Classifica, busca e descreve imagens usando **CLIP** e **BLIP**.

---

## 🎯 O que faz

3 modos:

| Modo | O que faz | Modelo |
|---|---|---|
| **Classificar** | Dado imagem + categorias, retorna a mais provável (zero-shot) | CLIP |
| **Buscar** | Dada imagem, encontra similares na base indexada | CLIP |
| **Descrever** | Dada imagem, gera legenda textual | BLIP |

---

## 📂 Estrutura

Classificador_Multimodal/  
├── AGENT_CONTEXT.md  
├── README.md  
├── requirements.txt  
├── app.py ← Streamlit  
├── classificador_lib.py ← lógica  
├── notebook/  
│ └── classificador_multimodal.ipynb  
└── data/ ← dados de entrada (opcional)  

---

## 🚀 Como executar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Rodar o app

```bash
streamlit run app.py
```

Abrir `http://localhost:8501`.

---

## 💡 Como funciona

**Classificação (zero-shot)**

```text
Imagem → CLIP image encoder → embedding
Categorias → CLIP text encoder → embeddings
                                       ↓
                          Compara com similaridade
                                       ↓
                          Categoria mais provável
```

**Busca por similaridade**

```text
Imagem query → CLIP image encoder → embedding
                                       ↓
                          Compara com base indexada
                                       ↓
                          Top-K imagens similares
```

**Descrição**

```text
Imagem → BLIP → legenda textual
```

---

## ⚠️ Limitações

* **CLIP é inglês-cêntrico** — categorias em inglês funcionam melhor.
Em português, termos simples (ex: "um cachorro") funcionam bem.

* **CPU only** — a GeForce 930M não é suportada.

* **Tempo:** ~3-5s para classificar + descrever uma imagem.

* **Base de busca limitada** — só 6 imagens indexadas por padrão.

---

## 📖 Referências

* CLIP — `OpenAI`

* BLIP — `Salesforce`

* `Streamlit`

---