# 01 — Fundamentos de LLMs

Este submódulo constrói a **base teórica e prática** necessária para entender
como Large Language Models (LLMs) funcionam por dentro, antes de usá-los via API.

É o ponto de partida do `EAI_07_GenAI_e_LLM`: aqui você **implementa** atenção,
tokenização, arquitetura Transformer, amostragem e quantização — tudo em Python,
rodando localmente.

---

## 🎯 Objetivo de aprendizado

Ao final deste submódulo, você será capaz de:

- Explicar e implementar **self-attention** e **multi-head attention** do zero.
- Entender os principais **algoritmos de tokenização** (BPE, WordPiece, SentencePiece).
- Conhecer a **arquitetura Transformer** completa (encoder, decoder, positional encoding).
- Controlar **parâmetros de decodificação** (`temperature`, `top_k`, `top_p`, penalidades).
- Entender **quantização** (FP32 → INT8/INT4) e quando aplicá-la.

---

## 📚 Notebooks

| # | Notebook | O que cobre |
|---|---|---|
| 01 | `01_attention_mecanismo.ipynb` | Q/K/V, scaled dot-product, multi-head attention, atenção causal, visualização de pesos |
| 02 | `02_tokenizacao.ipynb` | BPE, WordPiece, SentencePiece, tokens especiais, tokenização em PT-BR e jurídica |
| 03 | `03_transformers_basico.ipynb` | Arquitetura Transformer completa, positional encoding, self-attention didática |
| 04 | `04_amostragem_e_decodificacao.ipynb` | `temperature`, `top_k`, `top_p`, `repetition_penalty`, gráficos da distribuição |
| 05 | `05_quantizacao_conceitos.ipynb` | FP32/FP16/INT8/INT4, quantização afim, dynamic quantization, panorama de técnicas |

---

## ⚙️ Pré-requisitos

- Python 3.10+
- `torch`, `transformers`, `matplotlib`, `huggingface_hub`
- Não é necessário GPU — os notebooks `04` e `05` rodam em **CPU**.

---

## 🚀 Como executar

Os notebooks usam o **bootstrap padrão** do projetão. A primeira célula de cada
notebook localiza a raiz do projeto e carrega o `.env`:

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
## Modelo padrão

Os notebooks 04 e 05 usam o Qwen/Qwen2.5-0.5B-Instruct, carregado
via transformers e rodando em CPU. O download é feito automaticamente na
primeira execução (célula de verificação de cache).

---

## 📖 Recursos recomendados

* Paper original: Attention Is All You Need (Vaswani et al., 2017)

* Documentação Hugging Face Transformers: https://huggingface.co/docs/transformers

* Documentação PyTorch: https://pytorch.org/docs

---

## 📄 Arquivo 2: `EAI_07_GenAI_e_LLM/01_Fundamentos_LLM/AGENT_CONTEXT.md`

```markdown
# AGENT_CONTEXT.md — EAI_07 / 01_Fundamentos_LLM

> **Propósito**: Contexto estruturado para o Assistente Técnico responder
> questões sobre este submódulo via RAG.
> **Última atualização**: Março 2026
> **Versão**: 2.0
> **Modelo padrão do submódulo**: Qwen/Qwen2.5-0.5B-Instruct (CPU)
```

---

## 1. RESUMO EXECUTIVO

**Submódulo**: `01_Fundamentos_LLM`
**Módulo pai**: `EAI_07_GenAI_e_LLM`
**Papel no projetão**: Base teórica e prática de LLMs. É o alicerce conceitual
para todos os submódulos seguintes (`02_Modelos_e_APIs`, `03_Prompt_Engineering`,
`04_RAG`, `05_Fine_Tuning`, `06_Multimodal`).
**Notebooks**: 5 no total — 3 migrados do projeto antigo (`01`, `02`, `03`)
e 2 novos (`04`, `05`).
**Origem dos migrados**: `EAI_05_NLP_com_Transformers` (projeto antigo).

---

## 2. ESTRUTURA DE ARQUIVOS

01_Fundamentos_LLM/
├── AGENT_CONTEXT.md [este arquivo]
├── README.md [versão humana]
├── 01_attention_mecanismo.ipynb [Q/K/V, self-attention, multi-head]
├── 02_tokenizacao.ipynb [BPE, WordPiece, tokens especiais]
├── 03_transformers_basico.ipynb [arquitetura Transformer completa]
├── 04_amostragem_e_decodificacao.ipynb [temperature, top_k, top_p] [NOVO]
└── 05_quantizacao_conceitos.ipynb [FP32→INT4, quantização afim] [NOVO]


---

## 3. GLOSSÁRIO PT/EN

Mapeamento de termos em português e inglês. Usado para o retriever encontrar
conteúdo independentemente do idioma da pergunta.

| Português | Inglês |
|---|---|
| atenção | attention |
| autoatenção | self-attention |
| atenção multicabeça | multi-head attention |
| atenção causal | causal attention / masked attention |
| consulta | query (Q) |
| chave | key (K) |
| valor | value (V) |
| tokenização | tokenization |
| tokenizador | tokenizer |
| subpalavra | subword |
| vocabulário | vocabulary |
| incorporação / embedding | embedding |
| codificador | encoder |
| decodificador | decoder |
| codificação posicional | positional encoding |
| quantização | quantization |
| quantização dinâmica | dynamic quantization |
| quantização pós-treino | post-training quantization (PTQ) |
| quantização afim | affine quantization |
| escala | scale |
| ponto zero | zero-point |
| amostragem | sampling |
| decodificação | decoding |
| decodificação gulosa | greedy decoding |
| amostragem por núcleo | nucleus sampling (top-p) |
| temperatura | temperature |
| penalidade de repetição | repetition penalty |
| busca em feixe | beam search |
| janela de contexto | context window |
| cabeça | head |
| dimensão do modelo | model dimension (d_model) |
| dimensão das chaves | key dimension (d_k) |

---

## 4. NOTEBOOKS — CONTEXTO DETALHADO

### 4.1. `01_attention_mecanismo.ipynb`

**Conceitos implementados**:
- Mecanismo de atenção scaled dot-product
- Queries (Q), Keys (K), Values (V)
- Self-attention implementada do zero (`SelfAttentionFromScratch`)
- Atenção causal / masked (`CausalSelfAttention`)
- Multi-head attention (`MultiHeadAttentionFromScratch`)
- Visualização de pesos de atenção com matplotlib e plotly
- Otimização para GPU com 2 GB de VRAM
- Aplicação a textos jurídicos

**Fórmula central**:

Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V


**Multi-head attention**:

MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O

head_i = Attention(Q·W_Q_i, K·W_K_i, V·W_V_i)


**Classes implementadas**:
- `SimpleSelfAttention` (versão didática inicial)
- `SelfAttentionFromScratch` (versão completa com dropout e máscara)
- `CausalSelfAttention` (com máscara triangular)
- `MultiHeadAttentionFromScratch` (multi-head completa)
- `OptimizedAttention` (versão com float16 e projeção QKV combinada)
- `Exercise1Attention` (esqueleto para exercício)

**Parâmetros importantes**:
- `embed_size` / `d_model`: dimensão do modelo (ex: 512, 768, 4096)
- `num_heads` / `h`: número de cabeças
- `head_dim` / `d_k`: `embed_size // num_heads`
- `scale`: `√d_k` — fator de escala para estabilidade numérica

**Bibliotecas**: `torch`, `torch.nn`, `torch.nn.functional`, `numpy`, `pandas`,
`matplotlib`, `seaborn`, `plotly`, `transformers`

**Armadilhas mencionadas**:
- Sem o fator `1/√d_k`, o produto escalar explode em dimensões altas,
  causando gradientes minúsculos após o softmax.
- Atenção causal é obrigatória em decoders (GPT, LLaMA, Qwen).
- Matriz de atenção cresce O(n²) em memória — limita o tamanho da sequência.

---

### 4.2. `02_tokenizacao.ipynb`

**Conceitos implementados**:
- Tokenização por caractere, palavra e subpalavra
- Byte-Pair Encoding (BPE) implementado do zero (`BPETokenizerDemo`)
- Comparação prática entre tokenizadores reais (BERTimbau, GPT-2, T5, LLaMA)
- Tokens especiais: `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, `[MASK]`
- Desafios da tokenização em português (acentos, contrações, hífens)
- Tokenização jurídica especializada (`TokenizadorJuridico`)
- Vocabulário jurídico personalizado (`VocabularioJuridico`)
- Otimização de memória para GPU de 2 GB

**Algoritmos cobertos**:
| Algoritmo | Modelos | Característica |
|---|---|---|
| BPE | GPT, LLaMA, Qwen | Começa em caracteres, funde pares frequentes |
| WordPiece | BERT, DistilBERT | Similar ao BPE, critério diferente |
| SentencePiece | T5, ALBERT | Independente de linguagem, trata texto raw |

**Fato importante para custo de API**:
- Em português, **1 palavra ≈ 1.3 tokens** (mais que em inglês).
- `max_tokens` nas APIs refere-se a **tokens**, não palavras.
- Fórmula de custo: `custo = tokens / 1_000_000 × preço_por_milhão`.

**Classes implementadas**:
- `BPETokenizerDemo` (BPE didático com merges)
- `TokenizadorJuridico` (pré-processamento e regex para textos jurídicos)
- `VocabularioJuridico` (vocabulário customizado para o domínio jurídico)

**Bibliotecas**: `transformers`, `torch`, `numpy`, `pandas`, `matplotlib`,
`seaborn`, `re`, `collections`, `IPython.display`

---

### 4.3. `03_transformers_basico.ipynb`

**Conceitos implementados**:
- Arquitetura Transformer completa (encoder + decoder)
- Self-attention didática (`SimpleSelfAttention`)
- Tokenização com diferentes modelos
- Comparação de arquiteturas (encoder-only, decoder-only, encoder-decoder)
- Introdução a modelos Hugging Face (`microsoft/phi-2`)
- Exercício: `SimpleMultiHeadAttention` (esqueleto)

**Arquitetura (visão geral)**:

Input → Embedding + Positional Encoding
→ [Encoder Block × N]
→ Multi-Head Self-Attention → Add & Norm
→ Feed-Forward → Add & Norm
→ [Decoder Block × N]
→ Masked Multi-Head Attention → Add & Norm
→ Cross-Attention (com encoder) → Add & Norm
→ Feed-Forward → Add & Norm
→ Linear + Softmax → Output

**Positional Encoding**:


**Tipos de modelo**:
| Modelo | Tipo | Uso principal |
|---|---|---|
| BERT | Encoder only | Classificação, embeddings |
| GPT | Decoder only | Geração de texto |
| T5 | Encoder-Decoder | Tradução, sumarização |
| LLaMA | Decoder only | Geração, chat |
| Qwen | Decoder only | Geração, chat |
| DeepSeek | Decoder only | Geração, chat, raciocínio |
| Claude | Decoder only | Geração, chat, raciocínio |
| Phi-2 | Decoder only | Geração (modelo pequeno) |

**Classes implementadas**:
- `SimpleSelfAttention` (versão básica com Q/K/V via `nn.Linear`)
- `SimpleMultiHeadAttention` (esqueleto de exercício)

**Bibliotecas**: `torch`, `torch.nn`, `numpy`, `matplotlib`, `transformers`

---

### 4.4. `04_amostragem_e_decodificacao.ipynb` [NOVO]

**Conceitos implementados**:
- Greedy decoding (`do_sample=False`)
- Temperature (escala dos logits antes do softmax)
- Top-k sampling (truncamento fixo)
- Top-p / nucleus sampling (truncamento adaptativo)
- Penalidades: `repetition_penalty`, `no_repeat_ngram_size`
- Visualização da distribuição de probabilidades antes/depois dos cortes

**Parâmetros de geração cobertos**:
| Parâmetro | Efeito | Valores típicos |
|---|---|---|
| `do_sample` | Ativa amostragem aleatória | `True` / `False` |
| `temperature` | Achata ou afia a distribuição | 0.0 a 2.0 |
| `top_k` | Mantém os k tokens mais prováveis | 5, 20, 100 |
| `top_p` | Mantém o menor conjunto com prob. acumulada ≥ p | 0.5, 0.9, 0.95 |
| `repetition_penalty` | Penaliza tokens já gerados | 1.0 a 1.5 |
| `no_repeat_ngram_size` | Proíbe repetir n-gramas | 2, 3, 4 |
| `max_new_tokens` | Número máximo de tokens a gerar | 20 a 200 |

**Helpers implementados**:

```python
def format_prompt(prompt: str) -> str:
    """Aplica o chat template do Qwen (Instruct)."""

def gerar(prompt: str, max_new_tokens: int = 60, **kwargs) -> str:
    """Gera texto a partir de um prompt em PT-BR."""

def proximos_tokens(prompt: str, top_n: int = 20, temperature: float = 1.0):
    """Retorna top-N (token, prob) do próximo token."""

def top_k_manual(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Zera todos os logits exceto os k maiores."""

def top_p_manual(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Mantém o menor conjunto de tokens cuja prob acumulada >= p."""
```

### Modelo usado: Qwen/Qwen2.5-0.5B-Instruct (CPU, torch.float32).

### Gráficos produzidos:

- Distribuição top-15 tokens para temperature = 0.3, 1.0, 2.0

- Comparação de saídas com temperature = 0.1, 0.7, 1.5

### Tabela de recomendação (embutida no notebook):

| Tarefa					| temperature	| top_p	| top_k	| Penalidades				| 
|---------------------------|---------------|-------|-------|---------------------------|
| Código / matemática		| 0.0–0.2		| 1.0	| —		| —							| 
| Extração / classificação	| 0.0			| 1.0	| —		| —							| 
| Chat geral				| 0.7			| 0.9	| —		| —							| 
| Escrita criativa			| 0.9–1.2		| 0.95	| —		| repetition_penalty=1.1	| 
| Brainstorm				| 1.0–1.3		| 0.95	| —		| —							| 
| Tradução					| 0.3			| 1.0	| —		| —							| 

**Bibliotecas:** torch, transformers, huggingface_hub, matplotlib,
pathlib, dotenv, shared.bootstrap

---

## 4.5. 05_quantizacao_conceitos.ipynb [NOVO]

###Conceitos implementados:

* Por que quantizar (memória, custo, latência)

* Tipos numéricos: FP32, FP16, BF16, INT8, INT4

* Quantização afim: escala + zero-point

* Implementação "na mão" (quantize_affine, dequantize_affine)

* Dynamic quantization com PyTorch (roda em CPU)

* Medição de erro de reconstrução

* Comparação de tamanho em disco FP32 vs INT8

* Panorama de técnicas: PTQ, QAT, GPTQ, AWQ, GGUF, QLoRA

**Fórmulas:**

Quantização:
q = round(x / scale) + zero_point

Desquantização:
x̂ = (q - zero_point) × scale

Escala:
scale = (x_max - x_min) / (q_max - q_min)

Zero-point:
zero_point = round(q_min - x_min / scale)

### Tamanhos de memória (modelo Qwen2.5-0.5B, ~494M params):

| Precisão		| Bytes/param	| Tamanho	| 
|---------------|---------------|-----------|
| FP32			| 4				| ~1.98 GB	| 
| FP16 / BF16	| 2				| ~0.99 GB	| 
| INT8			| 1				| ~0.49 GB	| 
| INT4			| 0.5			| ~0.25 GB	| 

**Funções implementadas:**

```python
def quantize_affine(x: torch.Tensor, n_bits: int = 8):
    """Quantização afim simétrica (zero_point=0) para n_bits."""

def dequantize_affine(q: torch.Tensor, scale: float):
    """Reconstrói o tensor float a partir do inteiro."""

def tamanho_em_mb(m) -> float:
    """Mede o tamanho serializado de um modelo."""
´´´

**Técnica aplicada no modelo real:**

* torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)

* Funciona em CPU, sem GPU, sem calibration.

* Reduz tamanho do modelo em disco significativamente.

**Panorama de técnicas:**

| Técnica				| Quando			| Precisa GPU?	| 
|-----------------------|-------------------|---------------|
| Dynamic quantization	| Inferência		| Não			| 
| PTQ					| Pós-treino		| Depende		| 
| QAT					| Durante treino	| Sim			| 
| GPTQ					| Pós-treino		| Sim			| 
| AWQ					| Pós-treino		| Sim			| 
| GGUF / llama.cpp		| Pós-treino		| Não (CPU)		| 
| QLoRA					| Fine-tuning		| Sim			| 

**Conexão com outros módulos:**

* QLoRA será aprofundado em 05_Fine_Tuning/04_lora_e_qlora.ipynb.

**Bibliotecas:** torch, torch.nn, transformers, huggingface_hub,
matplotlib, numpy, copy, io, pathlib, dotenv, shared.bootstrap

---

## 5. TABELAS DE DECISÃO

### 5.1. Qual parâmetro de decodificação usar?

| Situação					| do_sample	| temperature	| top_p	| Penalidades				| 
|---------------------------|-----------|---------------|-------|---------------------------|
| Código / matemática		| False		| —				| —		| —							| 
| Classificação / extração	| False		| —				| —		| —							| 
| Chat geral				| True		| 0.7			| 0.9	| —							| 
| Escrita criativa			| True		| 0.9–1.2		| 0.95	| repetition_penalty=1.1	| 
| Brainstorm				| True		| 1.0–1.3		| 0.95	| —							| 
| Tradução					| True		| 0.3			| 1.0	| —							|

### 5.2. Quando quantizar?

| Situação									| Técnica recomendada	| 
|-------------------------------------------|-----------------------|
| Rodar LLM em CPU, sem setup complexo		| Dynamic quantization	| 
| Servir LLM em GPU com boa qualidade		| GPTQ ou AWQ			| 
| Fine-tuning de LLM grande em GPU única	| QLoRA					| 
| Rodar LLM localmente no laptop			| GGUF (llama.cpp)		| 
| Máxima qualidade sem restrição de memória	| FP16 / BF16 			|

---

## 6. ERROS COMUNS / ARMADILHAS

1. top_k não existe na API da DeepSeek. A API da DeepSeek expõe
temperature e top_p, mas não top_k. OpenAI também não. top_k
só está disponível em modelos locais via transformers.

2. float16 em CPU é mais lento que float32. Para rodar em CPU,
use torch.float32. float16 só compensa em GPU com suporte a half.

3. Modelos Instruct exigem apply_chat_template. Sem aplicar o template,
o Qwen2.5-Instruct (e qualquer modelo Instruct) gera texto degradado.

4. dynamic quantization não acelera em GPU. É uma técnica para CPU.
Em GPU, o ganho vem de GPTQ/AWQ/FP16.

5. Matriz de atenção cresce O(n²). Com seq_length alto, a memória
explode. Limite prático para GPU 2 GB: ~512 tokens.

6. max_tokens é sobre tokens, não palavras. Em português,
1 palavra ≈ 1.3 tokens. Calcule custo com base em tokens.

7. Sem o fator 1/√d_k na atenção, o softmax satura. Os gradientes
ficam minúsculos e o treino não converge.

---

## 7. O QUE NÃO ESTÁ AQUI

Para evitar alucinação do agente RAG, listamos explicitamente o que não
pertence a este submódulo:

* Uso de APIs de LLM (DeepSeek, OpenAI, Anthropic) → 02_Modelos_e_APIs

* Prompt engineering (few-shot, chain-of-thought) → 03_Prompt_Engineering

* RAG (embeddings, ChromaDB, chunking) → 04_RAG

* Fine-tuning (LoRA, QLoRA, datasets) → 05_Fine_Tuning

* Modelos multimodais (visão, áudio) → 06_Multimodal

* Agentes e MCP → EAI_09_Agentes_e_MCP

* MLOps / LLMOps → EAI_10_MLOps_LLMOps_AgentOps

* Harness engineering → EAI_11_Harness_Engineering

---

## 8. CONEXÕES COM OUTROS SUBMÓDULOS

→ 02_Modelos_e_APIs:

* Os parâmetros de decodificação (temperature, top_p) aprendidos no 04
são usados diretamente nas chamadas de API.

* O roteamento multi-provider usa o conceito de "provider" (DeepSeek, OpenAI, etc.).

→ 03_Prompt_Engineering:

* O chat template aplicado no 04 (apply_chat_template) é a base do
versionamento de prompts no 03.

* Prompt injection e defesas pressupõem conhecimento de tokenização.

→ 04_RAG:

* Embeddings usados no RAG vêm do encoder do Transformer (02 e 03).

* sentence-transformers usa BERT (encoder only).

* Quantização (05) pode ser aplicada ao modelo de embedding para economizar memória.

→ 05_Fine_Tuning:

* QLoRA (fine-tuning eficiente) usa quantização 4-bit do modelo base.

* O conceito de quantização afim é pré-requisito para entender QLoRA.

→ 06_Multimodal:

* Modelos vision-language usam a mesma arquitetura Transformer com
embeddings de imagem projetados no espaço de texto.

---

## 9. PERGUNTAS FREQUENTES

**Q: O que é self-attention?**
A: Mecanismo que permite cada token "olhar" para todos os outros tokens da
sequência e ponderar sua importância. É calculado como
softmax(Q·Kᵀ / √d_k) · V, onde Q, K, V são projeções lineares da entrada.

**Q: Por que dividir por √d_k na atenção?**
A: Para estabilidade numérica. Sem o fator, o produto escalar Q·Kᵀ cresce
com a dimensão d_k, fazendo o softmax saturar (valores próximos de 0 ou 1)
e os gradientes ficarem minúsculos.

**Q: Qual a diferença entre encoder e decoder?**
A: Encoder processa a entrada inteira de uma vez (bidirecional) — bom para
classificação e embeddings. Decoder gera token por token, vendo apenas os
anteriores (causal) — usado em GPT, LLaMA, Qwen.

**Q: O que é atenção causal?**
A: Máscara triangular que impede o decoder de "ver o futuro". Na posição i,
o token só pode atender às posições 0..i. Essencial para geração autoregressiva.

**Q: O que é multi-head attention?**
A: Múltiplas "cabeças" de atenção rodando em paralelo, cada uma com sua própria
projeção de Q, K, V. Cada cabeça aprende a focar em um tipo diferente de relação
(sintática, semântica, posicional).

**Q: O que é tokenização por subpalavras?**
A: Divisão do texto em unidades menores que palavras, mas maiores que caracteres.
Equilibra vocabulário pequeno com capacidade de representar palavras novas.

**Q: Qual a diferença entre BPE, WordPiece e SentencePiece?**
A: BPE funde pares frequentes de caracteres (GPT, LLaMA). WordPiece usa
critério de probabilidade (BERT). SentencePiece trata texto como bytes raw,
independente de idioma (T5, ALBERT).

**Q: Em português, quantos tokens tem uma palavra?**
A: Em média, 1.3 tokens por palavra. Isso é importante para estimar custo
de API, já que o preço é por token.

**Q: O que é temperature?**
A: Parâmetro que divide os logits antes do softmax. T < 1 afia a distribuição
(mais conservador). T > 1 achata (mais aleatório/criativo). T = 0 equivale
a greedy decoding.

**Q: Qual a diferença entre top-k e top-p?**
A: top_k mantém os k tokens mais prováveis (número fixo). top_p
(nucleus) mantém o menor conjunto cuja probabilidade acumulada ≥ p
(tamanho adaptativo).

**Q: Quando usar greedy vs amostragem?**
A: Greedy (do_sample=False) para tarefas determinísticas: código, matemática,
extração. Amostragem (do_sample=True) para tarefas criativas: chat, escrita,
brainstorm.

**Q: O que é quantização?**
A: Redução da precisão numérica dos pesos (FP32 → INT8, por exemplo) para
diminuir memória e, às vezes, acelerar inferência. Sempre é um trade-off
entre tamanho e qualidade.

**Q: O que é quantização afim?**
A: Mapeamento linear entre float e inteiro usando scale e zero_point:
q = round(x / scale) + zero_point. O zero_point garante que o zero real
seja representável em inteiro.

**Q: Quantização reduz a qualidade do modelo?**
A: Sim, sempre há perda. Em modelos grandes (70B+) a perda é mínima. Em
modelos pequenos (0.5B), o impacto é mais visível. Depende da técnica e do
número de bits.

**Q: Posso rodar quantização em CPU?**
A: Sim, com dynamic quantization do PyTorch. GPTQ, AWQ e bitsandbytes
exigem GPU. GGUF/llama.cpp roda em CPU, mas é outro runtime.

**Q: O que é QLoRA?**
A: Técnica de fine-tuning que quantiza o modelo base para 4-bit e treina
apenas adapters LoRA. Permite fine-tuning de LLMs grandes em GPUs modestas.
Aprofundado em 05_Fine_Tuning/04_lora_e_qlora.ipynb.

**Q: Por que usar apply_chat_template em modelos Instruct?**
A: Modelos Instruct foram treinados com um formato específico de conversa
(com marcadores de role/user/assistant). Sem aplicar o template, o modelo
recebe texto "cru" e gera saídas degradadas.

**Q: O que é context window?**
A: Número máximo de tokens que o modelo processa de uma vez. DeepSeek: 64k.
Claude: 200k. Qwen2.5-0.5B: 32k. Ultrapassar esse limite exige truncamento
ou chunking.

---

## 10. TAGS DE BUSCA

#attention #self-attention #multi-head-attention #causal-attention
#tokenizacao #tokenization #bpe #wordpiece #sentencepiece
#transformer #encoder #decoder #positional-encoding
#amostragem #sampling #decodificacao #decoding #greedy
#temperature #top-k #top-p #nucleus-sampling #repetition-penalty
#quantizacao #quantization #int8 #int4 #fp16 #bf16
#quantizacao-afim #dynamic-quantization #ptq #qat #gptq #awq
#gguf #qlora #llm-fundamentos #eai-07 #fundamentos-llm
#qwen #qwen2.5 #transformers #huggingface #pytorch 

---

**Versão:** 2.0
**Módulo pai:** EAI_07_GenAI_e_LLM
**Submódulo:** 01_Fundamentos_LLM
**Última atualização:** Março 2026

---
