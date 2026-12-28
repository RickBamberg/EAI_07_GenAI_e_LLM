# 04 — Fine-Tuning de LLMs

**Submódulo de** `EAI_07_GenAI_e_LLM`  
**Ambiente:** `esp_ai` (Python 3.11)

---

## O que você vai aprender

Fine-tuning é o processo de continuar o treinamento de um modelo pré-treinado
em um dataset específico. O resultado é um modelo especializado que conhece
profundamente um domínio — no nosso caso, o conteúdo técnico do curso
Especialista em IA.

Este submódulo cobre o ciclo completo em **6 notebooks**:

| # | Notebook | Foco |
|---|---|---|
| 01 | `01_preparacao_dados.ipynb` | Gerar dataset sintético Q&A a partir dos AGENT_CONTEXT.md |
| 02 | `02_fine_tuning_deepseek.ipynb` | Registro do erro — DeepSeek **não suporta fine-tuning via API** |
| 03 | `03_fine_tuning_openai.ipynb` | Demo conceitual — requer `OPENAI_API_KEY` com créditos |
| 04 | `04_lora_e_qlora.ipynb` | LoRA em CPU (adapters salvos em ~1 MB) |
| 05 | `05_fine_tuning_local_hf.ipynb` | Full fine-tuning com `Trainer` do Hugging Face |
| 06 | `06_avaliacao_pos_finetuning.ipynb` | LLM-as-judge + BLEU + adesão ao formato |

---

## ⚠️ Limitação importante: DeepSeek não suporta fine-tuning via API

A DeepSeek API é compatível com OpenAI **apenas para inferência** (chat
completions). Os endpoints de fine-tuning (`/files`, `/fine_tuning/jobs`)
**não existem** na DeepSeek — qualquer chamada retorna erro 404.

| Tarefa | Provider usado | Motivo |
|---|---|---|
| Geração do dataset | DeepSeek ✅ | É inferência normal |
| Fine-tuning gerenciado | OpenAI ⚠️ | Único provider com suporte |
| Fine-tuning local | Hugging Face + PEFT ✅ | Roda em CPU ou GPU |

O notebook `02_fine_tuning_deepseek.ipynb` foi mantido como **registro
do problema** — não funciona, mas documenta a limitação.

---

## 🎯 Lições aprendidas neste submódulo

**Praticamente nada deu o resultado esperado** — e isso é didático.
Este submódulo mostra **como é fine-tuning na vida real** com recursos
limitados, não como fazer fine-tuning que funciona.

### O que **não** funcionou

| Problema | Causa |
|---|---|
| `02_fine_tuning_deepseek` | DeepSeek não tem `/files` nem `/fine_tuning/jobs` |
| `03_fine_tuning_openai` | Requer créditos pagos na OpenAI |
| `04_lora_e_qlora` | Modelo base (GPT-2 PT) não é Instruct + poucos dados |
| `05_fine_tuning_local_hf` | Idem — nenhum modelo ficou bom |
| QLoRA | `bitsandbytes` exige GPU CUDA (esta máquina não tem) |

### O que **funcionou** (apesar de tudo)

- ✅ O **fluxo completo** de fine-tuning foi demonstrado
- ✅ A **diferença LoRA vs Full FT** ficou clara (1 MB vs 480 MB)
- ✅ O **sinal de aprendizado** do LoRA apareceu (BLEU **2.5× melhor** que o base)
- ✅ A **avaliação sistemática** revelou o que o "olho" não via
- ✅ O **LLM-as-judge** confirmou que os modelos são ruins (80% de empate)

---

## 🚀 Roadmap: como fazer fine-tuning que funciona

Se você quiser retomar o fine-tuning em um projeto **sério**, o caminho é:

### 1. Modelo base adequado

Sempre usar um modelo **Instruct** (já treinado para responder perguntas):

| Modelo | Parâmetros | Uso |
|---|---|---|
| `Qwen2.5-0.5B-Instruct` | 494M | CPU ou GPU modesta |
| `TinyLlama-1.1B-Chat` | 1.1B | GPU 4-8 GB |
| `Llama-3.2-1B-Instruct` | 1.2B | GPU 8 GB |
| `Qwen2.5-7B-Instruct` | 7B | GPU 16+ GB |
| `Llama-3.1-8B-Instruct` | 8B | GPU 24+ GB |

**Evitar**: GPT-2, BERT, modelos "base" sem fine-tuning instruct.

### 2. Dataset maior

| Tamanho | Resultado esperado |
|---|---|
| 100 exemplos | ❌ Não funciona |
| 1.000 exemplos | ⚠️ Começa a funcionar |
| **5.000+ exemplos** | ✅ Funciona bem |
| 10.000+ | ✅ Robusto |

O dataset atual tem **3.474 pares** (`qa_gerado.jsonl`) — é um ponto de partida,
mas ideal seria **dobrar ou triplicar** com dados reais.

### 3. Mais épocas e hiperparâmetros ajustados

| Parâmetro | 100 exemplos | 3.000+ exemplos |
|---|---|---|
| `epochs` | 1 | **3-5** |
| `learning_rate` (LoRA) | 5e-4 | **1e-4 - 2e-4** |
| `batch_size` | 4 | 16-32 |
| `warmup_steps` | 0 | 100-500 |
| `gradient_accumulation` | 2 | 4-8 |

### 4. GPU (local ou nuvem)

| Ambiente | Modelo viável | Custo |
|---|---|---|
| **GPU local** (≥ 8 GB) | Qwen2.5-1.5B com QLoRA | Grátis |
| **Google Colab (T4)** | Qwen2.5-7B com QLoRA | ~$10/mês |
| **RunPod / Vast.ai** | Qwen2.5-7B com LoRA | $0.20-0.50/hora |
| **Together AI / Fireworks** | Qwen2.5-72B com LoRA | ~$5-50 por job |
| **OpenAI API** | gpt-4o-mini | ~$5-15 por job |

### 5. Dataset de qualidade

- Filtrar pares ruins (baixo BLEU com o chunk original)
- Aumentar diversidade de estilos
- Balancear módulos (o `EAI_04` tem 294 chunks, o `EAI_00` tem 17)
- Incluir **negativos** (perguntas fora do escopo do projeto)

### 6. Avaliação contínua

- **Métricas objetivas** (BLEU, ROUGE, formato) durante o treino
- **LLM-as-judge** com juiz **diferente** do modelo avaliado
- **Human-in-the-loop** para amostra final

---

## Pré-requisitos

- Ambiente `esp_ai` ativo
- Submódulo `04_RAG` concluído (os `AGENT_CONTEXT.md` são o corpus)
- Para o notebook `03`: `OPENAI_API_KEY` no `.env` com créditos

---

## Arquivos gerados

data/finetune/  
├── qa_gerado.jsonl ← cache bruto dos pares Q&A (3.474 pares)  
├── train.jsonl ← dataset de treino (3.131 exemplos)  
├── val.jsonl ← dataset de validação (343 exemplos)  
├── lora_adapter/ ← adapters LoRA (notebook 04, ~1 MB) 
├── full_ft_output/ ← checkpoints do Trainer (notebook 05)  
└── job_ids.json ← IDs de jobs remotos (se OpenAI) 


> **Nota**: o modelo full FT do notebook `05` **não é salvo permanentemente**
> (seria ~480 MB sem utilidade prática). O tamanho é medido com `TemporaryDirectory`.

---

## Conceitos-chave

**Synthetic data generation** — Usar um LLM para criar exemplos de treinamento a partir de documentos existentes.

**Formato JSONL para fine-tuning** — Cada linha é um exemplo com `messages` (system/user/assistant).

**Split estratificado** — Garantir que todos os módulos aparecem nos splits de treino e validação.

**LoRA** — Treina apenas adapters pequenos (~1% dos parâmetros). Salva em ~1 MB.

**QLoRA** — LoRA + quantização 4-bit. Exige GPU CUDA.

**Full fine-tuning** — Treina todos os parâmetros. Salva em ~480 MB (para GPT-2 small).

**LLM-as-judge** — Usar um LLM para avaliar automaticamente qual resposta é melhor.

**BLEU** — Métrica de similaridade lexical entre resposta e referência.

**Adesão ao formato** — Verifica se a resposta tem tamanho mínimo e não é lixo.

---

## Referências

- [OpenAI Fine-tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
- [Hugging Face — Fine-tuning](https://huggingface.co/docs/transformers/training)
- [PEFT — Parameter-Efficient Fine-Tuning](https://huggingface.co/docs/peft)
- [LoRA: Low-Rank Adaptation (paper)](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning (paper)](https://arxiv.org/abs/2305.14314)
- [Unsloth — Fine-tuning local eficiente](https://github.com/unslothai/unsloth)

---
