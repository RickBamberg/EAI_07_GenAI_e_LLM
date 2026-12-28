# AGENT_CONTEXT — 04_Fine_Tuning (Submódulo de EAI_07_GenAI_e_LLM — para uso por agentes de IA)

---

## IDENTIFICAÇÃO

- **Submódulo**: `04_Fine_Tuning`
...
---

## IDENTIFICAÇÃO

- **Submódulo**: `04_Fine_Tuning`
- **Módulo pai**: `EAI_07_GenAI_e_LLM`
- **Ambiente**: `esp_ai` (Python 3.11, conda)
- **Dependências**: `openai`, `transformers`, `datasets`, `peft`, `accelerate`, `python-dotenv`, `torch`, `matplotlib`, `pandas`
- **Device**: CPU only (sem GPU CUDA)

---

## VISÃO GERAL

Fine-tuning supervisionado usando synthetic data gerada a partir dos
`AGENT_CONTEXT.md` do projeto. O submódulo tem **6 notebooks** que cobrem:

1. **Preparação de dados** — geração do dataset (`01`)
2. **Fine-tuning gerenciado** — via API (`02` DeepSeek falhou, `03` OpenAI demo)
3. **Fine-tuning local** — LoRA (`04`) e full FT (`05`)
4. **Avaliação** — LLM-as-judge + BLEU (`06`)

**Limitação central**: DeepSeek **não suporta fine-tuning via API**. O dataset
gerado é compatível com OpenAI, Together AI, Fireworks AI, Azure OpenAI, ou
com fine-tuning local.

---

## LIMITAÇÕES CONHECIDAS

### 1. DeepSeek não suporta fine-tuning via API

- A API `api.deepseek.com` é OpenAI-compatible **apenas para inferência**
- Endpoints `/files` e `/fine_tuning/jobs` retornam **404**
- O notebook `02` foi mantido como registro do erro

### 2. OpenAI requer créditos

- O notebook `03` é demo conceitual — não executável sem `OPENAI_API_KEY` com créditos

### 3. Sem GPU CUDA

- **QLoRA não roda** (`bitsandbytes` exige CUDA)
- Full FT e LoRA rodam em CPU, mas são lentos
- Modelos viáveis: `GPT-2 small` (124M)

### 4. Modelo base não é Instruct

- `pierreguillou/gpt2-small-portuguese` é **base**, não Instruct
- Não foi treinado para formato pergunta→resposta
- Resultado: respostas incoerentes mesmo após fine-tuning

### 5. Dataset pequeno para o treino

- 100 exemplos (CPU) — insuficiente para generalizar
- 1 época — não converge
- Resultado: BLEU melhorou (0.027 → 0.066), mas LLM-as-judge deu 80% de empate

### 6. Dataset completo disponível mas não usado

- O `01_preparacao_dados` gerou **3.474 pares** (`qa_gerado.jsonl`)
- Treino final: **3.131 exemplos** (`train.jsonl`) + **343 validação** (`val.jsonl`)
- Mas o treino local usou só **100 exemplos** (limitação de CPU)

---

## NOTEBOOKS

### 01_preparacao_dados.ipynb

**Objetivo**: gerar dataset sintético Q&A a partir dos `AGENT_CONTEXT.md`.

#### Pipeline
1. Coleta todos os `AGENT_CONTEXT.md` (`EAI_00` a `EAI_10`)
2. Chunking por seção (markdown)
3. Filtro: chunks ≥ 50 caracteres
4. LLM (DeepSeek) gera **3 Q&A por chunk** (direta, aplicada, técnica)
5. **Cache progressivo** em `qa_gerado.jsonl` (retoma se interrompido)
6. Conversão para formato JSONL com `messages` (system/user/assistant)
7. Validação (schema, roles, tamanho, duplicatas)
8. Split estratificado 90/10 por módulo

#### Números obtidos (execução real)
- **1.158 chunks** coletados
- **3.474 pares Q&A** gerados
- **3.131 treino** / **343 validação**
- **55 duplicatas** detectadas (avisos)
- Tempo: ~20-40 min

#### Estrutura de cada par

```json
{
  "pergunta": "...",
  "resposta": "...",
  "modulo": "EAI_XX_...",
  "titulo": "seção do AGENT_CONTEXT"
}
```

**Formato final (JSONL)**

```json
{"messages": [
  {"role": "system", "content": "Você é o Assistente Técnico..."},
  {"role": "user", "content": "<pergunta>"},
  {"role": "assistant", "content": "<resposta>"}
]}
```

**Bibliotecas**

`openai`, `pathlib`, `json`, `time`, `random`, `re`, `collections`

---

## 02_fine_tuning_deepseek.ipynb (NÃO FUNCIONA — registro)

**Objetivo:** tentar fine-tuning via DeepSeek API.

**O que acontece**

* `llm.files.create(...)` → 404 Not Found

* `llm.fine_tuning.jobs.create(...)` → 404 Not Found

**Por que**

A DeepSeek API é compatível com OpenAI apenas para inferência. Fine-tuning
gerenciado exige endpoints específicos que a DeepSeek não implementa.

**Valor didático**

Mantido como documentação do problema. Útil para quem tentar fazer o
mesmo no futuro.

**Alternativas**

* Fine-tuning local (notebooks `04`, `05`)

* Together AI / Fireworks AI — aceitam o mesmo formato JSONL

* OpenAI — se tiver créditos

---

## 03_fine_tuning_openai.ipynb (demo conceitual)

**Objetivo:** demonstrar o fluxo completo de fine-tuning gerenciado via API.

**Fluxo**

**Upload:** `llm.files.create(file, purpose='fine-tune')` → file_id

**Job:** `llm.fine_tuning.jobs.create(...)` → job_id

**Monitorar:** `llm.fine_tuning.jobs.retrieve(job_id)` em loop (60s)

**Usar:** `model=fine_tuned_model` no chat

**Avaliar:** `LLM-as-judge` (base vs ft)

**Hiperparâmetros**

* `n_epochs=3`, `batch_size='auto'`, `learning_rate_multiplier='auto'`

* Modelo base: `gpt-4o-mini`

* Custo estimado: `$5-15` por job

**Persistência de IDs**

```json
{
  "train_file_id": "file-...",
  "val_file_id": "file-...",
  "job_id": "ftjob-...",
  "fine_tuned_model": "ft:gpt-4o-mini-...:sufixo"
}
```

Permite retomar entre sessões sem refazer uploads.

**⚠️ Não executável nesta máquina**

Requer `OPENAI_API_KEY` com créditos. Mantido como referência.

**Bibliotecas**

`openai`, `json`, `time`, `pathlib`

---

## 04_lora_e_qlora.ipynb [NOVO]

**Objetivo: aplicar LoRA (Low-Rank Adaptation) em CPU.**

**Conceitos**

* LoRA: congela o modelo base, treina apenas matrizes A e B de baixa rank

* W_novo = W_original + B × A, com r << d

* QLoRA: LoRA + quantização 4-bit (exige GPU CUDA — explicado teoricamente)

**Configuração**

```python
LORA_CONFIG = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=["c_attn"],   # GPT-2: atenção
)
```

**Modelo base**

`pierreguillou/gpt2-small-portuguese (124M)`

**Treino**

* 100 exemplos do `train.jsonl`

* 1 época

* `learning_rate=5e-4` (LoRA aceita LR alto)

* `batch_size=4`, `gradient_accumulation_steps=2`

**Resultados obtidos**

* Tempo: ~3-5 min em CPU

* Adapter salvo: ~1 MB em `data/finetune/lora_adapter/`

* Qualidade: ruim (ver seção de limitações)

**Comparação: base vs +LoRA (mesma pergunta)**

| Modelo	| Resposta  | 
|---|---|
| Base	| "Mas, se você é uma pessoa boa..."    | 
| +LoRA	| "A que é aprendido? Assistente"   | 

**Por que o LoRA "não funcionou"**

| Fator	    | Impacto   | 
|---|---|
| Modelo pequeno (124M)	    | GPT-2 PT não é Instruct   | 
| Poucos exemplos (100)	    | Não generaliza    | 
| 1 época	    | Não converge  | 
| Learning rate alto (5e-4)	    | Degrada o modelo pequeno  | 

**QLoRA (não executado)**

Código comentado no notebook. Requer:

* `bitsandbytes` (exige CUDA)

* `prepare_model_for_kbit_training()`

* GPU com ≥ 4 GB VRAM

**Bibliotecas**

`transformers`, `datasets`, `peft`, `torch`

---

## 05_fine_tuning_local_hf.ipynb [NOVO]

**Objetivo:** fine-tuning completo (não LoRA) com Trainer do Hugging Face.

**Diferença vs notebook 04**

| Aspecto	| LoRA (04)	| Full FT (05)  |
|---|---|---| 
| Parâmetros treinados	| ~1%	| 100%  | 
| Tamanho em disco	| ~1 MB	| ~480 MB   | 
| Tempo (CPU)	| ~3 min	| ~6-10 min | 
| Learning rate	| 5e-4	| 5e-5  | 

**Modelo base**

`pierreguillou/gpt2-small-portuguese (mesmo do 04)`

**Treino**

* 100 exemplos, 1 época

* learning_rate=5e-5 (menor que LoRA)

* TrainingArguments com use_cpu=True

**Resultados obtidos**

* Tempo: ~5-10 min em CPU

* Modelo completo: 479.5 MB

* Comparação: 480× maior que o adapter LoRA

* Qualidade: ruim (mesmo problema do 04)

**Comparação: base vs full FT**

| Modelo	| Resposta  | 
|---|---|
| Base	| "E é aprender máquina? Ass"   | 
| +Full FT	| "Matematicamente, a função de onda é: Ass"    | 

**Salvamento**

**Não salvo permanentemente**. O tamanho é medido com `tempfile.TemporaryDirectory`:

```python
with tempfile.TemporaryDirectory() as tmpdir:
    model.save_pretrained(tmpdir)
    tamanho = sum(f.stat().st_size for f in Path(tmpdir).rglob('*') if f.is_file())
```

**Bibliotecas**

`transformers`, `datasets`, `torch`, `tempfile`

---

## 06_avaliacao_pos_finetuning.ipynb [NOVO]

**Objetivo:** avaliar o modelo fine-tunado (LoRA) vs o base com métricas objetivas.

**Métricas**

1. LLM-as-judge (DeepSeek como juiz) — par a par

2. BLEU simplificado (2-gramas) vs referência do dataset

3. Adesão ao formato — tamanho mínimo, não termina com `Assistente`:

4. Tempo de resposta

**Dataset de avaliação**

* 20 exemplos do `val.jsonl`

* Seed=42 para reprodutibilidade

**Resultados obtidos (execução real)**

**LLM-as-judge:**

| Vencedor	| Votos	| % | 
|---|---|---|
| Base	| 0	| 0%    | 
| +LoRA	| 4	| 20%   | 
| Empate	| 16	| 80%   | 

**Métricas automáticas:**

| Métrica	| Base	| +LoRA	| Vencedor  | 
|---|---|---|---|
| BLEU médio	| 0.0267	| 0.0661	| +LoRA (2.5×)  | 
| Formato OK	| 17/20	| 15/20	| Base  | 

**Interpretação**

1. 80% de empate — confirma que os dois modelos são ruins

2. LoRA venceu 4× e Base venceu 0× — sinal de que LoRA não piorou

3. BLEU 2.5× melhor para LoRA — o modelo se aproximou do dataset

4. Formato ligeiramente pior para LoRA — respostas muito curtas

**Insight principal**

**LoRA aprende o estilo antes do conteúdo**. Com poucos dados:

* ✅ Aprende formato, tom, vocabulário

* ❌ Não aprende conhecimento específico

Consistente com a literatura.

**Padrão de prompt do juiz**

Aprendido do `03_Prompt_Engineering`:

* System prompt de auditor

* Formato explícito do JSON

* Exemplo concreto

* `temperature=0.0`

**Bibliotecas**

`transformers`, `peft`, `shared.llm_factory`, `matplotlib`, `pandas`, `collections`

---

## LIÇÕES APRENDIDAS E ROADMAP

**O que não funcionou**

| Problema | Causa raiz | Status |
|---|---|---|
| `02_fine_tuning_deepseek` | DeepSeek não tem `/files` nem `/fine_tuning/jobs` | ❌ Registro do problema |
| `03_fine_tuning_openai` | Requer créditos pagos na OpenAI | ⚠️ Demo conceitual |
| `04_lora_e_qlora` | Modelo base não-Instruct + poucos dados | ✅ **Implementado (didático)** |
| `05_fine_tuning_local_hf` | Idem — nenhum modelo ficou bom | ✅ **Implementado (didático)** |
| `06_avaliacao_pos_finetuning` | BLEU 2.5× melhor, mas 80% de empate | ✅ **Implementado (didático)** |
| QLoRA | `bitsandbytes` exige GPU CUDA | ⚠️ Código comentado |
| Unsloth + LoRA | Alternativa ao `peft` (mais rápida) | 🔜 **Roadmap futuro** |

### ✅ O que **já foi implementado** (apesar das limitações)

- **`04_lora_e_qlora.ipynb`** — LoRA com `peft` em CPU:
  - Adapter salvo em `data/finetune/lora_adapter/` (~1 MB)
  - Treino de 100 exemplos, 1 época
  - Resultado: BLEU 2.5× melhor que o base (notebook `06`)

- **`05_fine_tuning_local_hf.ipynb`** — full FT com `Trainer`:
  - Modelo completo medido com `TemporaryDirectory` (479.5 MB)
  - **480× maior** que o adapter LoRA (diferença demonstrada)

- **`06_avaliacao_pos_finetuning.ipynb`** — avaliação sistemática:
  - LLM-as-judge: 80% de empate, 20% vitórias LoRA, 0% vitórias Base
  - BLEU: 0.0267 (base) → **0.0661 (LoRA)** = 2.5× melhor
  - Insight: **LoRA aprende o estilo antes do conteúdo**

**O que funcionou (apesar de tudo)**

* ✅ Fluxo completo de fine-tuning demonstrado

* ✅ Diferença LoRA vs Full FT clara (1 MB vs 480 MB)

* ✅ Sinal de aprendizado do LoRA (BLEU 2.5× melhor)

* ✅ Avaliação sistemática revelou o que o "olho" não via

* ✅ LLM-as-judge confirmou empates onde não há diferença


**Roadmap para fine-tuning "que funciona"**

**1. Modelo base adequado**

Sempre usar Instruct (já treinado para Q&A):

| Modelo	| Parâmetros	| Uso   | 
|---|---|---|
| `Qwen2.5-0.5B-Instruct`	| 494M	| CPU ou GPU modesta    | 
| `TinyLlama-1.1B-Chat`	| 1.1B	| GPU 4-8 GB    | 
| `Llama-3.2-1B-Instruct`	| 1.2B	| GPU 8 GB  | 
| `Qwen2.5-7B-Instruct`	| 7B	| GPU 16+ GB    | 

**Evitar:** GPT-2, BERT, modelos "base".

**2. Dataset maior**

| Tamanho	| Resultado | 
|---|---|
| 100 exemplos	| ❌ Não funciona   | 
| 1.000 exemplos	| ⚠️ Começa a funcionar | 
| 5.000+ exemplos	| ✅ Funciona bem   | 
| 10.000+	| ✅ Robusto    | 

Dataset atual: **3.474** pares. **Ideal:** dobrar ou triplicar com dados reais.

**3. Hiperparâmetros ajustados**

| Parâmetro	| 100 ex.	| 3.000+ ex.    | 
|---|---|---|
| `epochs`	| 1	| 3-5   | 
| `learning_rate` (LoRA)	| 5e-4	| 1e-4 - 2e-4   | 
| `batch_size`	| 4	| 16-32 | 
| `warmup_steps`	| 0	| 100-500   | 

**4. GPU (local ou nuvem)**

| Ambiente	| Modelo viável	    | Custo | 
|---|---|---|
| GPU local (≥ 8 GB)	| Qwen2.5-1.5B + QLoRA	| Grátis    | 
| Google Colab (T4)	| Qwen2.5-7B + QLoRA	| ~$10/mês  | 
| RunPod / Vast.ai	| Qwen2.5-7B + LoRA	| $0.20-0.50/h  | 
| Together AI / Fireworks	| Qwen2.5-72B + LoRA	| ~$5-50 por job    | 
| OpenAI API	| gpt-4o-mini	| ~$5-15 por job    | 

**5. Dataset de qualidade**

* Filtrar pares ruins (baixo BLEU com o chunk original)

* Aumentar diversidade de estilos

* Balancear módulos (EAI_04: 294 chunks; EAI_00: 17)

* Incluir negativos (perguntas fora do escopo)

**6. Avaliação contínua**

* Métricas objetivas (BLEU, ROUGE, formato)

* LLM-as-judge com juiz diferente

* Human-in-the-loop em amostra

---

## ARQUITETURA SHARED

`shared/llm_factory.py`

Usado nos notebooks `01`, `02`, `03` e `06` para:

* Geração de synthetic data

* Chamadas ao juiz (LLM-as-judge)

**Funções**: `chat()`, `chat_stream()`, `get_provider_info()`

`shared/bootstrap.py`

**Resolução de caminhos canônicos:**

* `bs.get_project_root()`

* `bs.get_finetune_path()` → `data/finetune/`

---

## PADRÕES DE CÓDIGO

**Geração de dataset (notebook 01)**

```python
llm = OpenAI(
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url='https://api.deepseek.com'
)
resp = llm.chat.completions.create(
    model=LLM_MODEL,
    messages=[
        {'role': 'system', 'content': SYSTEM_GERADOR},
        {'role': 'user',   'content': prompt},
    ],
    temperature=0.7,
)
```

**Fine-tuning LoRA (notebook 04)**

```python
from peft import LoraConfig, get_peft_model, TaskType

lora_config = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM,
    target_modules=["c_attn"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

**Fine-tuning completo (notebook 05)**

```python
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling

training_args = TrainingArguments(
    output_dir=...,
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=5e-5,
    use_cpu=(DEVICE == 'cpu'),
)
trainer = Trainer(
    model=model, args=training_args,
    train_dataset=ds_train, eval_dataset=ds_val,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
trainer.train()
```

**LLM-as-judge (notebook 06)**

```python
SYSTEM_JUIZ = "Você é um avaliador técnico imparcial. Responda SEMPRE em JSON válido."
prompt = (
    "TAREFA: avaliar qual resposta é melhor.\n\n"
    "FORMATO (JSON exato):\n"
    '{"vencedor": "A" | "B" | "empate", "justificativa": "..."}\n\n'
    f"PERGUNTA:\n{pergunta}\n\n"
    f"RESPOSTA A:\n{resp_a[:400]}\n\n"
    f"RESPOSTA B:\n{resp_b[:400]}\n\n"
    "Agora responda com o JSON:"
)
saida = chat(prompt, system=SYSTEM_JUIZ, temperature=0.0, max_tokens=300)
```

---

## FAQ

**Q: Por que o notebook `02_fine_tuning_deepseek` não funciona?**
A: DeepSeek não suporta fine-tuning via API. Os endpoints `/files` e
`/fine_tuning/jobs` retornam 404. É só um registro do problema.

**Q: Por que o notebook `03_fine_tuning_openai` requer OpenAI?**
A: OpenAI é o único provider configurado que suporta fine-tuning gerenciado.
Requer `OPENAI_API_KEY` com créditos.

**Q: O dataset gerado serve para outras plataformas?**
A: Sim. O formato JSONL com `messages` é padrão de OpenAI, Together AI,
Fireworks AI, Anyscale e Azure OpenAI.

**Q: Por que o LoRA não melhorou o modelo?**
A: Múltiplos fatores:

* Modelo base (GPT-2 PT) não é Instruct

* 100 exemplos é pouco

* 1 época não converge

* Learning rate alto (5e-4) degrada

**Q: E o BLEU do LoRA foi 2.5× melhor que o base — o que isso significa?**
A: O LoRA aprendeu algo do dataset — provavelmente formato, tom,
vocabulário. Mesmo sem aprender o conteúdo específico, o modelo se
aproximou mais das respostas esperadas. É consistente com a literatura:
LoRA aprende o estilo antes do conteúdo.

**Q: Por que o full FT salvou 480 MB e o LoRA só 1 MB?**
A: LoRA salva apenas os adapters (matrizes A e B). Full FT salva
todos os pesos do modelo. Para GPT-2 small, são ~480 MB.

**Q: O modelo full FT é salvo?**
A: Não. O notebook 05 mede o tamanho com `TemporaryDirectory` (que
apaga ao sair). O modelo tem ~480 MB e não tem utilidade prática.

**Q: QLoRA roda em CPU?**
A: Não. `bitsandbytes` (biblioteca que faz quantização 4-bit) exige CUDA.
O código está comentado no notebook 04.

**Q: Qual o próximo passo se eu quiser fine-tuning que funciona?**
A: Ver a seção "Roadmap para fine-tuning que funciona". Resumo:

1. Modelo Instruct (Qwen2.5-0.5B-Instruct ou maior)

2. Dataset maior (5.000+ exemplos)

3. Mais épocas (3-5)

4. Learning rate menor (1e-4 - 2e-4)

5. GPU (local ou nuvem)

**Q: O dataset de 3.474 pares é suficiente?**
A: É um ponto de partida. Ideal seria 5.000-10.000. O dataset atual cobre
bem os módulos, mas o `EAI_00` tem só 17 chunks (vs 294 do `EAI_04`).

**Q: Como avaliar se o fine-tuning funcionou?**
A: 3 níveis:

1. Formato (barato) — a resposta tem tamanho mínimo, não é lixo?

2. BLEU — similaridade com referência (2.5× melhor já é sinal)

3. LLM-as-judge — qualidade subjetiva (80% de empate = ruim)

**Q: O LLM-as-judge tem viés?**
A: Sim. O juiz pode favorecer respostas no seu próprio estilo. Solução:
usar juiz diferente do modelo avaliado.

**Q: Por que os 3 modelos deram respostas ruins?**
A: A pergunta "O que é aprendizado de máquina?" não está no dataset. Os
modelos foram treinados para responder sobre os `AGENT_CONTEXT.md` do
projeto, não para conhecimento geral.

**Q: Posso usar o modelo LoRA treinado em produção?**
A: Não neste estado. Com 100 exemplos e 1 época, ele não é confiável.
Para produção, seguir o roadmap (modelo Instruct, mais dados, GPU).

**Q: Por que o notebook `01` gera 3 Q&A por chunk?**
A: Para aumentar a diversidade: 1 pergunta direta, 1 aplicada, 1 técnica.
Assim o modelo aprende variações de estilo.

**Q: O cache progressivo do notebook `01` funciona como?**
A: Salva cada par Q&A em `qa_gerado.jsonl` linha a linha. Se interrompido,
retoma de onde parou via deduplicação por `modulo||titulo`.

**Q: O split estratificado é importante?**
A: Sim. Garante que todos os módulos aparecem nos splits de treino e
validação. Sem estratificação, módulos menores ficariam só em um split.

**Q: Por que o fine-tuning do EAI_07 "não funcionou"?**
A: Múltiplos fatores, documentados nas limitações:

1. **DeepSeek não suporta fine-tuning via API** — `02_fine_tuning_deepseek` retorna 404
2. **OpenAI requer créditos** — `03_fine_tuning_openai` não pôde ser executado
3. **Sem GPU CUDA** — QLoRA não roda; full FT fica lento em CPU
4. **Modelo base não-Instruct** — GPT-2 PT é fraco para Q&A
5. **Poucos exemplos (100)** e **1 época** — não converge
6. **Dataset em português** — GPT-2 PT não é ideal para Q&A técnico

**Mas o fluxo foi demonstrado** nos notebooks `04`, `05` e `06`:

- ✅ LoRA com `peft` rodando em CPU
- ✅ Adapter salvo (~1 MB)
- ✅ Full FT com `Trainer` (479.5 MB — 480× maior)
- ✅ Avaliação com BLEU (2.5× melhor) e LLM-as-judge (80% empate)
- ✅ Insight: **LoRA aprende o estilo antes do conteúdo**

**Roadmap para "funcionar de verdade"**: ver seção "Roadmap para fine-tuning que funciona".

---

## TAGS DE BUSCA

`#fine-tuning #fine-tuning-local #lora #qlora #peft #adapters`
`#full-fine-tuning #synthetic-data-generation #dataset-jsonl`
`#train-jsonl #val-jsonl #split-estratificado #hiperparametros`
`#n-epochs #learning-rate #batch-size #gradient-accumulation`
`#llm-as-judge #bleu #adesao-formato #llm-as-judge-viés`
`#openai-fine-tuning #gpt-4o-mini #deepseek-fine-tuning-nao-suportado`
`#pierreguillou-gpt2-small-portuguese #qwen-instruct #tinyllama`
`#trainer-huggingface #training-arguments #data-collator`
`#tempfile-tamanho-modelo #cpu-fine-tuning #gpu-fine-tuning`
`#roadmap-fine-tuning #licoes-aprendidas #resultados-ruins-didaticos`
`#eai-07 #04-fine-tuning #submodulo-fine-tuning`
`#lora-aprende-estilo-antes-conteudo #catastrophic-forgetting`

---

**Versão**:** `2.0`
**Módulo pai:** `EAI_07_GenAI_e_LLM`
**Submódulo:** `04_Fine_Tuning`
**Última atualização:** `Outubro 2026`

---
