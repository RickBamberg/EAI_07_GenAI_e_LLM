
---

## 📄 Arquivo 2: `02_Modelos_e_APIs/AGENT_CONTEXT.md`

```markdown
# AGENT_CONTEXT.md — EAI_07 / 02_Modelos_e_APIs

> **Propósito**: Contexto estruturado para o Assistente Técnico responder
> questões sobre este submódulo via RAG.
> **Última atualização**: Março 2026
> **Versão**: 2.0
> **Provider padrão do submódulo**: DeepSeek (`deepseek-chat`)

---

## 1. RESUMO EXECUTIVO

**Submódulo**: `02_Modelos_e_APIs`
**Módulo pai**: `EAI_07_GenAI_e_LLM`
**Papel no projetão**: Ponte entre a teoria do `01_Fundamentos_LLM` e a prática
dos módulos seguintes. Cobre uso de LLMs via API, modelos locais (HF e Ollama),
inferência eficiente, roteamento multi-provider e abstração com LiteLLM.
**Notebooks**: 7 no total — 5 migrados do projeto antigo (`01`–`05`) e 2 novos
(`06`, `07`).
**Origem dos migrados**: projeto antigo `02_Modelos_PreTreinados`.

---

## 2. ESTRUTURA DE ARQUIVOS

02_Modelos_e_APIs/  
├── AGENT_CONTEXT.md [este arquivo]  
├── README.md [versão humana]  
├── 01_uso_apis_llm.ipynb [migrado — APIs básicas]  
├── 02_modelos_locais.ipynb [migrado — Ollama]  
├── 03_huggingface_introducao.ipynb [migrado — HF, quantização 4-bit]  
├── 04_carregando_modelos.ipynb [migrado — device_map, BERT jurídico] 
├── 05_inferencia_eficiente.ipynb [migrado — float16, chunking, 8-bit] 
├── 06_multi_provider_routing.ipynb [NOVO — roteamento entre providers] 
└── 07_litellm_e_abstracao.ipynb [NOVO — LiteLLM]  


---

## 3. GLOSSÁRIO PT/EN

Mapeamento de termos em português e inglês. Usado para o retriever encontrar
conteúdo independentemente do idioma da pergunta.

| Português | Inglês |
|---|---|
| provedor | provider |
| agnóstico a provedor | provider-agnostic |
| fábrica | factory |
| chamada de API | API call |
| fluxo / streaming | streaming |
| histórico de conversa | conversation history |
| multi-turno | multi-turn |
| contexto | context |
| roteamento | routing |
| fallback | fallback |
| custo | cost |
| token de entrada | input token |
| token de saída | output token |
| quantização | quantization |
| quantização 4-bit | 4-bit quantization |
| quantização 8-bit | 8-bit quantization |
| precisão | precision / dtype |
| meia precisão | half precision (float16) |
| mapa de dispositivo | device map |
| carregamento fora da GPU | CPU offloading |
| pedaço / bloco | chunk |
| divisão em pedaços | chunking |
| sobreposição | overlap |
| inferência eficiente | efficient inference |
| modelo local | local model |
| servidor local | local server |
| modelo especializado | fine-tuned model |
| análise contratual | contract analysis |
| cláusula | clause |
| petição | petition |
| mascaramento | masking |
| cabeça de atenção | attention head |

---

## 4. ARQUITETURA PROVIDER-AGNÓSTICA

### 4.1. Configuração (`.env` na raiz do projetão)

```env
LLM_PROVIDER=deepseek      # deepseek | anthropic | openai | ollama
LLM_MODEL=deepseek-chat    # modelo específico do provider
DEEPSEEK_API_KEY=sk-...    # chave do provider escolhido
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=2048
```

### 4.2. Providers suportados

| Provider	| SDK usado	| Base URL					| Chave				| 
|-----------|-----------|---------------------------|-------------------|
| deepseek	| openai	| https://api.deepseek.com	| DEEPSEEK_API_KEY	| 
| openai	| openai	| padrão					| OPENAI_API_KEY	| 					
| ollama	| openai	| http://localhost:11434/v1	| não precisa		| 
| anthropic	| anthropic	| padrão					| ANTHROPIC_API_KEY	| 

### 4.3. Uso nos notebooks (sempre igual, independente do provider)

```python
from shared.llm_factory import chat, chat_stream, get_provider_info

resposta = chat("O que é RAG?")
for chunk in chat_stream("Explique atenção passo a passo"):
    print(chunk, end="", flush=True)
```

⚠️ **API real do `llm_factory`**: as funções disponíveis são
`chat()`, `chat_stream()` e `get_provider_info()`.
**Não existem** `get_llm()` nem `llm.invoke()` — essas são APIs inventadas
(típicas do LangChain, não do `llm_factory` do projetão). O padrão correto é:

```python
 from shared.llm_factory import chat
 resposta = chat("Sua pergunta")
```

Para streaming:
```python
from shared.llm_factory import chat_stream
for chunk in chat_stream("Sua pergunta"):
     print(chunk, end="", flush=True)
```

Para saber qual provider está ativo:
```python
from shared.llm_factory import get_provider_info
print(get_provider_info())
```
### 4.4. Arquivos compartilhados

| Arquivo					| O que faz												| 
|---------------------------|-------------------------------------------------------|
| shared/llm_factory.py		| chat(), chat_stream(), get_provider_info()			| 
| shared/tool_runner.py		| ToolRunner, executar_com_tools() — com fallback DSML	| 

**Importante:** o llm_factory.py lê PROVIDER e MODEL do .env
**uma única vez, no import**. Para trocar em runtime, é preciso
importlib.reload(llm_factory) (ver notebook 06).

---

## 5. NOTEBOOKS — CONTEXTO DETALHADO

### 5.1. 01_uso_apis_llm.ipynb (migrado)

**Conceitos implementados:**

* Estrutura de mensagens: system / user / assistant

* Chamada básica com chat() do llm_factory

* temperature (0.0 = determinístico, 1.0 = criativo)

* max_tokens (limite de tokens da resposta)

* Streaming com chat_stream()

* Conversa multi-turno (LLMs são stateless — enviar histórico completo)

* Estimativa de custo (DeepSeek)

**Estrutura de mensagens:**

```python
messages = [
    {"role": "system",    "content": "Você é um assistente técnico."},
    {"role": "user",      "content": "O que é RAG?"},
    {"role": "assistant", "content": "RAG é..."},
    {"role": "user",      "content": "Próxima pergunta"},
]
```

**Parâmetros importantes:**

| temperature	| Comportamento					| Uso							| 
|---------------|-------------------------------|-------------------------------| 
| 0.0			| Determinístico				| Código, dados estruturados	| 
| 0.2			| Focado (padrão do projeto)	| Q&A técnico					| 
| 0.7			| Criativo						| Texto livre, brainstorm		| 
| 1.0			| Muito criativo				| Poesia, ficção				| 

**Estimativa de custo DeepSeek (março/2025):**

PRECO_INPUT  = $0.27 por 1M tokens
PRECO_OUTPUT = $1.10 por 1M tokens
# 100 perguntas/dia (20k input + 15k output) ≈ $0.022/dia

**Bibliotecas:** shared.llm_factory, openai, dotenv

**Armadilha:** o notebook usa load_dotenv('../.env') (caminho antigo).
O padrão do projetão é load_dotenv(bs.get_project_root() / '.env').

---

### 5.2. 02_modelos_locais.ipynb (migrado)

**Conceitos implementados:**

* O que é o Ollama e por que usar modelos locais

* Instalação (Windows / Linux / macOS)

* Verificação via Python (requests)

* Listagem de modelos (/api/tags)

* Uso via SDK OpenAI (mesma interface do llm_factory)

* Comparativo: DeepSeek (API) vs Ollama (local)

**Arquitetura do Ollama:**

Jupyter Notebook 
     │ HTTP (mesma interface do OpenAI SDK) 
     ↓ 
Ollama Server  ← roda em background (localhost:11434)  
     │  
     ↓  
Modelo .gguf (ex: llama3.2, ~2GB)  

**Modelos recomendados para 8 GB RAM:**

| Modelo		| Tamanho	| Comando					| 
|---------------|-----------|---------------------------|
| llama3.2		| ~2 GB		| ollama pull llama3.2		| 
| phi3			| ~2.3 GB	| ollama pull phi3			| 
| mistral		| ~4 GB		| ollama pull mistral		| 
| llama3.2:1b	| ~1.3 GB	| ollama pull llama3.2:1b	| 

**Uso via SDK OpenAI:**

```python
from openai import OpenAI
client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
```

**Verificação:**

```python
import requests
r = requests.get("http://localhost:11434")       # "Ollama is running"
r = requests.get("http://localhost:11434/api/tags")  # lista modelos
```

**Estratégia de uso no projeto:**

| Situação					| Provider						| 
|---------------------------|-------------------------------|  
| Desenvolvimento diário	| DeepSeek (rápido, barato)		| 
| Créditos esgotados		| Ollama (fallback gratuito)	| 
| Dados confidenciais		| Ollama (nada sai da máquina)	| 
| Sem internet				| Ollama (100% local)			| 

**Bibliotecas:** requests, subprocess, openai, dotenv
**Armadilha:** o notebook usa load_dotenv('../.env') (caminho antigo).

---

### 5.3. 03_huggingface_introducao.ipynb (migrado)

**Conceitos implementados:**

* Primeiro contato com Hugging Face transformers

* Comparação GPT-2 (inglês) vs GPT-2 PT (português)

* Carregamento de modelos em português

* Quantização 4-bit com BitsAndBytesConfig (nf4, double_quant)

* Tentativa de carregar Phi-2 (2.7B) em GPU 2 GB

* Aplicação jurídica prática (análise de cláusula)

**Premissa:** GPU NVIDIA GeForce 930M com 2.1 GB VRAM.

**Modelos em português:**

| Modelo								| Parâmetros	| Recomendação		| 
|---------------------------------------|---------------|-------------------| 
| pierreguillou/gpt2-small-portuguese	| 124M			| ✅ Cabe			| 
| pierreguillou/gpt2-medium-portuguese	| 355M			| ✅ Cabe			| 
| neuralmind/bert-base-portuguese-cased	| 110M			| ✅ Cabe			| 
| microsoft/phi-2						| 2.7B			| ⚠️ Precisa 4-bit	| 

**Quantização 4-bit:**

```python 
from transformers import BitsAndBytesConfig
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
```

**Bibliotecas:** torch, transformers, warnings
**Armadilha:** bitsandbytes exige GPU CUDA. Não roda em CPU.

---

### 5.4. 04_carregando_modelos.ipynb (migrado)

**Conceitos implementados:**

* Tipos de modelos: generativo (decoder-only), encoder (BERT), encoder-decoder (T5)

* device_map='auto' — distribuição automática GPU/CPU/disco

* Carregamento de GPT-2 PT com device_map

* Carregamento de BERT jurídico PT

* Pipeline de análise contratual (BERT + GPT-2)

**Tipos de modelo:**

| Tipo					| Exemplo				| Uso					| AutoModel													| 
|-----------------------|-----------------------|-----------------------|-----------------------------------------------------------| 
| Generativo (decoder)	| GPT-2, LLaMA, Phi-2	| Geração				| AutoModelForCausalLM										| 
| Encoder (BERT-like)	| BERT, Legal-BERT		| Análise, NER			| AutoModelForMaskedLM / AutoModelForSequenceClassification	| 
| Encoder-Decoder		| T5, BART				| Tradução, sumarização	| AutoModelForSeq2SeqLM										| 

**device_map='auto':**

* Distribui automaticamente as camadas entre GPU, CPU e disco

* Balanceia performance/memória sem configuração manual

* Permite carregar modelos maiores que a VRAM

**Técnicas de otimização de memória:**

| Técnica					| Redução de memória	| Desvantagem				| 
|---------------------------|-----------------------|---------------------------| 
| CPU offloading			| variável				| Mais lento				| 
| Quantização 8-bit			| ~75%					| Pequena perda de precisão	| 
| Quantização 4-bit			| ~87.5%				| Mais perda				| 
| Gradient checkpointing	| ~30%					| 20-30% mais lento			| 

**Comandos de gerenciamento de memória:**

```python 
torch.cuda.empty_cache()   # limpa cache da GPU
gc.collect()               # coleta de lixo do Python
del modelo                 # deleta referência
with torch.no_grad():      # desativa gradientes
``` 

**Bibliotecas:** torch, transformers, gc, psutil, os

---

### 5.5. 05_inferencia_eficiente.ipynb (migrado)

**Conceitos implementados:**

* Carregar BERT sem device_map='auto' (carregamento manual)

* float16 vs float32 — benchmark de memória

* Chunking de documentos longos (classe ChunkProcessor)

* Quantização 8-bit com bitsandbytes

* Pipeline jurídico completo otimizado (BERT + GPT-2 + 8-bit)

**Classe ChunkProcessor:**

```python 
class ChunkProcessor:
    def __init__(self, model_name, chunk_size=512, overlap=50): ...
    def chunk_text(self, text): ...           # divide em chunks inteligentes
    def analyze_contract(self, contract_text): ...  # analisa contrato longo
```

**Configuração 8-bit:**

```python 
from transformers import BitsAndBytesConfig
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0,
    llm_int8_has_fp16_weight=False,
)
```

**Técnicas dominadas:** 

| Técnica					| Ganho					| Status						| 
|---------------------------|-----------------------|-------------------------------| 
| float16 vs float32		| 50% de memória		| ✅ dominada					| 
| Chunking automático		| Contratos infinitos	| ✅ dominada					| 
| Quantização 8-bit			| 75% de memória		| ⚠️ depende de bitsandbytes	| 
| Pipeline completo			| Análise + geração		| ✅ dominada					| 
| Gerenciamento de cache	| Limpeza manual		| ✅ dominada					| 

**Bibliotecas:** torch, transformers, time, psutil, gc
**Armadilha:** o chunking ajusta os cortes para não partir frases no meio
(procura por ., !, ?, \n), mas o chunk final pode ser menor.

---

### 5.6. 06_multi_provider_routing.ipynb [NOVO]

**Conceitos implementados:**

* Por que rotear entre providers (custo, latência, qualidade, disponibilidade)

* O problema do acoplamento direto ao SDK

* O shared/llm_factory.py como camada de abstração

* Como o provider é escolhido (leitura do .env no import)

* Demo com importlib.reload (troca em runtime)

* Roteamento por tarefa (mapa tarefa → provider)

* Fallback automático (lista de providers com try/except)

* Comparação real: deepseek-chat vs deepseek-reasoner

* Gráfico de latência e tokens

**Funções implementadas:**

```python 
def rotear(tarefa: str) -> tuple[str, str]:
    """Retorna (provider, modelo) recomendado para a tarefa."""

def chamar_com_fallback(prompt: str, providers: list[tuple[str, str]]) -> dict:
    """Tenta cada (provider, modelo) na ordem. Retorna dict com o que respondeu."""

def chamar_modelo(modelo: str, pergunta: str) -> dict:
    """Chama um modelo específico do DeepSeek, medindo latência."""
```

**Mapa de tarefas (teórico):**

| Tarefa		| Provider	| Modelo			| 
|---------------|-----------|-------------------|
| codigo		| deepseek	| deepseek-chat		| 
| raciocinio	| deepseek	| deepseek-reasoner	| 
| criativo		| anthropic	| claude-sonnet-4-5	| 
| barato		| openai	| gpt-4o-mini		| 
| privado		| ollama	| llama3.2			|

**Comparação real (deepseek-chat vs deepseek-reasoner):**

| Métrica		| deepseek-chat	| deepseek-reasoner	| 
|---------------|---------------|-------------------| 
| Latência		| ~1.6s			| ~2.4s				| 
| Tokens input	| 17			| 43				| 
| Tokens output	| 81			| 239				| 
| Custo			| $0.000051		| $0.000150 		| 

**Bibliotecas:** shared.llm_factory, os, time, importlib, matplotlib, pandas
**Armadilha:** o llm_factory.py lê PROVIDER/MODEL no import. Trocar
os.environ em runtime não surte efeito sem importlib.reload.

---

### 5.7. 07_litellm_e_abstracao.ipynb [NOVO]

**Conceitos implementados:**

* O problema da multiplicidade de SDKs

* O que é o LiteLLM (interface única para 100+ providers)

* Comparação: llm_factory vs LiteLLM

* Primeira chamada com LiteLLM (DeepSeek)

* Trocar de provider só mudando o prefixo do modelo

* Fallbacks nativos com Router

* Tracking de custo (completion_cost, cost_per_token)

* Streaming com LiteLLM

**Sintaxe LiteLLM:**

```python 
from litellm import completion

response = completion(
    model="deepseek/deepseek-chat",   # prefixo identifica o provider
    messages=[{"role": "user", "content": "Olá"}],
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)
```

**Comparação llm_factory vs LiteLLM:**

| Aspecto	| llm_factory	| LiteLLM					| 
|-----------|---------------|---------------------------| 
| Origem	| Projetão		| Biblioteca externa		| 
| Providers	| 4				| 100+						| 
| Config	| Lê .env		| model="provider/modelo"	| 
| Streaming	| Sim			| Sim						| 
| Fallback	| Manual		| Nativo (Router)			| 
| Custo		| Manual		| Automático				| 
| Async		| Não			| Sim						| 

**Fallback com Router:**

```Python
from litellm import Router
router = Router(
    model_list=[...],
    fallbacks=[{"principal": ["backup"]}],
)
resposta = router.completion(model="principal", messages=[...])
```

**Tracking de custo:**

```python
from litellm import completion_cost, cost_per_token
custo_total = completion_cost(completion_response=resp)
custo_in, custo_out = cost_per_token(
    model="deepseek/deepseek-chat",
    prompt_tokens=resp.usage.prompt_tokens,
    completion_tokens=resp.usage.completion_tokens,
)
```

**Bibliotecas:** litellm, os, time, matplotlib, pandas

**Armadilha:** a partir do LiteLLM v1.57.1+, litellm.__version__ não existe
mais. Usar importlib.metadata.version("litellm").

**Segurança:** versões 1.82.7 e 1.82.8 do LiteLLM foram comprometidas
no PyPI (malware). Verificar com pip show litellm antes de usar.

---

### 5.8. Formato DSML do DeepSeek (detalhado)

**O que é**: "DSML" é uma **convenção interna do projetão** (não é um
padrão oficial da DeepSeek) para descrever o formato proprietário que o
DeepSeek às vezes usa para retornar **tool calls**, em vez do padrão OpenAI.

**Como se parece**:
```xml
<｜DSML｜function_calls>
<｜DSML｜invoke name="calcular">
<｜DSML｜parameter name="operacao">soma</｜DSML｜parameter>
<｜DSML｜parameter name="a">2</｜DSML｜parameter>
<｜DSML｜parameter name="b">3</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜function_calls>

**Por que existe:** o DeepSeek foi treinado com tokens especiais próprios
(<｜tool▁calls▁begin｜>, <｜tool▁call▁begin｜>, <｜tool▁sep｜>, etc.).
Em algumas versões/contextos, ele "vaza" esses tokens no campo content
em vez de usar o campo tool_calls do padrão OpenAI.

**Como o shared/tool_runner.py trata:**

1. **Detecção:** _contem_dsml(texto) — procura por invoke + (DSML ou function_calls)

2. **Normalização de separadores:** converte <｜DSML｜ e <|DSML| para <DSML_
(a ordem importa: substituir </... antes de <... para não quebrar o regex)

3. **Parse com regex:** _parse_dsml(texto) extrai blocos invoke e parameter

4. **Mapeamento de aliases:** _normalizar_args(args) converte nomes alternativos
que o DeepSeek costuma usar (diretorio → caminho, extension → extensao,
path → caminho, etc.)

5. **Execução:** _adicionar_resultados(messages, calls, funcoes, verbose) roda
cada função Python e injeta o resultado no histórico como role: "tool"

6. **Loop:** executar_com_tools(...) itera até 8 vezes — porque o DSML pode
aparecer em qualquer rodada, não só na primeira

**Armadilhas conhecidas:**

* DSML pode vir misturado com texto ("Vou listar os arquivos... <DSML>...")

* O modelo pode usar nomes de parâmetros diferentes dos definidos no schema

* DSML pode aparecer em rodadas subsequentes (após o primeiro tool call)

**Nota:** se o DSML não for parseável, o tool_runner retorna o texto limpo
(sem as tags) via _limpar_dsml(texto).

**Onde está implementado:** shared/tool_runner.py.

---

## 6. TABELAS DE DECISÃO

### 6.1. Qual forma de acesso usar?

| Situação								| Recomendação					| 
|---------------------------------------|-------------------------------| 
| Chamada rápida, sem infraestrutura	| API via shared.llm_factory	| 
| Precisa de muitos providers			| LiteLLM						| 
| Precisa de fallback robusto			| LiteLLM (Router)				| 
| Precisa de tracking de custo			| LiteLLM (completion_cost)		| 
| Dados confidenciais / offline			| Ollama (local)				| 
| Modelo específico de português		| Hugging Face transformers		| 
| Hardware muito limitado (2 GB)		| Quantização + chunking		| 

### 6.2. Quando usar cada provider?

| Situação					| Provider								| 
|---------------------------|---------------------------------------| 
| Desenvolvimento diário	| DeepSeek (rápido, barato)				| 
| Créditos esgotados		| Ollama (fallback gratuito)			| 
| Dados confidenciais		| Ollama (nada sai da máquina)			| 
| Sem internet				| Ollama (100% local)					| 
| Melhor qualidade			| DeepSeek-Reasoner ou Claude Sonnet	| 
| Tarefas simples			| gpt-4o-mini ou deepseek-chat			| 
| Raciocínio complexo		| deepseek-reasoner						| 

### 6.3. Técnicas de otimização de memória

| Técnica			| Ganho			| Requer GPU?					| 
|-------------------|---------------|-------------------------------| 
| float16			| 50%			| Não (mas CPU fica mais lento)	| 
| Quantização 8-bit	| 75%			| Sim (bitsandbytes)			| 
| Quantização 4-bit	| 87.5%			| Sim (bitsandbytes)			| 
| device_map='auto'	| Variável		| Não							| 
| Chunking			| Escala para ∞	| Não							| 
| torch.no_grad()	| ~30%			| Não							| 

---

## 7. ERROS COMUNS / ARMADILHAS

1. load_dotenv('../.env') nos notebooks migrados (01, 02).
O padrão do projetão é load_dotenv(bs.get_project_root() / '.env').

2. llm_factory lê o .env no import. Trocar os.environ em runtime
não surte efeito sem importlib.reload(llm_factory).

3. bitsandbytes exige GPU CUDA. Quantização 4-bit/8-bit não roda em CPU.

4. litellm.__version__ não existe mais (v1.57.1+). Usar
importlib.metadata.version("litellm").

5. LiteLLM 1.82.7 e 1.82.8 foram comprometidas no PyPI (malware).
Verificar versão com pip show litellm.

6. deepseek-reasoner gasta mais tokens (input + output) por gerar
raciocínio interno. Latência ~1.5× maior.

7. max_tokens no ChatOpenAI do LangChain (v3 do assistente) está
em 600 — pouco para respostas longas com tabelas. Subir para 2000+.

8. GPU 2 GB tem limite prático de ~512 tokens por sequência, por causa
do crescimento O(n²) da matriz de atenção.

9. device_map='auto' não funciona com todos os modelos. BERT exige
carregamento manual (.to('cuda')).

10. Ollama não requer API key, mas o SDK OpenAI exige um valor qualquer
(api_key="ollama").

---

## 8. O QUE NÃO ESTÁ AQUI

Para evitar alucinação do agente RAG, listamos explicitamente o que não
pertence a este submódulo:

* Fundamentos teóricos (atenção, tokenização, quantização conceitual) → 01_Fundamentos_LLM

* Prompt engineering (few-shot, CoT, templates) → 03_Prompt_Engineering

* RAG (embeddings, ChromaDB, chunking para RAG) → 04_RAG

* Fine-tuning (LoRA, QLoRA, datasets) → 05_Fine_Tuning

* Modelos multimodais (visão, áudio) → 06_Multimodal

* Agentes e MCP → EAI_09_Agentes_e_MCP

* MLOps / LLMOps → EAI_10_MLOps_LLMOps_AgentOps

* Harness engineering → EAI_11_Harness_Engineering

---

## 9. CONEXÕES COM OUTROS SUBMÓDULOS

→ 01_Fundamentos_LLM:

* A teoria de atenção, tokenização e quantização é pré-requisito.

* O 04_amostragem_e_decodificacao do 01 é a base conceitual dos parâmetros
usados aqui (temperature, top_p).

→ 03_Prompt_Engineering:

* Técnicas de prompting pressupõem o conhecimento de chat() e mensagens
(system/user/assistant).

→ 04_RAG:

* O RAG usa chat() do llm_factory para gerar respostas com contexto.

* Embeddings do RAG vêm do Hugging Face transformers (coberto no 03).

→ 05_Fine_Tuning:

* Técnicas de quantização (4-bit, 8-bit) cobertas aqui (03, 05) são
pré-requisito para QLoRA.

* Carregamento de modelos com device_map é base para fine-tuning eficiente.

→ EAI_09_Agentes_e_MCP:

* O ToolRunner (coberto no 03_function_calling do projeto antigo)
é a base para agentes ReAct completos.

---

## 10. PERGUNTAS FREQUENTES

**Q: Como trocar de provider sem mudar código?**
A: Editar o .env na raiz do projetão: LLM_PROVIDER=ollama e
LLM_MODEL=llama3.2. O shared/llm_factory.py lê o .env no import.

**Q: Qual a diferença entre chat() e chat_stream()?**
A: chat() aguarda a resposta completa e retorna string. chat_stream() é um
gerador que entrega tokens em tempo real — ideal para interfaces de chat.

**Q: O que é o formato DSML do DeepSeek?**
A: Formato proprietário de tool calls que o DeepSeek às vezes usa em vez do
padrão OpenAI. O shared/tool_runner.py detecta e parseia automaticamente.

**Q: O Ollama precisa de internet?**
A: Só para baixar o modelo pela primeira vez (ollama pull). Após o download,
funciona 100% offline.

**Q: Qual a diferença entre llm_factory e LiteLLM?**
A: llm_factory é interno ao projetão (4 providers, lê .env). LiteLLM é
biblioteca externa (100+ providers, fallback nativo, tracking de custo).

**Q: Como estimar o custo de uma chamada ao DeepSeek?**
A: $0.27/1M tokens input + $1.10/1M tokens output (março/2025). Com LiteLLM,
usar completion_cost(resposta).

**Q: O que é device_map='auto'?**
A: Distribui automaticamente as camadas do modelo entre GPU, CPU e disco,
permitindo carregar modelos maiores que a VRAM disponível.

**Q: Como quantizar um modelo em 4-bit?**
A: Usar BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
e passar para from_pretrained(quantization_config=...).
Requer GPU CUDA (bitsandbytes).

**Q: Por que deepseek-reasoner é mais caro que deepseek-chat?**
A: Porque gera tokens de raciocínio internos antes da resposta final. Isso
aumenta tanto os tokens de input quanto os de output.

**Q: Quando usar Ollama em vez de DeepSeek?**
A: Quando os dados são confidenciais, quando não há internet, ou quando os
créditos da API acabaram.

**Q: O que é chunking?**
A: Divisão de documentos longos em pedaços menores para processar em modelos
com limite de contexto. Implementado em ChunkProcessor no notebook 05.

**Q: float16 em CPU é mais rápido que float32?**
A: Não. float16 só compensa em GPU com suporte a half. Em CPU, float32
costuma ser mais rápido.

---

## 11. TAGS DE BUSCA

#api-llm #deepseek #openai #anthropic #ollama #provider-agnostico
#llm-factory #chat #chat-stream #streaming #temperature #max-tokens
#multi-turno #historico #custo #roteamento #routing #fallback
#litellm #router #completion-cost #hugging-face #transformers
#gpt-2 #bert #bertimbau #phi-2 #quantizacao-4bit #quantizacao-8bit
#bitsandbytes #device-map #cpu-offloading #float16 #chunking
#inferencia-eficiente #gpu-2gb #juridico #contrato #clausula
#modelos-locais #dsml #tool-runner #eai-07 #modelos-e-apis

---

**Versão:** 2.0
**Módulo pai:** EAI_07_GenAI_e_LLM
**Submódulo:** 02_Modelos_e_APIs
**Última atualização:** Março 2026

---