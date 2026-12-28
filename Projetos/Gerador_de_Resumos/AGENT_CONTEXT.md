
# AGENT_CONTEXT — Gerador_de_Resumos
# Projeto do EAI_07_GenAI_e_LLM

---

## IDENTIFICAÇÃO

- **Projeto**: `Gerador_de_Resumos`
- **Módulo pai**: `EAI_07_GenAI_e_LLM`
- **Tipo**: Gerador de resumos com 3 níveis e 3 técnicas de prompt engineering
- **Ambiente**: `esp_ai` (Python 3.11)
- **Interface**: Streamlit
- **LLM**: DeepSeek (via `shared/llm_factory.py`)

---

## VISÃO GERAL

Recebe um texto longo e produz resumos em **3 níveis** (curto, médio, longo)
com **3 técnicas de prompt engineering** (zero-shot, few-shot, CoT).

**Funcionalidades**:
- Texto colado ou upload de `.txt` / `.pdf`
- 3 níveis de resumo
- 3 técnicas de prompt
- Comparação lado a lado
- Técnica automática por nível

---

## ARQUIVOS

| Arquivo | Função |
|---|---|
| `gerador_lib.py` | Lógica: `resumir()`, `extrair_texto()` |
| `app.py` | Interface Streamlit |
| `notebook/gerador_resumos.ipynb` | Prototipagem |
| `requirements.txt` | Dependências (inclui `pdfplumber`) |

---

## PADRÕES DE CÓDIGO

### Uso da função `resumir`

```python
from gerador_lib import resumir, extrair_texto

# Com texto direto
resultado = resumir(texto, nivel="medio", tecnica="auto")
print(resultado['resumo'])

# Com arquivo
texto = extrair_texto(Path("documento.pdf"))
resultado = resumir(texto, nivel="longo", tecnica="cot")
```

### Níveis e técnicas

| Nível	| Técnica automática    | 
|---|---|
| curto	| zero-shot | 
| medio	| few-shot  | 
| longo	| cot   | 

---

## LIMITAÇÕES CONHECIDAS

1. **PDFs escaneados** não funcionam (só texto).

2. **CoT** gasta mais tokens (análise + resumo).

3. **Few-shot com exemplos curtos** gera resumos curtos.

4. **Custo:** cada resumo é 1 chamada ao DeepSeek (~centavos).

---

## FAQ

**Q: O que é o Gerador de Resumos?**
A: App que resume textos em 3 níveis com 3 técnicas de prompt.

**Q: Qual a diferença entre zero-shot, few-shot e CoT?**
A: Zero-shot = instrução direta. Few-shot = exemplos antes. CoT = passo a passo antes de resumir.

**Q: Qual técnica é melhor?**
A: Depende. Zero-shot é rápido. Few-shot controla o formato. CoT raciocina mais (mas gasta tokens).

**Q: Suporta PDF?**
A: Sim, com `pdfplumber`. Mas só PDFs com texto (não escaneados).

**Q: Como rodar?**
A: `streamlit run app.py`.

**Q: O que é a "técnica automática"?**
A: Escolhe a técnica baseado no nível: curto → zero-shot, médio → few-shot, longo → CoT.

**Q: Quanto tempo leva?**
A: Zero-shot ~3s, few-shot ~3s, CoT ~4-5s.

---

## TAGS DE BUSCA

`#gerador-de-resumos #resumo #sumarizacao #prompt-engineering`
`#zero-shot #few-shot #chain-of-thought #cot #pdfplumber`
`#streamlit #deepseek #llm-factory #projeto-eai07`

---