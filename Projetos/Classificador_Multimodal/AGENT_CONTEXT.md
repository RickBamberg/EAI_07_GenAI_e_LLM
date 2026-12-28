# AGENT_CONTEXT — Classificador_Multimodal
# Projeto do EAI_07_GenAI_e_LLM

---

## IDENTIFICAÇÃO

- **Projeto**: `Classificador_Multimodal`
- **Módulo pai**: `EAI_07_GenAI_e_LLM`
- **Tipo**: Classificador de imagens com CLIP + BLIP
- **Ambiente**: `esp_ai` (Python 3.11)
- **Interface**: Streamlit
- **Device**: CPU (GeForce 930M não suportada)

---

## VISÃO GERAL

Classifica, busca e descreve imagens com 2 modelos:

- **CLIP** (`openai/clip-vit-base-patch32`) — classificação zero-shot + busca
- **BLIP** (`Salesforce/blip-image-captioning-base`) — descrição

**3 modos**:
1. **Classificar**: dado imagem + categorias → categoria mais provável
2. **Buscar**: dada imagem → top-K similares na base indexada
3. **Descrever**: dada imagem → legenda textual

---

## ARQUIVOS

| Arquivo | Função |
|---|---|
| `classificador_lib.py` | Lógica: `ClassificadorMultimodal`, `classificar()`, `buscar_por_texto()`, `descrever()`, `analisar()` |
| `app.py` | Interface Streamlit (3 abas) |
| `notebook/classificador_multimodal.ipynb` | Prototipagem |
| `requirements.txt` | Dependências |

---

## PADRÕES DE CÓDIGO

### Uso da classe `ClassificadorMultimodal`

```python
from classificador_lib import ClassificadorMultimodal

clf = ClassificadorMultimodal()
imagem = clf.carregar_imagem(url="https://...")

# Classificar
resultado = clf.classificar(imagem, categorias=["a dog", "a cat"])

# Descrever
descricao = clf.descrever(imagem)

# Buscar
similares = clf.buscar_por_texto("a dog", top_k=3)

# Pipeline completo
analise = clf.analisar(imagem)
```

---

## LIMITAÇÕES CONHECIDAS

1. CLIP é inglês-cêntrico — categorias em inglês têm scores melhores.
Mas conceitos visuais simples funcionam em PT (99% de confiança com "um cachorro").

2. CPU only — DEVICE = 'cpu' forçado.

3. Base de busca: 6 imagens padrão (configurável).

4. Tempo: ~3-5s para classificar + descrever.

---

## FAQ

**Q: O que é o Classificador Multimodal?**
A: App que classifica, busca e descreve imagens usando CLIP e BLIP.

**Q: Qual a diferença entre CLIP e BLIP?**
A: CLIP gera embeddings (para classificação e busca). BLIP gera texto (descrição).

**Q: CLIP funciona em português?**
A: Funciona com termos simples ("um cachorro" → 99% de confiança). Conceitos complexos ou muitas categorias têm scores menores.

**Q: Como indexar imagens?**
A: `clf.indexar_imagens(urls=[...])`. O padrão tem 6 imagens.

**Q: Como rodar?**
A: `streamlit run app.py`.

**Q: Quanto tempo leva?**
A: ~3-5s para classificar + descrever uma imagem.

**Q: O que é zero-shot classification?**
A: Classificar sem treinar. O CLIP compara o embedding da imagem com embeddings das descrições das categorias.

---

## TAGS DE BUSCA

`#classificador-multimodal #clip #blip #vision-language #multimodal`
`#zero-shot #classificacao-de-imagem #busca-por-imagem #captioning`
`#streamlit #projeto-eai07`

---
