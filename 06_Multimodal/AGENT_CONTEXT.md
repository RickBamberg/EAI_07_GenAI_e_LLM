# AGENT_CONTEXT — 06_Multimodal
# Submódulo do EAI_07_GenAI_e_LLM
# Para uso por agentes de IA. Versão legível: README.md

---

## IDENTIFICAÇÃO

- **Submódulo**: `06_Multimodal`
- **Módulo pai**: `EAI_07_GenAI_e_LLM`
- **Ambiente**: `esp_ai` (Python 3.11, conda)
- **Device**: CPU (GeForce 930M não suportada pelo PyTorch 2.9.1+cu128)
- **Dependências**: `transformers`, `torch`, `torchvision`, `pillow`, `openai-whisper`, `soundfile`, `gTTS`, `pyttsx3`, `diffusers` (opcional)
- **Dependência de sistema**: **FFmpeg** (obrigatório para Whisper)

---

## VISÃO GERAL

Modelos multimodais em **5 notebooks novos** (nenhum migrado):

1. **Vision-Language** — BLIP para captioning e VQA (`01`)
2. **Geração de imagem** — Diffusion teórico (`02`)
3. **Áudio** — Whisper (STT) + gTTS/pyttsx3 (TTS) (`03`)
4. **CLIP** — busca multimodal e zero-shot (`04`)
5. **Caso de uso** — busca em pasta de imagens locais (`05`)

Todos os notebooks usam **modelos pequenos** que rodam em CPU.

---

## LIMITAÇÕES CONHECIDAS

### 1. GPU não suportada

A GeForce 930M (Maxwell, compute capability 5.x) **não é suportada** pelo
PyTorch 2.9.1+cu128 (que exige compute capability ≥ 7.0). Isso causa:

- `torch.cuda.is_available()` retorna `True` (o driver está instalado)
- Mas ao rodar modelos, dá `CUDA error: no kernel image is available`

**Solução aplicada**: `DEVICE = 'cpu'` forçado em todos os notebooks.

### 2. Geração de imagem é teórica

Stable Diffusion em CPU leva **5-10 min por imagem**. Por isso o notebook `02`
é **teórico** — o código está comentado, mas funciona em GPU.

### 3. CLIP base é inglês-cêntrico

O `openai/clip-vit-base-patch32` foi treinado em **inglês**. Queries em português
funcionam, mas com **scores mais baixos** e mais erros.

- "um cachorro" → acerta
- "um gato" → pode errar
- "a cat" → acerta

### 4. Whisper alucina em áudio ruidoso

Whisper pode **inventar texto** em áudios com muito ruído ou silêncio.
Solução: VAD (Voice Activity Detection) ou pré-processar o áudio.

### 5. `torchaudio` precisa da versão exata

O `torchaudio` deve ter a **mesma versão** do `torch` e a **mesma variante CUDA**.
Caso contrário, dá `partially initialized module 'torchaudio' has no attribute 'lib'`.

**Solução**: `pip install torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128 --force-reinstall`

### 6. FFmpeg é obrigatório

Whisper não consegue ler áudio sem FFmpeg. Sem ele, dá:
`FileNotFoundError: [WinError 2] The system cannot find the file specified`

---

## NOTEBOOKS

### 01_vision_language_models.ipynb

**Objetivo**: introduzir VLMs (modelos que entendem imagem + texto).

#### Modelos usados
- `Salesforce/blip-image-captioning-base` — gera legenda da imagem
- `Salesforce/blip-vqa-base` — responde perguntas sobre a imagem

#### Conceitos
- **Image captioning**: gerar legenda
- **Visual Question Answering (VQA)**: responder perguntas
- Comparação BLIP base vs large vs LLaVA vs GPT-4V

#### Resultados obtidos
- VQA do cachorro: "dog", "tan", "sitting" — **3/3 corretos**
- Tempo: 2-6s por inferência em CPU

#### Limitações
- BLIP base alucina em imagens complexas
- Responde em **inglês** (não PT-BR)
- VQA simples, não raciocina sobre a imagem

#### Bibliotecas
`transformers`, `torch`, `Pillow`, `requests`

---

### 02_geracao_de_imagem.ipynb

**Objetivo**: explicar difusão e geração de imagem (teórico).

#### Conceitos
- **Forward (treino)**: adiciona ruído gradualmente
- **Reverse (geração)**: remove ruído passo a passo
- **Parâmetros**: `num_inference_steps`, `guidance_scale`, `seed`
- **Modelos**: SD 1.5, SDXL, DALL-E 3, Midjourney

#### Código comentado
- Stable Diffusion (`diffusers`)
- SDXL Turbo
- DALL-E 3 (API OpenAI)

#### Limitações
- **CPU é inviável** (5-10 min por imagem)
- GPU necessária (4 GB+ para SD 1.5)

#### Bibliotecas
`torch`, `matplotlib` (não usa `diffusers` em runtime)

---

### 03_audio_stt_tts.ipynb

**Objetivo**: transcrição de áudio (STT) e síntese de voz (TTS).

#### Modelos usados
- **Whisper tiny** (39M) — STT
- **gTTS** — TTS via API do Google
- **pyttsx3** — TTS offline

#### Conceitos
- **STT (Speech-to-Text)**: áudio → texto
- **TTS (Text-to-Speech)**: texto → áudio
- **Alucinação do Whisper**: inventa texto em áudio ruidoso

#### Resultados obtidos
- Transcrição do áudio JFK (inglês) — funciona em ~5-10s
- gTTS: gera MP3 em ~2s
- pyttsx3: gera WAV (voz robótica)

#### Pré-requisito
**FFmpeg instalado** (obrigatório). Sem ele, dá `FileNotFoundError`.

#### Bibliotecas
`openai-whisper`, `soundfile`, `gTTS`, `pyttsx3`

#### Estrutura de pastas
Arquivos em `data/audio/` (não soltos em `data/`).

---

### 04_embeddings_clip.ipynb

**Objetivo**: usar CLIP para busca multimodal e zero-shot classification.

#### Modelo usado
`openai/clip-vit-base-patch32` (150M)

#### Conceitos
- **CLIP** alinha imagem e texto no mesmo espaço vetorial
- **Busca texto → imagem** (comparação de embeddings)
- **Zero-shot classification** (comparar com descrições)

#### Resultados obtidos
- Busca "a dog" → cachorro (score 0.266) ✅
- Zero-shot: "a dog" 98.6% de confiança ✅

#### Armadilha do transformers 4.57.6
`get_image_features()` e `get_text_features()` retornam `BaseModelOutputWithPooling`,
**não** um tensor direto. É preciso acessar `.pooler_output`.

```python
out = model_clip.get_image_features(**inputs)
emb = out.pooler_output   # ← aqui
```

**Bibliotecas**

`transformers`, `torch`, `Pillow`, `requests`

---

### 05_casos_de_uso_multimodal.ipynb

**Objetivo:** buscar imagens locais por descrição textual.

#### Conceitos

* **Indexação:** gerar embedding de cada imagem, salvar em .npz

* **Busca por texto:** comparar embedding do texto com todos os embeddings

* **Busca por imagem:** mesma lógica, usando embedding da imagem

#### Resultados obtidos

* "um cachorro" → cachorro ✅

* "uma pessoa" → pessoa ✅

* "uma cidade" → cidade ✅

* "um gato" → pessoa ❌ (gato em 3º — CLIP base confunde)

#### Como integrar com RAG

* ChromaDB suporta múltiplos tipos de chunk

* Adicionar tipo: 'imagem' com embedding CLIP da descrição

* Não implementado neste notebook (fica como roadmap)

**Bibliotecas**

`transformers`, `torch`, `Pillow`, `numpy`, `requests`, `matplotlib`

---

### LIÇÕES APRENDIDAS E ROADMAP

#### O que funcionou

* ✅ BLIP base em CPU (captioning + VQA)

* ✅ Whisper tiny em CPU (STT)

* ✅ gTTS (TTS natural via Google)

* ✅ CLIP base em CPU (busca multimodal)

* ✅ Indexação + busca de imagens locais

#### O que não funcionou (por limitação de hardware)

* ❌ GPU (GeForce 930M não suportada pelo PyTorch 2.9.1+cu128)

* ❌ Geração de imagem em CPU (inviável)

* ❌ Modelos grandes (LLaVA, CLIP large, Whisper large)

#### Roadmap: com GPU

Se você tiver GPU (≥ 8 GB VRAM):

1. **Geração de imagem** — descomentar o código do 02

2. **CLIP large** — melhor acurácia

3. **BLIP large** — melhor captioning

4. **LLaVA 7B** — VQA geral

5. **Whisper large** — melhor STT

#### Roadmap: RAG multimodal

* Adicionar tipo: 'imagem' no ChromaDB

* Usar CLIP para embedding de imagens

* Busca combinada: texto ↔ imagem ↔ documento

* Caso de uso: buscar fotos de projetos, diagramas, screenshots

---

### ARQUITETURA SHARED

**`shared/bootstrap.py`**

Usado em todos os notebooks. Resolve PROJETO_BASE e caminhos.

**`shared/llm_factory.py`**

Usado no notebook 03 (pipeline STT → LLM → TTS).

---

### PADRÕES DE CÓDIGO

#### Captioning (BLIP)

```python
from transformers import BlipProcessor, BlipForConditionalGeneration

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

inputs = processor(imagem, return_tensors="pt").to(DEVICE)
out = model.generate(**inputs, max_new_tokens=50)
legenda = processor.decode(out[0], skip_special_tokens=True)
```

#### VQA (BLIP)

```python
inputs = processor(imagem, pergunta, return_tensors="pt").to(DEVICE)
out = model.generate(**inputs)
resposta = processor.decode(out[0], skip_special_tokens=True)
```

#### STT (Whisper)

```python
import whisper

model = whisper.load_model("tiny")
resultado = model.transcribe("audio.wav")
print(resultado["text"])
```

#### TTS (gTTS)

```python
from gtts import gTTS

tts = gTTS(text="Olá, mundo", lang="pt", slow=False)
tts.save("saida.mp3")
```

#### CLIP (transformers 4.57.6)

```python
from transformers import CLIPProcessor, CLIPModel

processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

# Embedding de imagem
out = model.get_image_features(**processor(images=img, return_tensors="pt"))
emb = out.pooler_output    # ← atenção!

# Embedding de texto
out = model.get_text_features(**processor(text="a dog", return_tensors="pt"))
emb = out.pooler_output
```

---

### FAQ

**Q: Por que os notebooks usam `DEVICE = 'cpu'` em vez de `'cuda'`?**
A: A GeForce 930M não é suportada pelo PyTorch 2.9.1+cu128 (compute capability < 7.0).
Usar `'cuda'` causa `CUDA error: no kernel image is available`.

**Q: O que é o `erro partially initialized module 'torchaudio'`?**
A: O `torchaudio` está numa versão incompatível com o `torch`. Solução:
`pip install torchaudio==2.9.1 --index-url .../cu128 --force-reinstall`.

**Q: Por que o Whisper deu `FileNotFoundError`?**
A: Falta o **FFmpeg**. Solução: `winget install --id Gyan.FFmpeg --source winget`.

**Q: O que é `BaseModelOutputWithPooling`?**
A: Objeto retornado pelo `get_image_features()` / `get_text_features()` no
transformers 4.57.6. O tensor está em `.pooler_output`.

**Q: Posso usar CLIP em português?**
A: Sim, mas com scores mais baixos. O CLIP base é treinado em inglês.
Modelos multilíngues (AltCLIP) funcionam melhor em PT.

**Q: Por que "um gato" trouxe "pessoa" no 05?**
A: O CLIP base confunde em imagens ambíguas. Modelos maiores (CLIP large)
acertariam mais.

**Q: Como indexar imagens em produção?**
A: Salvar embeddings em ChromaDB (em vez de .npz) e integrar com o RAG.
Ver "Roadmap: RAG multimodal".

**Q: Posso usar BLIP em português?**
A: Não — BLIP responde em inglês. Para português, precisaria de um modelo
multilíngue (raro) ou tradução da resposta.

**Q: Qual a diferença entre BLIP e CLIP?**
A: **BLIP** gera texto a partir de imagem (captioning, VQA). CLIP gera
embeddings — não gera texto. São complementares.

**Q: Por que Stable Diffusion em CPU é inviável?**
A: 5-10 min por imagem. Em GPU, 5-10s. Por isso o notebook 02 é teórico.

**Q: O que é zero-shot classification?**
A: Classificar imagens em categorias sem treinar. Compara embedding da imagem
com embeddings das descrições das classes.

**Q: Como tratar alucinação do Whisper?**
A: Pré-processar o áudio (remover silêncio, ruído) ou usar VAD
(Voice Activity Detection).

**Q: O gTTS precisa de internet?**
A: Sim — usa a API do Google Translate. Para uso offline, usar `pyttsx3`.

**Q: Posso usar gTTS comercialmente?**
A: Verificar os termos do Google Translate. Para produção, considerar serviços
pagos (Azure TTS, Amazon Polly).

**Q: O que é `data/audio/` e `data/imagens/`?**
A: Pastas para organizar os arquivos de exemplo. O 03 usa `data/audio/` e
o 05 usa `data/imagens/`. Não ficam soltos em `data/`.

---

### TAGS DE BUSCA

`#multimodal #vision-language #vlm #clip #blip #llava`
`#image-captioning #vqa #visual-question-answering #zero-shot`
`#busca-multimodal #image-to-image #text-to-image #diffusion`
`#stable-diffusion #sdxl #dall-e #midjourney #num-inference-steps`
`#guidance-scale #seed #negative-prompt #stt #tts #speech-to-text`
`#text-to-speech #whisper #gtts #pyttsx3 #ffmpeg #audio`
`#base-model-output-with-pooling #pooler-output #transformers-4-57`
`#torchaudio-incompativel #cuda-no-kernel-image #geforce-930m`
`#cpu-only #limites-de-hardware #modelos-pequenos`
`#eai-07 #06-multimodal #submodulo-multimodal`

---

### Versão: 2.0

**Módulo pai:** EAI_07_GenAI_e_LLM
**Submódulo:** 06_Multimodal
**Última atualização:** Outubro 2026

---
