# 06 — Multimodal (Visão, Áudio e Linguagem)

**Submódulo de** `EAI_07_GenAI_e_LLM`  
**Ambiente:** `esp_ai` (Python 3.11)

---

## O que você vai aprender

Modelos multimodais processam mais de um tipo de dado: **imagem + texto**,
**áudio + texto**, ou os três. Este submódulo cobre as principais arquiteturas
e tarefas, sempre com foco no que roda na sua máquina.

O submódulo tem **5 notebooks**:

| # | Notebook | Foco |
|---|---|---|
| 01 | `01_vision_language_models.ipynb` | BLIP: image captioning e VQA |
| 02 | `02_geracao_de_imagem.ipynb` | Diffusion: Stable Diffusion, DALL-E (teórico) |
| 03 | `03_audio_stt_tts.ipynb` | Whisper (STT) + gTTS / pyttsx3 (TTS) |
| 04 | `04_embeddings_clip.ipynb` | CLIP: busca multimodal e zero-shot |
| 05 | `05_casos_de_uso_multimodal.ipynb` | Busca em imagens locais com CLIP |

---

## ⚠️ Limitações do ambiente

Este submódulo foi desenvolvido numa máquina **sem GPU CUDA suportada**
(GeForce 930M, 2 GB, Maxwell). Isso significa:

- **Geração de imagem** é **teórica** (Stable Diffusion em CPU leva 5-10 min)
- **Modelos pequenos** são usados em todos os notebooks (BLIP base, CLIP base, Whisper tiny)
- **`torchaudio`** precisa da versão exata do `torch` (2.9.1+cu128)

Com GPU, o mesmo código roda com modelos maiores (BLIP large, CLIP large,
Stable Diffusion, Whisper large) e muito mais rápido.

---

## Pré-requisitos

- Ambiente `esp_ai` ativo
- Submódulo `04_RAG` concluído (conceito de embeddings)
- **FFmpeg** instalado (necessário para o notebook `03` — Whisper)

### Instalação das dependências

```bash
# Já instalado
pip install transformers torch torchvision pillow sentence-transformers

# Para o notebook 03 (áudio)
pip install openai-whisper soundfile gTTS pyttsx3

# Para o notebook 02 (geração de imagem — só se tiver GPU)
pip install diffusers accelerate
```

### FFmpeg (obrigatório para o notebook 03)

**O Whisper precisa do FFmpeg para ler áudio:**

```powershell
# Windows (winget)
winget install --id Gyan.FFmpeg --source winget

# Verificar
ffmpeg -version
```

---

## Conceitos-chave

**Modelo multimodal** — Processa mais de um tipo de dado (imagem + texto, áudio + texto).

**CLIP** — Alinha imagem e texto no mesmo espaço vetorial. Usado para busca e zero-shot.

**BLIP** — Gera texto a partir de imagem (captioning e VQA).

**Whisper** — Transcreve áudio em texto (STT). Open-source da OpenAI.

**gTTS** — Text-to-speech usando a API do Google (precisa de internet).

**Diffusion** — Processo de geração de imagem: adicionar ruído (treino) + remover ruído (geração).

**Zero-shot classification** — Classificar imagens em categorias sem treinar, comparando embeddings.

---

## Modelos usados

| Modelo	| Tamanho	| Tarefa	| CPU   | 
|---|---|---|---|
| Salesforce/blip-image-captioning-base	| 990 MB	| Captioning	| ✅    | 
| Salesforce/blip-vqa-base	| 990 MB	| VQA	| ✅    | 
| openai/clip-vit-base-patch32	| 600 MB	| Busca multimodal	| ✅    | 
| whisper-tiny	| 75 MB	| STT	| ✅  | 
| stable-diffusion-v1-5 (teórico)	| 4 GB	| Geração	| ❌ (precisa GPU)  | 

---

## Referências

**CLIP** — OpenAI

**BLIP** — Salesforce

**Whisper** — OpenAI

**Diffusers** — Hugging Face

**Documentação do FFmpeg**

---