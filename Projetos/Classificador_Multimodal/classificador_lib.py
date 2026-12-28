"""
classificador_lib.py
====================
Lógica do Classificador Multimodal do projetão ESPECIALISTA_EM_IA.

3 modos:
1. Classificar (zero-shot com CLIP)
2. Buscar por texto (CLIP)
3. Descrever (BLIP)

Uso:
    from classificador_lib import ClassificadorMultimodal
    
    clf = ClassificadorMultimodal()
    imagem = clf.carregar_imagem(url="...")
    resultado = clf.analisar(imagem)
    print(resultado['descricao'])
"""

import time
import requests
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    CLIPProcessor, CLIPModel,
    BlipProcessor, BlipForConditionalGeneration,
)

# Força CPU (a GeForce 930M não é suportada)
DEVICE = 'cpu'

CATEGORIAS_DEFAULT = ["a dog", "a cat", "a bird", "a car", "a tree", "a person"]

IMAGENS_BUSCA_DEFAULT = [
    "https://images.unsplash.com/photo-1552053831-71594a27632d?w=300",
    "https://images.unsplash.com/photo-1518717758536-85ae29035b6d?w=300",
    "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=300",
    "https://images.unsplash.com/photo-1519681393784-d120267933ba?w=300",
    "https://images.unsplash.com/photo-1544005313-94ddf0286df2?w=300",
    "https://images.unsplash.com/photo-1449824913935-59a10b8d2000?w=300",
]


def normalizar(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


class ClassificadorMultimodal:
    """Classificador multimodal com CLIP + BLIP."""

    def __init__(self):
        self._clip_model = None
        self._clip_processor = None
        self._blip_model = None
        self._blip_processor = None
        self._imagens_idx = None
        self._embeddings_idx = None

    # ── Inicialização lazy ──────────────────────────────────────────────────
    def _get_clip(self):
        if self._clip_model is None:
            self._clip_model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32"
            ).to(DEVICE)
            self._clip_processor = CLIPProcessor.from_pretrained(
                "openai/clip-vit-base-patch32"
            )
        return self._clip_model, self._clip_processor

    def _get_blip(self):
        if self._blip_model is None:
            self._blip_model = BlipForConditionalGeneration.from_pretrained(
                "Salesforce/blip-image-captioning-base"
            ).to(DEVICE)
            self._blip_processor = BlipProcessor.from_pretrained(
                "Salesforce/blip-image-captioning-base"
            )
        return self._blip_model, self._blip_processor

    # ── Carregar imagem ─────────────────────────────────────────────────────
    def carregar_imagem(self, url: str = None, arquivo: Path = None) -> Image.Image:
        """Carrega imagem de URL ou arquivo."""
        if url:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            return Image.open(BytesIO(r.content)).convert("RGB")
        elif arquivo:
            return Image.open(arquivo).convert("RGB")
        raise ValueError("Forneça url ou arquivo.")

    # ── Embeddings ──────────────────────────────────────────────────────────
    def embedding_imagem(self, imagem: Image.Image) -> np.ndarray:
        model, proc = self._get_clip()
        inputs = proc(images=imagem, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model.get_image_features(**inputs)
            emb = out.pooler_output
        return emb.cpu().numpy().flatten()

    def embedding_texto(self, texto: str) -> np.ndarray:
        model, proc = self._get_clip()
        inputs = proc(text=texto, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            out = model.get_text_features(**inputs)
            emb = out.pooler_output
        return emb.cpu().numpy().flatten()

    # ── Modo 1: Classificar ─────────────────────────────────────────────────
    def classificar(self, imagem: Image.Image, categorias: list[str] = None) -> dict:
        """Classifica imagem em categorias (zero-shot)."""
        categorias = categorias or CATEGORIAS_DEFAULT
        model, proc = self._get_clip()

        inputs = proc(
            text=categorias, images=imagem,
            return_tensors="pt", padding=True,
        ).to(DEVICE)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1).cpu().numpy()[0]

        return {cat: float(p) for cat, p in zip(categorias, probs)}

    # ── Modo 2: Buscar ──────────────────────────────────────────────────────
    def indexar_imagens(self, urls: list[str] = None):
        """Indexa imagens para busca por texto."""
        urls = urls or IMAGENS_BUSCA_DEFAULT
        self._imagens_idx = [self.carregar_imagem(url=u) for u in urls]
        self._embeddings_idx = [normalizar(self.embedding_imagem(img)) for img in self._imagens_idx]

    def buscar_por_texto(self, query: str, top_k: int = 3) -> list:
        """Busca imagens similares a uma query textual."""
        if self._embeddings_idx is None:
            self.indexar_imagens()

        emb_query = normalizar(self.embedding_texto(query))
        scores = [np.dot(emb_query, emb) for emb in self._embeddings_idx]
        top_idx = np.argsort(scores)[::-1][:top_k]

        return [
            {
                "idx": int(i),
                "score": float(scores[i]),
                "imagem": self._imagens_idx[i],
            }
            for i in top_idx
        ]

    # ── Modo 3: Descrever ───────────────────────────────────────────────────
    def descrever(self, imagem: Image.Image, max_tokens: int = 50) -> str:
        """Descreve a imagem com BLIP."""
        model, proc = self._get_blip()
        inputs = proc(imagem, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_tokens)
        return proc.decode(out[0], skip_special_tokens=True)

    # ── Pipeline completo ───────────────────────────────────────────────────
    def analisar(self, imagem: Image.Image, categorias: list[str] = None) -> dict:
        """Executa os 3 modos numa imagem."""
        categorias = categorias or CATEGORIAS_DEFAULT
        t0 = time.perf_counter()

        # 1. Classificar
        classificacao = self.classificar(imagem, categorias)
        top_cat = max(classificacao.items(), key=lambda x: x[1])

        # 2. Descrever
        descricao = self.descrever(imagem)

        # 3. Buscar similares
        if self._embeddings_idx is None:
            self.indexar_imagens()
        emb = normalizar(self.embedding_imagem(imagem))
        scores = [np.dot(emb, e) for e in self._embeddings_idx]
        top_idx = np.argsort(scores)[::-1][:3]
        similares = [{"idx": int(i), "score": float(scores[i])} for i in top_idx]

        t1 = time.perf_counter()

        return {
            "classificacao": classificacao,
            "top_categoria": top_cat,
            "descricao": descricao,
            "similares": similares,
            "tempo_s": round(t1 - t0, 2),
        }
        