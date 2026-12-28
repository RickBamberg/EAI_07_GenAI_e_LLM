"""
chatbot_lib.py
==============
Lógica do Chatbot RAG do projetão ESPECIALISTA_EM_IA.

Extraído do notebook `notebooks/chatbot_rag.ipynb` para ser reutilizado
pelo `app.py` (Streamlit) e por scripts.

Uso:
    from chatbot_lib import ChatbotRAG
    
    bot = ChatbotRAG()
    resultado = bot.perguntar("O que é RAG?")
    print(resultado['resposta'])
    print(resultado['fontes'])
"""

import os
import json
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from shared.llm_factory import chat


# ── Caminhos ──────────────────────────────────────────────────────────────────
# Sobe a árvore para encontrar `shared/`
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE
while _ROOT != _ROOT.parent and not (_ROOT / 'shared').is_dir():
    _ROOT = _ROOT.parent

PROJETO_BASE = _ROOT
DATA_DIR = _HERE / 'data'
CHROMA_PATH = DATA_DIR / 'chroma_db'
HISTORICO_PATH = DATA_DIR / 'historico.json'

DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PATH.mkdir(parents=True, exist_ok=True)

COLLECTION_NAME = 'chatbot_docs'


# ── Prompt do sistema ─────────────────────────────────────────────────────────
SYSTEM_PROMPT = """Você é um assistente técnico especializado no projeto ESPECIALISTA_EM_IA.

REGRAS:
- Responda em português, de forma clara e objetiva
- Use o contexto fornecido como base principal
- Se o contexto não cobrir a pergunta, diga claramente
- Cite as fontes quando relevante (módulo ou arquivo)
- Seja técnico mas acessível
"""


# ── Chunking ──────────────────────────────────────────────────────────────────
def chunk_por_secao(texto: str) -> list:
    """Divide um markdown em seções por cabeçalho `#`."""
    chunks, titulo, linhas = [], 'Introdução', []
    for linha in texto.split('\n'):
        if linha.startswith('#'):
            if linhas:
                c = ' '.join(linhas).strip()
                if c:
                    chunks.append({'titulo': titulo, 'conteudo': c})
            titulo, linhas = linha.lstrip('#').strip(), []
        elif linha.strip():
            linhas.append(linha.strip())
    if linhas:
        c = ' '.join(linhas).strip()
        if c:
            chunks.append({'titulo': titulo, 'conteudo': c})
    return chunks


def encontrar_agent_contexts(pasta_raiz: Path) -> list:
    """Encontra todos os AGENT_CONTEXT.md do projetão."""
    encontrados, ignorar = [], {
        '.git', 'venv', '.venv', '__pycache__', 'node_modules',
        'data', 'shared', '.ipynb_checkpoints',
    }
    for raiz, dirs, arquivos in os.walk(pasta_raiz):
        dirs[:] = [d for d in dirs if d not in ignorar and not d.startswith('.')]
        if 'AGENT_CONTEXT.md' in arquivos:
            partes = raiz.replace('\\', '/').split('/')
            modulo = next((p for p in partes if p.startswith('EAI_')), os.path.basename(raiz))
            caminho = os.path.join(raiz, 'AGENT_CONTEXT.md')
            caminho_rel = os.path.relpath(caminho, pasta_raiz).replace('\\', '/')
            encontrados.append((modulo, caminho, caminho_rel))
    return sorted(encontrados)


# ── Classe principal ──────────────────────────────────────────────────────────
class ChatbotRAG:
    """Chatbot RAG com histórico de conversa."""

    def __init__(self, top_k: int = 5, filtro_modulo: str = None):
        self.top_k = top_k
        self.filtro_modulo = filtro_modulo
        self.historico = []
        self._modelo_emb = None
        self._collection = None

    # ── Inicialização lazy ──────────────────────────────────────────────────
    def _get_modelo(self):
        if self._modelo_emb is None:
            self._modelo_emb = SentenceTransformer(
                'all-MiniLM-L6-v2', device='cpu'
            )
        return self._modelo_emb

    def _get_collection(self):
        if self._collection is None:
            client = chromadb.PersistentClient(path=str(CHROMA_PATH))
            self._collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={'hnsw:space': 'cosine'},
            )
        return self._collection

    # ── Indexação ───────────────────────────────────────────────────────────
    def indexar(self, force: bool = False) -> int:
        """Indexa os AGENT_CONTEXT.md. Retorna o total de chunks."""
        collection = self._get_collection()
        if collection.count() > 0 and not force:
            print(f"Banco já populado ({collection.count()} chunks). Pulando indexação.")
            return collection.count()

        modelo = self._get_modelo()
        arquivos = encontrar_agent_contexts(PROJETO_BASE)
        total = 0

        for modulo, caminho_abs, caminho_rel in arquivos:
            with open(caminho_abs, 'r', encoding='utf-8') as f:
                conteudo = f.read()

            chunks = chunk_por_secao(conteudo)
            if not chunks:
                continue

            textos = [c['conteudo'] for c in chunks]
            embs = modelo.encode(textos, normalize_embeddings=True).tolist()

            slug = caminho_rel.replace('/', '__').replace('.', '_')
            ids = [f"{slug}__chunk_{i:04d}" for i in range(len(chunks))]
            metadatas = [
                {'modulo': modulo, 'titulo': c['titulo'], 'arquivo': caminho_rel}
                for c in chunks
            ]

            collection.upsert(ids=ids, embeddings=embs,
                              documents=textos, metadatas=metadatas)
            total += len(chunks)

        return collection.count()

    # ── Busca ───────────────────────────────────────────────────────────────
    def buscar(self, pergunta: str, top_k: int = None) -> list:
        """Busca chunks relevantes para a pergunta."""
        top_k = top_k or self.top_k
        collection = self._get_collection()
        modelo = self._get_modelo()

        emb = modelo.encode([pergunta], normalize_embeddings=True).tolist()
        kwargs = dict(
            query_embeddings=emb,
            n_results=top_k,
            include=['documents', 'metadatas', 'distances'],
        )
        if self.filtro_modulo:
            kwargs['where'] = {'modulo': {'$eq': self.filtro_modulo}}

        resultado = collection.query(**kwargs)

        chunks = []
        for doc, meta, dist in zip(
            resultado['documents'][0],
            resultado['metadatas'][0],
            resultado['distances'][0],
        ):
            chunks.append({
                'contexto': doc,
                'modulo': meta.get('modulo', ''),
                'titulo': meta.get('titulo', ''),
                'arquivo': meta.get('arquivo', ''),
                'score': round(1.0 - (dist / 2.0), 3),
            })
        return chunks

    # ── Resposta ────────────────────────────────────────────────────────────
    def perguntar(self, pergunta: str) -> dict:
        """Responde uma pergunta e atualiza o histórico."""
        t0 = time.perf_counter()
        chunks = self.buscar(pergunta)
        t_busca = time.perf_counter() - t0

        # Monta contexto
        if chunks:
            contexto = '\n\n---\n\n'.join(
                f'[{c["modulo"]} — {c["titulo"]}]\n{c["contexto"]}'
                for c in chunks
            )
            prompt = f'Contexto:\n\n{contexto}\n\n---\n\nPergunta: {pergunta}'
        else:
            prompt = pergunta

        # Chama LLM com histórico
        mensagens = []
        for m in self.historico[-6:]:
            mensagens.append(f"{m['role']}: {m['content']}")
        if mensagens:
            prompt = '\n\nHistórico recente:\n' + '\n'.join(mensagens) + '\n\n---\n\n' + prompt

        t0 = time.perf_counter()
        resposta = chat(prompt, system=SYSTEM_PROMPT, max_tokens=1000)
        t_geracao = time.perf_counter() - t0

        # Atualiza histórico
        self.historico.append({'role': 'user', 'content': pergunta})
        self.historico.append({'role': 'assistant', 'content': resposta})
        if len(self.historico) > 20:
            self.historico = self.historico[-20:]

        return {
            'resposta': resposta,
            'fontes': chunks,
            'tempo_busca': round(t_busca, 2),
            'tempo_geracao': round(t_geracao, 2),
        }

    # ── Histórico ───────────────────────────────────────────────────────────
    def salvar_historico(self):
        """Salva o histórico em disco."""
        with open(HISTORICO_PATH, 'w', encoding='utf-8') as f:
            json.dump(self.historico, f, ensure_ascii=False, indent=2)

    def carregar_historico(self):
        """Carrega o histórico do disco."""
        if HISTORICO_PATH.exists():
            with open(HISTORICO_PATH, 'r', encoding='utf-8') as f:
                self.historico = json.load(f)

    def limpar_historico(self):
        """Apaga o histórico (memória e disco)."""
        self.historico = []
        if HISTORICO_PATH.exists():
            HISTORICO_PATH.unlink()
