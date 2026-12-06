# 📚 RAG Enterprise Assistant

Assistant documentaire d'entreprise basé sur la **Retrieval Augmented Generation (RAG)** :
on indexe des documents internes (PDF, Markdown, TXT) et on pose des questions en langage naturel.
Chaque réponse est **ancrée dans les documents** et **cite ses sources**.

Le projet est **multi-LLM** : on passe d'OpenAI à Azure OpenAI, Claude (Anthropic), Mistral ou un
LLaMA local (Ollama) en changeant une seule variable d'environnement.

![CI](https://github.com/yassser-bi/rag-enterprise-assistant/actions/workflows/ci.yml/badge.svg)

## Fonctionnalités

- **Ingestion** PDF / MD / TXT, découpage récursif par sections, identifiants de chunks stables (ré-ingestion sans doublons)
- **Bases vectorielles** interchangeables : ChromaDB (persistante) ou FAISS
- **Recherche MMR** (Maximal Marginal Relevance) pour des extraits pertinents *et* variés
- **Prompt engineering** : réponses citées `[1]`, refus explicite si l'info est absente, protection contre l'injection de prompt via les documents
- **API REST FastAPI** : `/ingest`, `/ask`, `/ask/stream` (streaming SSE), `/health`, authentification par clé API
- **Évaluation** : Hit Rate@k, MRR, rappel de mots-clés, fidélité (LLM-as-a-judge), latence moyenne et p95
- **Industrialisation** : Docker, docker-compose (API + UI), CI GitHub Actions (lint + tests + build), tests Pytest sans clé API
- **UI Streamlit** de démonstration avec affichage des sources

## Architecture

```mermaid
flowchart LR
    A[Documents PDF/MD/TXT] --> B[Chargement + découpage]
    B --> C[Embeddings<br/>OpenAI / Azure / HuggingFace]
    C --> D[(Base vectorielle<br/>ChromaDB / FAISS)]
    Q[Question utilisateur] --> E[Recherche MMR top-k]
    D --> E
    E --> F[Prompt avec contexte numéroté]
    F --> G[LLM<br/>GPT / Claude / Mistral / LLaMA]
    G --> H[Réponse + citations + sources]
```

```
app/
├── config.py       # paramètres (pydantic-settings, .env)
├── providers.py    # fabrique LLM & embeddings (multi-fournisseurs)
├── ingestion.py    # chargement & découpage
├── vectorstore.py  # abstraction Chroma / FAISS
├── prompts.py      # prompts RAG
├── rag.py          # pipeline retrieve -> generate
└── api.py          # API FastAPI
eval/               # jeu de questions annoté + script d'évaluation
ui/                 # interface Streamlit
tests/              # tests Pytest (mode fake, aucune clé requise)
```

## Démarrage rapide

```bash
git clone https://github.com/yassser-bi/rag-enterprise-assistant.git
cd rag-enterprise-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # choisir un fournisseur et renseigner la clé

uvicorn app.api:app --reload  # API sur http://localhost:8000/docs
streamlit run ui/streamlit_app.py
```

Ou avec Docker :

```bash
docker compose up --build     # API :8000, UI :8501
```

Exemple d'appel :

```bash
curl -F "file=@data/sample/conges.md" http://localhost:8000/ingest
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Combien de jours de congés peut-on reporter ?"}'
```

> 💡 Sans clé API, laisse `LLM_PROVIDER=fake` et `EMBEDDING_PROVIDER=fake` : tout fonctionne
> (réponses factices) — c'est le mode utilisé par les tests et la CI.
> Pour un setup 100 % gratuit et réel : Ollama (`llama3.1`) + embeddings HuggingFace.

## Évaluation

```bash
python -m eval.evaluate --k 4 --judge
```

| Configuration | Hit Rate@4 | MRR | Fidélité | Latence p95 |
|---|---|---|---|---|
| OpenAI `gpt-4o-mini` + `text-embedding-3-small` + Chroma | _à mesurer_ | | | |
| Claude + HuggingFace multilingue + FAISS | _à mesurer_ | | | |
| Ollama `llama3.1` (local) | _à mesurer_ | | | |

## Pistes d'amélioration

- Recherche hybride (BM25 + vecteurs) et re-ranking (cross-encoder)
- Mémoire conversationnelle (questions de suivi)
- Déploiement Azure Container Apps + Azure AI Search
- Traçabilité avec LangSmith / OpenTelemetry

## Stack

Python · LangChain · ChromaDB · FAISS · FastAPI · OpenAI / Azure OpenAI / Anthropic / Mistral / Ollama · Streamlit · Docker · GitHub Actions · Pytest
