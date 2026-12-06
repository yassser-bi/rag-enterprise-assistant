"""Fabriques de LLM et d'embeddings : un seul point pour changer de fournisseur.

Les imports sont faits à la demande pour ne pas obliger à installer tous les SDK.
"""
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings


def get_chat_model(settings: Settings) -> BaseChatModel:
    p = settings.llm_provider
    if p == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.llm_model, temperature=settings.llm_temperature)
    if p == "azure_openai":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            azure_deployment=settings.azure_llm_deployment,
            api_version=settings.azure_openai_api_version,
            temperature=settings.llm_temperature,
        )
    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=settings.llm_model, temperature=settings.llm_temperature)
    if p == "mistral":
        from langchain_mistralai import ChatMistralAI

        return ChatMistralAI(model=settings.llm_model, temperature=settings.llm_temperature)
    if p == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
        )
    # "fake" : réponses déterministes pour les tests et la démo hors-ligne
    return FakeListChatModel(
        responses=["Réponse de démonstration (mode fake) basée sur le contexte fourni [1]."]
    )


def get_embeddings(settings: Settings) -> Embeddings:
    p = settings.embedding_provider
    if p == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model)
    if p == "azure_openai":
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_endpoint=settings.azure_openai_endpoint,
            azure_deployment=settings.azure_embedding_deployment,
            api_version=settings.azure_openai_api_version,
        )
    if p == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return DeterministicFakeEmbedding(size=384)
