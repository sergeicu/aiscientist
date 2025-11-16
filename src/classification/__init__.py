"""Clinical Trial Classification Module.

This module provides functionality for classifying PubMed articles as
clinical trials using local LLM models (Ollama).
"""

from .classifier import ArticleProcessor
from .models import Article, ClassificationResult, TrialDetails
from .config import Config
from .ollama_client import OllamaClient

__all__ = [
    'ArticleProcessor',
    'Article',
    'ClassificationResult',
    'TrialDetails',
    'Config',
    'OllamaClient',
]
