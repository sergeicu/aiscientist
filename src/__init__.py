"""AI Scientist - Research Intelligence Platform.

A comprehensive platform for research data collection, classification,
analysis, and visualization.
"""

# Classification module (original code)
try:
    from .classification import (
        ArticleProcessor,
        Config as ClassifierConfig,
        Article,
        ClassificationResult,
    )
except ImportError:
    pass

__version__ = '2.0.0'

__all__ = [
    # Classification
    'ArticleProcessor',
    'ClassifierConfig',
    'Article',
    'ClassificationResult',
]
