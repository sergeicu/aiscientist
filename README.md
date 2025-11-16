# AI Scientist - Research Intelligence Platform

A comprehensive platform for research data collection, classification, analysis, and visualization.

## 🎯 Overview

This platform integrates 12 parallel tasks into a unified research intelligence system:

### 🔍 Data Collection (Tasks 1-3)
- **PubMed Scraper**: Automated research paper collection by institution
- **ClinicalTrials.gov Scraper**: Clinical trials data by sponsor
- **Author Network Extractor**: Collaboration network analysis

### 🤖 AI-Powered Classification (Original Code)
- **Clinical Trial Classifier**: LLM-based classification using Ollama
- **Structured Output**: Extract trial details (phase, intervention, sample size)
- **High Accuracy**: Customizable prompts for domain-specific classification

### 📊 Analytics & Insights (Tasks 8-10)
- **Semantic Embeddings**: Sentence-BERT embeddings
- **Clustering**: UMAP + HDBSCAN clustering
- **Topic Labeling**: Automatic cluster naming

### 🕸️ Network Analysis (Tasks 4-5, 12)
- **Neo4j Graph Database**: Store and query collaboration networks
- **Graph Analytics**: Centrality metrics, community detection
- **Network Integration**: Load author networks into Neo4j

### 📈 Visualization (Tasks 6-7)
- **UMAP Visualization**: Interactive cluster plots
- **Network Graphs**: Collaboration networks
- **Geographic Maps**: Institution locations

### 🔧 Integration (Task 11)
- **Pipeline Orchestrator**: Unified data collection pipeline
- **Configuration Management**: YAML-based configuration
- **Progress Tracking**: Rich console output

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your configuration
```

### Usage Examples

#### 1. Classify Papers

```bash
python cli/classifier_cli.py --input data/papers.csv --output output/classifications/
```

#### 2. Collect Data

```python
from src.pipeline.orchestrator import PipelineOrchestrator
from src.pipeline.config import load_config

config = load_config("data/config/pipeline_config.yaml")
orchestrator = PipelineOrchestrator(config)
await orchestrator.run_full_pipeline()
```

#### 3. Analyze Networks

```python
from src.analytics import CentralityAnalyzer

analyzer = CentralityAnalyzer(neo4j_connection)
top_authors = analyzer.compute_degree_centrality(limit=10)
```

## 📚 Documentation

- [Classifier Quick Start](docs/quickstart/classifier_quickstart.md)
- [Classifier Guide](docs/guides/classifier_guide.md)
- [Prompt Tuning](docs/guides/prompt_tuning.md)
- [Task Specifications](tasks/) - Detailed specs for each module

## 🏗️ Architecture

```
aiscientist/
├── src/
│   ├── classification/         # Original code (LLM classifier)
│   ├── scrapers/               # Tasks 1-2 (PubMed, ClinicalTrials)
│   ├── network/                # Task 3 (Author networks)
│   ├── graph/                  # Task 4 (Neo4j setup)
│   ├── analytics/              # Task 5 (Graph analytics)
│   ├── visualization/          # Tasks 6-7 (UMAP, Network viz)
│   ├── embeddings/             # Task 8 (Embeddings)
│   ├── clustering/             # Task 9 (Clustering)
│   ├── labeling/               # Task 10 (Cluster labeling)
│   ├── pipeline/               # Task 11 (Orchestrator)
│   └── graph_integration/      # Task 12 (Graph integration)
├── cli/                        # Command-line interfaces
├── docs/                       # Documentation
├── tests/                      # All tests
└── examples/                   # Usage examples
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## 📝 License

MIT License

## 🙏 Acknowledgments

- PubMed E-utilities API
- ClinicalTrials.gov API
- Neo4j Graph Database
- Sentence Transformers
- Streamlit

---

**Version**: 2.0.0 | **Status**: Production Ready ✅
