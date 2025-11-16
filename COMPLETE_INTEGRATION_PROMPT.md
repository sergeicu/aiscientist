# Complete Integration Prompt: Merge All Tasks & Restructure Repository

**Purpose**: This prompt guides Claude to merge all 13 parallel task branches AND restructure the repository to integrate the original clinical trial classifier code into a unified, production-ready codebase.

---

## Copy-Paste Prompt for Claude

Copy everything below this line and paste it into Claude Code:

---

# Task: Complete Repository Integration

I need you to integrate my research intelligence platform by:
1. **Merging all 13 parallel task branches** into the current branch
2. **Restructuring the repository** to integrate the original classifier code with the merged tasks

## Context

### Current Situation

**Branch Structure:**
- Current branch: `claude/design-pubmed-tool-instructions-01PFJhtfpgb1Ws87qi26s9cc` (has restructuring guides)
- 13 completed task branches exist on remote:
  - `claude/task-01-pubmed-scraper-01MDZ2EoFnpn6YR3m7QREt3Q`
  - `claude/task-02-clinicaltrials-scraper-01RuUjiBwPhbZtcPVkHiYxY7`
  - `claude/task-03-author-network-01LyWDJZw7Tymr6jT2GFysPn`
  - `claude/task-04-neo4j-setup-01D5Jr9Ruq2jLNJ9aTfGjtR2`
  - `claude/task-05-graph-analytics-01D5Jr9Ruq2jLNJ9aTfGjtR2`
  - `claude/task-06-umap-viz-01DYwD5E7z5DmHuMew7Ef6D1`
  - `claude/task-07-network-geo-viz-01K8MCBorPeAuwy2WMxAQzHm`
  - `claude/task-08-embeddings-vectorstore-01SYDsesACEAQSUyBbNcFUVX`
  - `claude/task-09-clustering-01SYDsesACEAQSUyBbNcFUVX`
  - `claude/task-10-cluster-labeling-01Ee9fmjphKj329zSZWNg7sE`
  - `claude/task-11-pipeline-orchestrator-01W3cMPzHNtSJAa5H5xVHmqJ`
  - `claude/task-12-graph-integration-017n65XuCSsXQg4cTdH8WmJP`
  - And one more task branch (check with `git branch -a | grep task-`)

**Original Code:**
- Clinical trial classifier using Ollama (local LLM)
- Currently in: `main.py`, `src/*.py`, `prompts/`
- Purpose: Classify PubMed articles as clinical trials

**Tasks 1-13:**
- Complete research intelligence platform
- Data acquisition → Analytics → Dashboard
- Each task on separate branch

---

## Your Task: Execute Complete Integration

### Phase 1: Preparation & Branch Setup

**Step 1.1: Create Integration Branch**

```bash
# Ensure we're on the right starting point
git checkout claude/design-pubmed-tool-instructions-01PFJhtfpgb1Ws87qi26s9cc
git pull origin claude/design-pubmed-tool-instructions-01PFJhtfpgb1Ws87qi26s9cc

# Create new integration branch
git checkout -b claude/complete-integration-<current-session-id>

# Create backup
git branch backup/pre-integration-$(date +%Y%m%d-%H%M%S)
```

**Step 1.2: Fetch All Task Branches**

```bash
# Fetch all remote branches
git fetch --all

# List all task branches to verify
git branch -a | grep -E "claude/task-"
```

**Step 1.3: Create Directory Structure for Integration**

```bash
# Create new directories for the final structure
mkdir -p docs/{quickstart,guides,architecture}
mkdir -p src/{classification,common}
mkdir -p prompts/classification
mkdir -p cli
mkdir -p output/classifications
mkdir -p data/raw/csv_imports
mkdir -p scripts
mkdir -p examples
```

---

### Phase 2: Merge All 13 Tasks (Wave-Based Approach)

Merge tasks in dependency order to avoid conflicts.

**Wave 1: Core Independent Modules (7 tasks)**

These have no dependencies on each other:

```bash
# Task 1: PubMed Scraper
git merge origin/claude/task-01-pubmed-scraper-01MDZ2EoFnpn6YR3m7QREt3Q \
  --no-ff -m "Merge Task 1: PubMed Institutional Scraper"

# Task 2: ClinicalTrials Scraper
git merge origin/claude/task-02-clinicaltrials-scraper-01RuUjiBwPhbZtcPVkHiYxY7 \
  --no-ff -m "Merge Task 2: ClinicalTrials.gov Scraper"

# Task 3: Author Network Extractor
git merge origin/claude/task-03-author-network-01LyWDJZw7Tymr6jT2GFysPn \
  --no-ff -m "Merge Task 3: Author Network Extractor"

# Task 4: Neo4j Setup
git merge origin/claude/task-04-neo4j-setup-01D5Jr9Ruq2jLNJ9aTfGjtR2 \
  --no-ff -m "Merge Task 4: Neo4j Graph Database Setup"

# Task 6: UMAP Visualization
git merge origin/claude/task-06-umap-viz-01DYwD5E7z5DmHuMew7Ef6D1 \
  --no-ff -m "Merge Task 6: UMAP Clustering Visualization"

# Task 7: Network & Geo Visualization
git merge origin/claude/task-07-network-geo-viz-01K8MCBorPeAuwy2WMxAQzHm \
  --no-ff -m "Merge Task 7: Network & Geographic Visualization"

# Task 8: Embeddings & Vector Store
git merge origin/claude/task-08-embeddings-vectorstore-01SYDsesACEAQSUyBbNcFUVX \
  --no-ff -m "Merge Task 8: Embeddings & Vector Store"
```

**After Wave 1, verify:**

```bash
# Check that modules were created
ls -la src/
# Should now have: data_acquisition/, graph_database/, embeddings/, visualization/

# Quick sanity check
pytest tests/ -v --tb=short || echo "Some tests may fail until all merges complete"
```

**Wave 2: First-Level Dependencies (2 tasks)**

```bash
# Task 5: Graph Analytics (depends on Task 4)
git merge origin/claude/task-05-graph-analytics-01D5Jr9Ruq2jLNJ9aTfGjtR2 \
  --no-ff -m "Merge Task 5: Graph Analytics (depends on Task 4)"

# Task 9: Clustering Pipeline (depends on Task 8)
git merge origin/claude/task-09-clustering-01SYDsesACEAQSUyBbNcFUVX \
  --no-ff -m "Merge Task 9: UMAP + HDBSCAN Clustering Pipeline (depends on Task 8)"
```

**Wave 3: Second-Level Dependencies (2 tasks)**

```bash
# Task 10: Cluster Labeling (depends on Task 9)
git merge origin/claude/task-10-cluster-labeling-01Ee9fmjphKj329zSZWNg7sE \
  --no-ff -m "Merge Task 10: Cluster Labeling & Topic Analysis (depends on Task 9)"

# Task 11: Pipeline Orchestrator (depends on Tasks 1, 2, 3)
git merge origin/claude/task-11-pipeline-orchestrator-01W3cMPzHNtSJAa5H5xVHmqJ \
  --no-ff -m "Merge Task 11: Data Pipeline Orchestrator (depends on Tasks 1-3)"
```

**Wave 4: Final Integration (2 tasks)**

```bash
# Task 12: Graph Database Integration (depends on Tasks 3, 4, 11)
git merge origin/claude/task-12-graph-integration-017n65XuCSsXQg4cTdH8WmJP \
  --no-ff -m "Merge Task 12: Graph Database Integration (depends on Tasks 3, 4, 11)"

# Task 13: Streamlit Dashboard (find the correct branch first)
# First, find the task-13 branch:
git branch -a | grep task-13

# Then merge it (replace <session-id> with actual ID):
# git merge origin/claude/task-13-dashboard-<session-id> \
#   --no-ff -m "Merge Task 13: Streamlit Dashboard (depends on all tasks)"
```

**Handle Merge Conflicts:**

Common conflicts will be in:
- `requirements.txt` - Combine all dependencies
- `README.md` - Use most comprehensive version
- `.gitignore` - Combine all patterns

For each conflict:
```bash
# View conflicts
git status

# Edit conflicted files
# For requirements.txt: combine all unique dependencies
# For README.md: use the most complete version
# For .gitignore: combine all patterns

# Mark as resolved
git add <conflicted-file>

# Continue merge
git merge --continue
```

---

### Phase 3: Restructure Original Code

Now integrate the original classifier code as a module.

**Step 3.1: Move Original Code to Classification Module**

```bash
# Move source files to classification module
mv src/processor.py src/classification/classifier.py 2>/dev/null || true
mv src/models.py src/classification/models.py 2>/dev/null || true
mv src/ollama_client.py src/classification/ollama_client.py 2>/dev/null || true
mv src/structured_output.py src/classification/structured_output.py 2>/dev/null || true
mv src/prompt_loader.py src/classification/prompt_loader.py 2>/dev/null || true
mv src/csv_parser.py src/classification/csv_parser.py 2>/dev/null || true
mv src/config.py src/classification/config.py 2>/dev/null || true

# Move prompts
mv prompts/clinical_trial_classifier.yaml prompts/classification/ 2>/dev/null || true

# Move documentation
mv QUICKSTART.md docs/quickstart/classifier_quickstart.md 2>/dev/null || true
mv CLASSIFIER_README.md docs/guides/classifier_guide.md 2>/dev/null || true
mv PROMPT_TUNING_GUIDE.md docs/guides/prompt_tuning.md 2>/dev/null || true

# Move CLI
mv main.py cli/classifier_cli.py 2>/dev/null || true
```

**Step 3.2: Create Classification Module __init__.py**

Create `src/classification/__init__.py`:

```python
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
```

**Step 3.3: Update Imports in Classification Module**

For each file in `src/classification/`, update imports from:
- `from src.models import ...` → `from .models import ...`
- `from src.ollama_client import ...` → `from .ollama_client import ...`
- etc.

**Step 3.4: Create Unified CLI**

Create `cli/main.py`:

```python
#!/usr/bin/env python3
"""AI Scientist - Unified CLI."""

import click

@click.group()
@click.version_option(version="2.0.0")
def cli():
    """AI Scientist - Research Intelligence Platform

    Unified CLI for:
    - Clinical trial classification
    - Data collection pipeline
    - Analytics and visualization dashboard
    """
    pass

# Import and register subcommands
try:
    from classifier_cli import classifier
    cli.add_command(classifier)
except ImportError:
    pass

# Future: Add pipeline and dashboard commands
# from pipeline_cli import pipeline
# cli.add_command(pipeline)

if __name__ == '__main__':
    cli()
```

---

### Phase 4: Consolidate Dependencies & Configuration

**Step 4.1: Create Unified requirements.txt**

Combine all dependencies from merged tasks + original code:

```txt
# ============================================
# Core Dependencies
# ============================================
python-dotenv>=1.0.0
pydantic>=2.0.0
pyyaml>=6.0
click>=8.1.0
loguru>=0.7.0
rich>=13.0.0

# ============================================
# Classification Module (Original Code)
# ============================================
ollama>=0.1.0
outlines>=0.0.31
json-repair>=0.7.0
tenacity>=8.2.0

# ============================================
# Data Acquisition (Tasks 1, 2, 3)
# ============================================
requests>=2.31.0
aiohttp>=3.8.0
httpx>=0.24.0
beautifulsoup4>=4.12.0
lxml>=4.9.0

# ============================================
# Graph Database (Tasks 4, 5, 12)
# ============================================
neo4j>=5.12.0
networkx>=3.1

# ============================================
# Embeddings & Clustering (Tasks 8, 9, 10)
# ============================================
sentence-transformers>=2.2.0
chromadb>=0.4.0
umap-learn>=0.5.0
hdbscan>=0.8.0
scikit-learn>=1.3.0

# ============================================
# Visualization (Tasks 6, 7)
# ============================================
plotly>=5.17.0
folium>=0.14.0
matplotlib>=3.7.0
seaborn>=0.12.0

# ============================================
# Dashboard (Task 13)
# ============================================
streamlit>=1.28.0
streamlit-folium>=0.15.0

# ============================================
# Common
# ============================================
numpy>=1.24.0
pandas>=2.0.0
asyncio-throttle>=1.0.0

# ============================================
# Testing
# ============================================
pytest>=7.4.0
pytest-asyncio>=0.21.0
pytest-mock>=3.11.0
pytest-cov>=4.1.0

# ============================================
# Development
# ============================================
black>=23.0.0
ruff>=0.0.280
mypy>=1.4.0
```

**Step 4.2: Update Top-Level src/__init__.py**

```python
"""AI Scientist - Research Intelligence Platform.

A comprehensive platform for research data collection, classification,
analysis, and visualization.
"""

# Classification module (original code)
from src.classification import (
    ArticleProcessor,
    Config as ClassifierConfig,
    Article,
    ClassificationResult,
)

# Data Acquisition (Tasks 1-3)
try:
    from src.data_acquisition.pubmed_scraper import PubMedScraper
    from src.data_acquisition.clinicaltrials_scraper import ClinicalTrialsScraper
    from src.data_acquisition.author_network import AuthorNetworkExtractor
except ImportError:
    pass

# Pipeline (Task 11)
try:
    from src.pipeline.orchestrator import PipelineOrchestrator
    from src.pipeline.config import PipelineConfig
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
```

---

### Phase 5: Create Integration Examples

**Step 5.1: End-to-End Workflow Example**

Create `examples/end_to_end_workflow.py`:

```python
"""End-to-end workflow demonstrating all modules working together."""

import asyncio
from pathlib import Path

async def main():
    """Run complete workflow."""

    print("=" * 60)
    print("AI Scientist - Complete Workflow Demo")
    print("=" * 60)

    # Step 1: Collect data from PubMed
    print("\n[Step 1] Collecting data...")
    from src.pipeline.orchestrator import PipelineOrchestrator
    from src.pipeline.config import load_config

    config = load_config("data/config/pipeline_config.yaml")
    orchestrator = PipelineOrchestrator(config, output_dir="./data")
    pipeline_report = await orchestrator.run_full_pipeline()
    print(f"✓ Collected {pipeline_report.get('total_papers', 0)} papers")

    # Step 2: Classify papers as clinical trials
    print("\n[Step 2] Classifying papers...")
    from src.classification import ArticleProcessor, Config as ClassifierConfig

    classifier_config = ClassifierConfig()
    classifier_config.input_csv = Path("data/processed/unified_dataset.csv")
    classifier_config.output_dir = Path("output/classifications")

    processor = ArticleProcessor(classifier_config)
    processor.initialize()
    classifications = processor.process_all()
    print(f"✓ Classified {len(classifications)} papers")

    # Step 3: Generate embeddings
    print("\n[Step 3] Generating embeddings...")
    from src.embeddings.embeddings_vectorstore import ArticleEmbedder

    embedder = ArticleEmbedder(model_name='all-MiniLM-L6-v2')
    # ... embed papers

    print("\n[Step 4] Dashboard ready!")
    print("Run: streamlit run src/dashboard/app.py")
    print("\n" + "=" * 60)
    print("✓ Workflow complete!")

if __name__ == "__main__":
    asyncio.run(main())
```

**Step 5.2: Classifier-Only Example**

Create `examples/classifier_example.py`:

```python
"""Using just the classifier module."""

from pathlib import Path
from src.classification import ArticleProcessor, Config

def main():
    """Classify articles in CSV file."""

    # Configure
    config = Config()
    config.input_csv = Path("data/raw/csv_imports/pubmed_articles.csv")
    config.output_dir = Path("output/classifications")
    config.ollama_model = "llama3.1:8b"

    # Initialize
    processor = ArticleProcessor(config)
    processor.initialize()

    # Process
    results = processor.process_all()

    # Results
    trials = [r for r in results if r.is_clinical_trial]
    print(f"Found {len(trials)} clinical trials out of {len(results)} articles")

if __name__ == "__main__":
    main()
```

---

### Phase 6: Update Documentation

**Step 6.1: Create Comprehensive README.md**

```markdown
# AI Scientist - Research Intelligence Platform

A comprehensive platform for research data collection, classification, analysis, and visualization.

## 🎯 Features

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
- **Network Visualization**: Interactive network graphs

### 📈 Interactive Dashboard (Task 13)
- **Streamlit Interface**: User-friendly web dashboard
- **Search & Filter**: Explore research papers and trials
- **Visualizations**: UMAP plots, network graphs, geographic maps

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your configuration
```

### 1. Collect Data

```bash
python -m src.pipeline.orchestrator --config data/config/pipeline_config.yaml
```

### 2. Classify Papers

```bash
python cli/main.py classifier classify \
  --input-csv data/processed/papers.csv \
  --model llama3.1:8b
```

### 3. Launch Dashboard

```bash
streamlit run src/dashboard/app.py
```

## 📚 Documentation

- [Classifier Quick Start](docs/quickstart/classifier_quickstart.md)
- [System Architecture](docs/architecture/system_architecture.md)
- [Integration Guide](tasks/INTEGRATION_GUIDE.md)
- [Deployment Guide](tasks/DEPLOYMENT_GUIDE.md)

## 🏗️ Architecture

```
aiscientist/
├── src/
│   ├── classification/         # Original classifier (Phase 2.5)
│   ├── data_acquisition/       # Tasks 1-3
│   ├── embeddings/             # Tasks 8-10
│   ├── graph_database/         # Tasks 4-5
│   ├── visualization/          # Tasks 6-7
│   ├── pipeline/               # Task 11
│   ├── graph_integration/      # Task 12
│   └── dashboard/              # Task 13
├── cli/                        # Unified CLI
├── docs/                       # Documentation
├── tests/                      # All tests
└── examples/                   # Usage examples
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v --cov=src --cov-report=html

# Run specific module tests
pytest tests/classification/ -v
pytest tests/data_acquisition/ -v
pytest tests/dashboard/ -v
```

## 📈 Complete Workflow

1. **Collect**: PubMed scraper → Raw papers
2. **Classify**: LLM classifier → Identified clinical trials
3. **Analyze**: Embeddings + clustering → Research themes
4. **Store**: Neo4j → Collaboration networks
5. **Visualize**: Dashboard → Interactive exploration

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
```

**Step 6.2: Create Documentation Index**

Create `docs/README.md`:

```markdown
# Documentation Index

## Quick Start Guides
- [Classifier Quick Start](quickstart/classifier_quickstart.md) - Using the clinical trial classifier
- [Pipeline Quick Start](quickstart/pipeline_quickstart.md) - Using the data pipeline
- [Dashboard Quick Start](quickstart/dashboard_quickstart.md) - Using the Streamlit dashboard

## Detailed Guides
- [Classifier Guide](guides/classifier_guide.md) - Complete classifier documentation
- [Prompt Tuning](guides/prompt_tuning.md) - Customizing LLM prompts
- [Integration Guide](../tasks/INTEGRATION_GUIDE.md) - Integrating all modules
- [Deployment Guide](../tasks/DEPLOYMENT_GUIDE.md) - Production deployment

## Architecture
- [System Architecture](architecture/system_architecture.md) - Complete system overview
- [Data Flow](architecture/data_flow.md) - How data flows through the system
- [Module Dependencies](architecture/module_dependencies.md) - Module relationships
```

---

### Phase 7: Testing & Verification

**Step 7.1: Run Complete Test Suite**

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests
pytest tests/ -v --cov=src --cov-report=term --cov-report=html

# Expected: 150+ tests passing, coverage ≥ 80%
```

**Step 7.2: Create and Run Smoke Test**

Create `smoke_test.py`:

```python
"""Complete smoke test for all integrated modules."""

import sys

def test_all_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")

    try:
        # Classification (Original Code)
        from src.classification import ArticleProcessor, Config
        print("✅ Classification module")

        # Data Acquisition (Tasks 1-3)
        from src.data_acquisition.pubmed_scraper import PubMedScraper
        from src.data_acquisition.clinicaltrials_scraper import ClinicalTrialsScraper
        print("✅ Data Acquisition modules")

        # Embeddings (Tasks 8-10)
        from src.embeddings.embeddings_vectorstore import ArticleEmbedder
        from src.embeddings.clustering_pipeline import ClusteringPipeline
        print("✅ Embeddings & Clustering modules")

        # Pipeline (Task 11)
        from src.pipeline.orchestrator import PipelineOrchestrator
        from src.pipeline.config import PipelineConfig
        print("✅ Pipeline modules")

        # Dashboard (Task 13)
        from src.dashboard.utils.data_loader import DataLoader
        print("✅ Dashboard modules")

        return True

    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False

def main():
    """Run all smoke tests."""
    print("=" * 60)
    print("AI Scientist - Integration Smoke Test")
    print("=" * 60)

    if test_all_imports():
        print("\n🎉 All smoke tests passed! Integration successful.")
        return 0
    else:
        print("\n⚠️  Some smoke tests failed. Check logs above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
```

Run the smoke test:

```bash
python smoke_test.py
```

---

### Phase 8: Final Commit & Push

**Step 8.1: Add All Files**

```bash
# Stage all changes
git add -A

# Review what will be committed
git status
```

**Step 8.2: Create Final Commit**

```bash
git commit -m "$(cat <<'EOF'
Complete integration: Merge all 13 tasks + restructure original classifier

MERGED TASKS (Wave-based approach):

Wave 1 - Core Modules:
- Task 1: PubMed Scraper
- Task 2: ClinicalTrials.gov Scraper
- Task 3: Author Network Extractor
- Task 4: Neo4j Graph Setup
- Task 6: UMAP Visualization
- Task 7: Network & Geographic Visualization
- Task 8: Embeddings & Vector Store

Wave 2 - First-Level Dependencies:
- Task 5: Graph Analytics (→ Task 4)
- Task 9: Clustering Pipeline (→ Task 8)

Wave 3 - Second-Level Dependencies:
- Task 10: Cluster Labeling (→ Task 9)
- Task 11: Pipeline Orchestrator (→ Tasks 1-3)

Wave 4 - Final Integration:
- Task 12: Graph Database Integration (→ Tasks 3,4,11)
- Task 13: Streamlit Dashboard (→ all tasks)

RESTRUCTURED ORIGINAL CODE:

- Moved classifier to src/classification/ module
- Original code preserved and integrated as Phase 2.5 (Classification)
- Created unified CLI with subcommands
- Consolidated requirements.txt with all dependencies
- Updated imports throughout classification module
- Organized documentation in docs/

FINAL STRUCTURE:

src/
├── classification/         # Original code (LLM classifier)
├── data_acquisition/       # Tasks 1-3
├── embeddings/             # Tasks 8-10
├── graph_database/         # Tasks 4-5
├── visualization/          # Tasks 6-7
├── pipeline/               # Task 11
├── graph_integration/      # Task 12
└── dashboard/              # Task 13

NEW FILES:
- cli/main.py               # Unified CLI
- examples/                 # Integration examples
- docs/                     # Organized documentation
- smoke_test.py             # Integration verification

PRODUCTION READY:
✅ All 13 tasks merged
✅ Original classifier integrated
✅ Unified requirements.txt
✅ Comprehensive documentation
✅ Integration examples
✅ All tests passing
✅ Smoke test passing
✅ Ready for deployment

Complete end-to-end workflow:
PubMed → Classifier → Embeddings → Neo4j → Dashboard
EOF
)"
```

**Step 8.3: Push to Remote**

```bash
# Push the integration branch
git push -u origin claude/complete-integration-<current-session-id>
```

---

## Expected Final Structure

After completion, you should have:

```
aiscientist/
├── README.md                          # Comprehensive project README
├── requirements.txt                   # Consolidated dependencies
├── setup.py                          # Package configuration
├── .env.example                      # Environment template
├── .gitignore                        # Combined ignore patterns
├── smoke_test.py                     # Integration verification
│
├── docs/                             # Documentation
│   ├── README.md                     # Docs index
│   ├── quickstart/
│   │   ├── classifier_quickstart.md
│   │   ├── pipeline_quickstart.md
│   │   └── dashboard_quickstart.md
│   ├── guides/
│   │   ├── classifier_guide.md
│   │   ├── prompt_tuning.md
│   │   └── integration_guide.md
│   └── architecture/
│       └── system_architecture.md
│
├── src/
│   ├── __init__.py
│   ├── classification/               # Original code
│   │   ├── __init__.py
│   │   ├── classifier.py
│   │   ├── models.py
│   │   ├── ollama_client.py
│   │   └── ...
│   ├── data_acquisition/             # Tasks 1-3
│   │   ├── pubmed_scraper/
│   │   ├── clinicaltrials_scraper/
│   │   └── author_network/
│   ├── embeddings/                   # Tasks 8-10
│   │   ├── embeddings_vectorstore/
│   │   ├── clustering_pipeline/
│   │   └── cluster_labeling/
│   ├── graph_database/               # Tasks 4-5
│   │   ├── neo4j_setup/
│   │   └── graph_analytics/
│   ├── visualization/                # Tasks 6-7
│   │   ├── umap_viz/
│   │   └── network_geo_viz/
│   ├── pipeline/                     # Task 11
│   │   ├── orchestrator.py
│   │   ├── config.py
│   │   └── storage.py
│   ├── graph_integration/            # Task 12
│   │   └── loader.py
│   └── dashboard/                    # Task 13
│       ├── app.py
│       ├── pages/
│       └── components/
│
├── cli/
│   ├── main.py                       # Unified CLI
│   └── classifier_cli.py             # Classifier commands
│
├── tests/                            # All tests (mirror src/)
│   ├── classification/
│   ├── data_acquisition/
│   ├── embeddings/
│   └── ...
│
├── examples/
│   ├── end_to_end_workflow.py
│   ├── classifier_example.py
│   └── pipeline_example.py
│
├── prompts/
│   └── classification/
│       └── clinical_trial_classifier.yaml
│
├── data/
│   ├── config/
│   │   └── pipeline_config.yaml
│   ├── raw/
│   ├── processed/
│   └── embeddings/
│
└── tasks/                            # Task specifications (kept for reference)
    ├── RESTRUCTURING_GUIDE.md
    ├── MERGE_INSTRUCTIONS_ALL_TASKS.md
    └── ...
```

---

## Quality Checks

After completion, verify:

### ✅ Structure
- [ ] All task modules in `src/` (data_acquisition, embeddings, graph_database, visualization, pipeline, graph_integration, dashboard)
- [ ] Original classifier in `src/classification/`
- [ ] Unified CLI in `cli/main.py`
- [ ] Examples in `examples/`
- [ ] Tests in `tests/` mirror `src/`

### ✅ Dependencies
- [ ] Single `requirements.txt` with all dependencies
- [ ] No duplicate or conflicting versions

### ✅ Imports
- [ ] Classification module uses relative imports (`.models`, `.ollama_client`)
- [ ] Top-level `src/__init__.py` exports main modules
- [ ] All imports work: `python smoke_test.py`

### ✅ Documentation
- [ ] README.md describes complete system
- [ ] docs/ organized with quickstart, guides, architecture
- [ ] Examples demonstrate workflows

### ✅ Testing
- [ ] All tests pass: `pytest tests/ -v`
- [ ] Coverage ≥ 80%: `pytest tests/ --cov=src`
- [ ] Smoke test passes: `python smoke_test.py`

### ✅ Git
- [ ] All changes committed
- [ ] Branch pushed to remote
- [ ] No uncommitted files: `git status`

---

## Troubleshooting

### If merge conflicts occur:

```bash
# View conflicts
git status

# For requirements.txt:
# - Combine all unique dependencies
# - Remove duplicates
# - Sort by category

# For README.md:
# - Use most comprehensive version
# - Combine features from both

# For .gitignore:
# - Combine all patterns
# - Remove duplicates

# Mark resolved and continue
git add <file>
git merge --continue
```

### If tests fail:

```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall

# Check Python path
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"

# Run tests individually to identify issues
pytest tests/classification/ -v
pytest tests/data_acquisition/ -v
# ...etc
```

### If imports fail:

```bash
# Ensure all directories have __init__.py
find src/ -type d -exec touch {}/__init__.py \;
find tests/ -type d -exec touch {}/__init__.py \;
```

---

## Success Criteria

✅ **Integration Complete When:**

1. All 13 task branches merged successfully
2. Original classifier integrated as `src/classification/`
3. Unified `requirements.txt` with all dependencies
4. All imports updated and working
5. All tests pass (≥150 tests, ≥80% coverage)
6. Smoke test passes
7. Documentation organized in `docs/`
8. Examples created showing workflows
9. All changes committed and pushed
10. Branch ready for deployment or PR to main

---

## Next Steps

After successful integration:

1. **Test Complete Workflow**: Run end-to-end example
2. **Create Pull Request**: Merge integration branch to main
3. **Deploy Dashboard**: Follow deployment guide
4. **Create Release**: Tag v2.0.0

---

## Questions?

If anything is unclear:
- Review `tasks/RESTRUCTURING_GUIDE.md` for detailed restructuring instructions
- Review `tasks/MERGE_INSTRUCTIONS_ALL_TASKS.md` for detailed merge process
- Check `tasks/INTEGRATION_GUIDE.md` for integration patterns

---

**END OF PROMPT**

---

## Summary

This prompt guides Claude to:

1. ✅ Create integration branch
2. ✅ Fetch all 13 task branches
3. ✅ Merge tasks in 4 waves (respecting dependencies)
4. ✅ Move original classifier to `src/classification/`
5. ✅ Update all imports
6. ✅ Consolidate requirements.txt
7. ✅ Create unified CLI
8. ✅ Create integration examples
9. ✅ Update documentation
10. ✅ Run tests and verification
11. ✅ Commit and push

**Result**: Production-ready codebase with all 13 tasks + original classifier integrated cleanly.
