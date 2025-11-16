"""Example: Using the Clinical Trial Classifier.

This example demonstrates how to use the classification module
to classify PubMed articles as clinical trials.
"""

from pathlib import Path
from src.classification import ArticleProcessor, Config


def main():
    """Classify articles in CSV file."""

    # Configure classifier
    config = Config()
    config.input_csv = Path("data/raw/csv_imports/pubmed_articles.csv")
    config.output_dir = Path("output/classifications")
    config.ollama_model = "llama3.1:8b"

    # Initialize processor
    processor = ArticleProcessor(config)
    processor.initialize()

    # Process all articles
    results = processor.process_all()

    # Results summary
    trials = [r for r in results if r.is_clinical_trial]
    print(f"\n📊 Classification Results:")
    print(f"   Total articles: {len(results)}")
    print(f"   Clinical trials: {len(trials)}")
    print(f"   Non-trials: {len(results) - len(trials)}")
    print(f"\n✅ Results saved to: {config.output_dir}")


if __name__ == "__main__":
    main()
