"""
Simple training script for the Make Data Count competition.
Focuses on key challenges: Missing type handling and imbalanced data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing.document_processor import DocumentProcessor
from src.preprocessing.text_processor import TextProcessor
from src.utils.config import TRAIN_DIR, MODELS_DIR

def load_and_preprocess_data(max_documents=100):
    """Load and preprocess a subset of the data."""
    print("=== Loading and Preprocessing Data ===")
    
    # Load training labels
    labels_file = TRAIN_DIR / "train_labels.csv"
    labels_df = pd.read_csv(labels_file)
    print(f"Loaded {len(labels_df)} training labels")
    
    # Filter out 'Missing' type for now (we'll handle this separately)
    valid_labels = labels_df[labels_df['type'] != 'Missing'].copy()
    print(f"Valid labels (Primary/Secondary): {len(valid_labels)}")
    
    # Take a subset for quick training
    if max_documents:
        # Get unique articles and take a subset
        unique_articles = valid_labels['article_id'].unique()
        subset_articles = unique_articles[:max_documents]
        valid_labels = valid_labels[valid_labels['article_id'].isin(subset_articles)]
        print(f"Using subset of {len(subset_articles)} articles")
    
    # Process documents
    doc_processor = DocumentProcessor()
    text_processor = TextProcessor()
    
    train_docs_dir = TRAIN_DIR / "train" / "train"
    documents = {}
    
    print("Processing documents...")
    for article_id in valid_labels['article_id'].unique():
        # Try to find PDF or XML file
        pdf_file = train_docs_dir / f"{article_id}.pdf"
        xml_file = train_docs_dir / f"{article_id}.xml"
        
        if pdf_file.exists():
            text = doc_processor.extract_text_from_document(pdf_file)
        elif xml_file.exists():
            text = doc_processor.extract_text_from_document(xml_file)
        else:
            text = ""
        
        if text:
            documents[article_id] = text
    
    print(f"Successfully processed {len(documents)} documents")
    
    # Create training dataset
    training_data = []
    
    for _, row in valid_labels.iterrows():
        article_id = row['article_id']
        dataset_id = row['dataset_id']
        citation_type = row['type']
        
        text = documents.get(article_id, "")
        
        if text:
            # Extract context around the dataset mention
            context = extract_context_around_dataset(text, dataset_id)
            
            training_data.append({
                'article_id': article_id,
                'dataset_id': dataset_id,
                'type': citation_type,
                'text': text,
                'context': context,
                'text_length': len(text)
            })
    
    df = pd.DataFrame(training_data)
    print(f"Created training dataset with {len(df)} samples")
    
    return df

def extract_context_around_dataset(text, dataset_id, context_size=200):
    """Extract context around dataset mention."""
    # Normalize dataset_id for search
    search_id = normalize_identifier(dataset_id)
    
    # Find position in text
    text_lower = text.lower()
    pos = text_lower.find(search_id)
    
    if pos == -1:
        return ""
    
    # Extract context
    start = max(0, pos - context_size)
    end = min(len(text), pos + len(dataset_id) + context_size)
    
    return text[start:end].strip()

def normalize_identifier(identifier):
    """Normalize dataset identifier for comparison."""
    normalized = identifier.lower().strip()
    
    # Remove https://doi.org/ prefix
    if normalized.startswith('https://doi.org/'):
        normalized = normalized[18:]
    elif normalized.startswith('http://doi.org/'):
        normalized = normalized[17:]
    elif normalized.startswith('doi.org/'):
        normalized = normalized[8:]
    elif normalized.startswith('doi:'):
        normalized = normalized[4:]
    
    return normalized

def analyze_training_data(df):
    """Analyze the training dataset."""
    print("\n=== Training Data Analysis ===")
    
    print(f"Total samples: {len(df)}")
    print(f"Unique articles: {df['article_id'].nunique()}")
    print(f"Unique datasets: {df['dataset_id'].nunique()}")
    
    # Type distribution
    type_counts = df['type'].value_counts()
    print(f"\nType distribution:")
    print(type_counts)
    
    # Text length statistics
    print(f"\nText length statistics:")
    print(f"Mean: {df['text_length'].mean():.0f}")
    print(f"Median: {df['text_length'].median():.0f}")
    print(f"Min: {df['text_length'].min()}")
    print(f"Max: {df['text_length'].max()}")
    
    # Context analysis
    context_lengths = df['context'].str.len()
    print(f"\nContext length statistics:")
    print(f"Mean: {context_lengths.mean():.0f}")
    print(f"Median: {context_lengths.median():.0f}")
    
    # Check how many datasets are found in text
    found_in_text = df['context'].str.len() > 0
    found_count = found_in_text.sum()
    print(f"\nDatasets found in text: {found_count}/{len(df)} ({found_count/len(df)*100:.1f}%)")
    
    return df

def save_training_data(df, filename="training_data_subset.csv"):
    """Save the training data."""
    output_path = MODELS_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"\nTraining data saved to: {output_path}")
    
    # Save summary statistics
    summary = {
        'total_samples': len(df),
        'unique_articles': df['article_id'].nunique(),
        'unique_datasets': df['dataset_id'].nunique(),
        'type_distribution': df['type'].value_counts().to_dict(),
        'avg_text_length': df['text_length'].mean(),
        'avg_context_length': df['context'].str.len().mean(),
        'datasets_found_in_text': (df['context'].str.len() > 0).sum()
    }
    
    summary_file = output_path.with_suffix('.json')
    import json
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_file}")

def main():
    """Main training function."""
    print("Make Data Count - Simple Training Pipeline")
    print("=" * 50)
    
    # Load and preprocess data
    df = load_and_preprocess_data(max_documents=50)  # Start with 50 documents
    
    if df.empty:
        print("No training data created!")
        return
    
    # Analyze the data
    df = analyze_training_data(df)
    
    # Save the processed data
    save_training_data(df)
    
    print("\n" + "=" * 50)
    print("Training data preparation completed!")
    print("\nNext steps:")
    print("1. Review the training data in models/training_data_subset.csv")
    print("2. Run the transformer model training")
    print("3. Experiment with different context sizes and features")

if __name__ == "__main__":
    main()
