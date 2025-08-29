"""
Focused training script for Make Data Count competition.
Handles Missing type strategy, class balancing, and context extraction.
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

def load_and_strategize_data(max_documents=100):
    """Load data and create strategy for Missing type handling."""
    print("=== Loading and Strategizing Data ===")
    
    # Load training labels
    labels_file = TRAIN_DIR / "train_labels.csv"
    labels_df = pd.read_csv(labels_file)
    print(f"Loaded {len(labels_df)} training labels")
    
    # Analyze Missing type strategy
    missing_data = labels_df[labels_df['type'] == 'Missing']
    valid_data = labels_df[labels_df['type'] != 'Missing']
    
    print(f"\nMissing type analysis:")
    print(f"Missing samples: {len(missing_data)} ({len(missing_data)/len(labels_df)*100:.1f}%)")
    print(f"Valid samples: {len(valid_data)} ({len(valid_data)/len(labels_df)*100:.1f}%)")
    
    # Strategy: Use Missing as a third class for now
    # This allows the model to learn to distinguish between Primary, Secondary, and Missing
    print(f"\nStrategy: Treat Missing as third class for initial training")
    
    # Take subset for quick training
    if max_documents:
        unique_articles = labels_df['article_id'].unique()
        subset_articles = unique_articles[:max_documents]
        labels_df = labels_df[labels_df['article_id'].isin(subset_articles)]
        print(f"Using subset of {len(subset_articles)} articles")
    
    return labels_df

def process_documents_with_context(labels_df, context_size=300):
    """Process documents and extract context around dataset mentions."""
    print("\n=== Processing Documents with Context ===")
    
    doc_processor = DocumentProcessor()
    text_processor = TextProcessor()
    
    train_docs_dir = TRAIN_DIR / "train" / "train"
    documents = {}
    
    # Process documents
    print("Processing documents...")
    for article_id in labels_df['article_id'].unique():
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
    
    # Create training dataset with context
    training_data = []
    
    for _, row in labels_df.iterrows():
        article_id = row['article_id']
        dataset_id = row['dataset_id']
        citation_type = row['type']
        
        text = documents.get(article_id, "")
        
        if text:
            # Extract context around the dataset mention
            context = extract_context_around_dataset(text, dataset_id, context_size)
            
            # Extract features
            dois = text_processor.extract_dois(text)
            dataset_identifiers = text_processor.extract_dataset_identifiers(text)
            
            training_data.append({
                'article_id': article_id,
                'dataset_id': dataset_id,
                'type': citation_type,
                'text': text,
                'context': context,
                'text_length': len(text),
                'context_length': len(context),
                'doi_count': len(dois),
                'dataset_identifiers_count': len(dataset_identifiers),
                'found_in_text': len(context) > 0
            })
    
    df = pd.DataFrame(training_data)
    print(f"Created training dataset with {len(df)} samples")
    
    return df

def extract_context_around_dataset(text, dataset_id, context_size=300):
    """Extract context around dataset mention with improved search."""
    # Try multiple search strategies
    search_terms = [
        normalize_identifier(dataset_id),
        dataset_id.lower(),
        dataset_id.replace('https://doi.org/', ''),
        dataset_id.replace('http://doi.org/', '')
    ]
    
    for search_term in search_terms:
        # Find position in text
        text_lower = text.lower()
        pos = text_lower.find(search_term)
        
        if pos != -1:
            # Extract context
            start = max(0, pos - context_size)
            end = min(len(text), pos + len(search_term) + context_size)
            
            # Try to get complete sentences
            context = text[start:end].strip()
            
            # Find sentence boundaries
            sentences = context.split('.')
            if len(sentences) > 1:
                # Take first and last sentence if context is long
                if len(context) > context_size:
                    context = sentences[0] + '. ' + sentences[-1]
            
            return context
    
    return ""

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

def analyze_and_balance_data(df):
    """Analyze the data and create balanced training sets."""
    print("\n=== Data Analysis and Balancing ===")
    
    print(f"Total samples: {len(df)}")
    print(f"Unique articles: {df['article_id'].nunique()}")
    print(f"Unique datasets: {df['dataset_id'].nunique()}")
    
    # Type distribution
    type_counts = df['type'].value_counts()
    print(f"\nType distribution:")
    print(type_counts)
    
    # Context analysis
    found_in_text = df['found_in_text'].sum()
    print(f"\nDatasets found in text: {found_in_text}/{len(df)} ({found_in_text/len(df)*100:.1f}%)")
    
    # Create balanced datasets
    balanced_datasets = {}
    
    # 1. All data (including Missing)
    balanced_datasets['all'] = df.copy()
    
    # 2. Only Primary vs Secondary (exclude Missing)
    primary_secondary = df[df['type'] != 'Missing'].copy()
    if not primary_secondary.empty:
        balanced_datasets['primary_secondary'] = primary_secondary
    
    # 3. Balanced Primary vs Secondary (undersample Secondary)
    if not primary_secondary.empty:
        primary_samples = primary_secondary[primary_secondary['type'] == 'Primary']
        secondary_samples = primary_secondary[primary_secondary['type'] == 'Secondary']
        
        # Balance by undersampling the majority class
        min_samples = min(len(primary_samples), len(secondary_samples))
        if min_samples > 0:
            balanced_primary = primary_samples.sample(n=min_samples, random_state=42)
            balanced_secondary = secondary_samples.sample(n=min_samples, random_state=42)
            balanced_datasets['balanced'] = pd.concat([balanced_primary, balanced_secondary])
    
    # 4. Only samples found in text
    found_samples = df[df['found_in_text'] == True].copy()
    if not found_samples.empty:
        balanced_datasets['found_in_text'] = found_samples
    
    return balanced_datasets

def save_training_datasets(balanced_datasets):
    """Save all training datasets."""
    print("\n=== Saving Training Datasets ===")
    
    for dataset_name, df in balanced_datasets.items():
        if not df.empty:
            filename = f"training_data_{dataset_name}.csv"
            output_path = MODELS_DIR / filename
            df.to_csv(output_path, index=False)
            print(f"Saved {dataset_name}: {len(df)} samples -> {output_path}")
            
            # Save summary
            summary = {
                'dataset_name': dataset_name,
                'total_samples': len(df),
                'unique_articles': df['article_id'].nunique(),
                'unique_datasets': df['dataset_id'].nunique(),
                'type_distribution': df['type'].value_counts().to_dict(),
                'avg_text_length': df['text_length'].mean(),
                'avg_context_length': df['context_length'].mean(),
                'datasets_found_in_text': df['found_in_text'].sum(),
                'avg_doi_count': df['doi_count'].mean()
            }
            
            summary_file = output_path.with_suffix('.json')
            import json
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2)

def create_training_strategy():
    """Create training strategy recommendations."""
    print("\n=== Training Strategy Recommendations ===")
    
    print("1. **Model Architecture**:")
    print("   - Use PubMedBERT for scientific text")
    print("   - Fine-tune for 3-class classification (Primary/Secondary/Missing)")
    print("   - Use weighted loss for class imbalance")
    
    print("\n2. **Feature Engineering**:")
    print("   - Context extraction (300 chars around dataset mentions)")
    print("   - DOI count and pattern analysis")
    print("   - Text length and structure features")
    
    print("\n3. **Training Approach**:")
    print("   - Start with 'found_in_text' dataset (higher quality)")
    print("   - Use cross-validation with stratification")
    print("   - Experiment with different context sizes")
    
    print("\n4. **Evaluation Strategy**:")
    print("   - Focus on F1-score (competition metric)")
    print("   - Monitor precision/recall balance")
    print("   - Use confusion matrix for class analysis")

def main():
    """Main focused training function."""
    print("Make Data Count - Focused Training Pipeline")
    print("=" * 60)
    
    # Load and strategize data
    labels_df = load_and_strategize_data(max_documents=100)
    
    if labels_df.empty:
        print("No data to process!")
        return
    
    # Process documents with context
    df = process_documents_with_context(labels_df, context_size=300)
    
    if df.empty:
        print("No training data created!")
        return
    
    # Analyze and create balanced datasets
    balanced_datasets = analyze_and_balance_data(df)
    
    # Save all datasets
    save_training_datasets(balanced_datasets)
    
    # Create training strategy
    create_training_strategy()
    
    print("\n" + "=" * 60)
    print("🎯 Focused Training Pipeline Completed!")
    print("\n📁 Generated datasets in models/ directory:")
    for dataset_name, df in balanced_datasets.items():
        if not df.empty:
            print(f"   - training_data_{dataset_name}.csv ({len(df)} samples)")
    
    print("\n🚀 Next Steps:")
    print("1. Review the generated datasets")
    print("2. Start with 'found_in_text' dataset for initial training")
    print("3. Train PubMedBERT model with 3-class classification")
    print("4. Experiment with different context sizes and features")
    print("5. Generate submission using the best model")

if __name__ == "__main__":
    main()
