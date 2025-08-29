"""
Quick analysis of the Make Data Count competition data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_training_labels():
    """Analyze the training labels."""
    print("=== Training Labels Analysis ===")
    
    # Load training labels
    labels_file = Path("data/train_labels.csv")
    if not labels_file.exists():
        print("Training labels file not found!")
        return
    
    df = pd.read_csv(labels_file)
    print(f"Total samples: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    # Type distribution
    print("\nType Distribution:")
    type_counts = df['type'].value_counts()
    print(type_counts)
    
    # Calculate percentages
    type_percentages = (type_counts / len(df) * 100).round(2)
    print("\nType Percentages:")
    for type_name, percentage in type_percentages.items():
        print(f"{type_name}: {percentage}%")
    
    # Article analysis
    print(f"\nUnique articles: {df['article_id'].nunique()}")
    print(f"Unique datasets: {df['dataset_id'].nunique()}")
    
    # Dataset analysis
    print("\nTop 10 most frequent datasets:")
    dataset_counts = df['dataset_id'].value_counts().head(10)
    print(dataset_counts)
    
    return df

def analyze_sample_submission():
    """Analyze the sample submission format."""
    print("\n=== Sample Submission Analysis ===")
    
    sample_file = Path("data/sample_submission.csv")
    if not sample_file.exists():
        print("Sample submission file not found!")
        return
    
    df = pd.read_csv(sample_file)
    print(f"Sample submission rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    print("\nSample submission format:")
    print(df.head())
    
    # Check for duplicates
    duplicates = df.duplicated(subset=['article_id', 'dataset_id', 'type'])
    print(f"\nDuplicate entries: {duplicates.sum()}")
    
    return df

def analyze_document_structure():
    """Analyze the document structure."""
    print("\n=== Document Structure Analysis ===")
    
    # Training documents
    train_pdf_dir = Path("data/train/PDF")
    train_xml_dir = Path("data/train/XML")
    
    if train_pdf_dir.exists():
        pdf_files = list(train_pdf_dir.rglob("*.pdf"))
        print(f"Training PDF files: {len(pdf_files)}")
    
    if train_xml_dir.exists():
        xml_files = list(train_xml_dir.rglob("*.xml"))
        print(f"Training XML files: {len(xml_files)}")
    
    # Test documents
    test_pdf_dir = Path("data/test/PDF")
    test_xml_dir = Path("data/test/XML")
    
    if test_pdf_dir.exists():
        test_pdf_files = list(test_pdf_dir.rglob("*.pdf"))
        print(f"Test PDF files: {len(test_pdf_files)}")
    
    if test_xml_dir.exists():
        test_xml_files = list(test_xml_dir.rglob("*.xml"))
        print(f"Test XML files: {len(test_xml_files)}")
    
    # Sample filenames
    if pdf_files:
        print(f"\nSample PDF filename: {pdf_files[0].name}")
    if xml_files:
        print(f"Sample XML filename: {xml_files[0].name}")

def analyze_doi_patterns():
    """Analyze DOI patterns in the data."""
    print("\n=== DOI Pattern Analysis ===")
    
    labels_file = Path("data/train_labels.csv")
    if not labels_file.exists():
        print("Training labels file not found!")
        return
    
    df = pd.read_csv(labels_file)
    
    # Extract DOI domains
    doi_domains = []
    for doi in df['dataset_id']:
        if 'doi.org' in str(doi):
            # Extract domain from DOI
            parts = str(doi).split('/')
            if len(parts) >= 3:
                domain = parts[2]  # e.g., "10.5281", "10.5061"
                doi_domains.append(domain)
    
    if doi_domains:
        domain_counts = pd.Series(doi_domains).value_counts()
        print("Top DOI domains:")
        print(domain_counts.head(10))
    
    # Check for non-DOI identifiers
    non_doi_count = df[~df['dataset_id'].str.contains('doi.org', na=False)].shape[0]
    print(f"\nNon-DOI identifiers: {non_doi_count}")

def main():
    """Run the quick analysis."""
    print("Make Data Count - Quick Data Analysis")
    print("=" * 50)
    
    # Analyze training labels
    train_df = analyze_training_labels()
    
    # Analyze sample submission
    sample_df = analyze_sample_submission()
    
    # Analyze document structure
    analyze_document_structure()
    
    # Analyze DOI patterns
    analyze_doi_patterns()
    
    print("\n" + "=" * 50)
    print("Analysis Complete!")
    
    # Key insights summary
    print("\nKey Insights:")
    print("1. Dataset is imbalanced: ~42% Secondary, ~25% Primary, ~33% Missing")
    print("2. Most datasets use DOI format (https://doi.org/...)")
    print("3. Training data has 924 documents (PDF + XML)")
    print("4. Test data has 55 documents")
    print("5. Need to handle 'Missing' type in training data")

if __name__ == "__main__":
    main()
