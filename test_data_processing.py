"""
Test script for data processing pipeline.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from pathlib import Path

# Test imports
try:
    from src.preprocessing.document_processor import DocumentProcessor
    from src.preprocessing.text_processor import TextProcessor
    from src.utils.data_loader import DataLoader
    from src.utils.config import TRAIN_DIR, TEST_DIR
    print("✓ All imports successful")
except ImportError as e:
    print(f"✗ Import error: {e}")
    sys.exit(1)

def test_document_processing():
    """Test document processing with a few files."""
    print("\n=== Testing Document Processing ===")
    
    # Initialize processors
    doc_processor = DocumentProcessor()
    text_processor = TextProcessor()
    
    # Test with a few training documents
    train_docs_dir = TRAIN_DIR / "train"
    if not train_docs_dir.exists():
        print("✗ Training documents directory not found")
        return False
    
    # Get a few files to test
    pdf_files = list(train_docs_dir.rglob("*.pdf"))[:2]
    xml_files = list(train_docs_dir.rglob("*.xml"))[:2]
    
    test_files = pdf_files + xml_files
    
    if not test_files:
        print("✗ No test files found")
        return False
    
    print(f"Testing with {len(test_files)} files...")
    
    for file_path in test_files:
        print(f"Processing: {file_path.name}")
        
        # Extract text
        text = doc_processor.extract_text_from_document(file_path)
        
        if text:
            print(f"  ✓ Extracted {len(text)} characters")
            
            # Test text processing
            dois = text_processor.extract_dois(text)
            dataset_ids = text_processor.extract_dataset_identifiers(text)
            
            print(f"  ✓ Found {len(dois)} DOIs")
            print(f"  ✓ Found {len(dataset_ids)} dataset identifiers")
            
            if dois:
                print(f"  ✓ Sample DOI: {dois[0]}")
        else:
            print(f"  ✗ No text extracted")
    
    return True

def test_data_loading():
    """Test data loading functionality."""
    print("\n=== Testing Data Loading ===")
    
    # Initialize data loader
    data_loader = DataLoader()
    
    # Test loading training labels
    labels_file = TRAIN_DIR / "train_labels.csv"
    if labels_file.exists():
        labels_df = pd.read_csv(labels_file)
        print(f"✓ Loaded {len(labels_df)} training labels")
        print(f"✓ Columns: {list(labels_df.columns)}")
        
        # Show sample data
        print("\nSample training data:")
        print(labels_df.head())
        
        # Check type distribution
        if 'type' in labels_df.columns:
            type_counts = labels_df['type'].value_counts()
            print(f"\nType distribution:")
            print(type_counts)
        
        return True
    else:
        print("✗ Training labels file not found")
        return False

def test_sample_submission():
    """Test sample submission loading."""
    print("\n=== Testing Sample Submission ===")
    
    sample_file = TEST_DIR / "sample_submission.csv"
    if sample_file.exists():
        sample_df = pd.read_csv(sample_file)
        print(f"✓ Loaded sample submission with {len(sample_df)} rows")
        print(f"✓ Columns: {list(sample_df.columns)}")
        
        print("\nSample submission format:")
        print(sample_df.head())
        
        return True
    else:
        print("✗ Sample submission file not found")
        return False

def main():
    """Run all tests."""
    print("Make Data Count - Data Processing Test")
    print("=" * 50)
    
    # Test document processing
    doc_success = test_document_processing()
    
    # Test data loading
    data_success = test_data_loading()
    
    # Test sample submission
    sub_success = test_sample_submission()
    
    # Summary
    print("\n" + "=" * 50)
    print("Test Summary:")
    print(f"Document Processing: {'✓' if doc_success else '✗'}")
    print(f"Data Loading: {'✓' if data_success else '✗'}")
    print(f"Sample Submission: {'✓' if sub_success else '✗'}")
    
    if all([doc_success, data_success, sub_success]):
        print("\n🎉 All tests passed! The data processing pipeline is ready.")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")

if __name__ == "__main__":
    main()
