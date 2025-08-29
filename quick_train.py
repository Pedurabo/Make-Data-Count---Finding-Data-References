"""
Quick training script for immediate results.
Processes data efficiently and trains a basic model.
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

def quick_data_processing(max_documents=50):
    """Quick data processing for immediate training."""
    print("=== Quick Data Processing ===")
    
    # Load training labels
    labels_file = TRAIN_DIR / "train_labels.csv"
    labels_df = pd.read_csv(labels_file)
    print(f"Loaded {len(labels_df)} training labels")
    
    # Take a small subset for quick training
    unique_articles = labels_df['article_id'].unique()[:max_documents]
    subset_labels = labels_df[labels_df['article_id'].isin(unique_articles)]
    print(f"Using {len(unique_articles)} articles for quick training")
    
    # Process documents efficiently
    doc_processor = DocumentProcessor()
    train_docs_dir = TRAIN_DIR / "train" / "train"
    
    documents = {}
    print("Processing documents...")
    
    for article_id in unique_articles:
        # Try PDF first, then XML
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
    
    for _, row in subset_labels.iterrows():
        article_id = row['article_id']
        dataset_id = row['dataset_id']
        citation_type = row['type']
        
        text = documents.get(article_id, "")
        
        if text:
            # Simple context extraction
            context = extract_simple_context(text, dataset_id)
            
            training_data.append({
                'article_id': article_id,
                'dataset_id': dataset_id,
                'type': citation_type,
                'text': text[:1000],  # Limit text length
                'context': context,
                'text_length': len(text),
                'found_in_text': len(context) > 0
            })
    
    df = pd.DataFrame(training_data)
    print(f"Created training dataset with {len(df)} samples")
    
    return df

def extract_simple_context(text, dataset_id, context_size=200):
    """Extract simple context around dataset mention."""
    # Normalize dataset_id
    search_id = dataset_id.lower().replace('https://doi.org/', '').replace('http://doi.org/', '')
    
    # Find position in text
    text_lower = text.lower()
    pos = text_lower.find(search_id)
    
    if pos == -1:
        return ""
    
    # Extract context
    start = max(0, pos - context_size)
    end = min(len(text), pos + len(dataset_id) + context_size)
    
    return text[start:end].strip()

def analyze_quick_data(df):
    """Analyze the quick training data."""
    print("\n=== Quick Data Analysis ===")
    
    print(f"Total samples: {len(df)}")
    print(f"Unique articles: {df['article_id'].nunique()}")
    
    # Type distribution
    type_counts = df['type'].value_counts()
    print(f"\nType distribution:")
    print(type_counts)
    
    # Context analysis
    found_in_text = df['found_in_text'].sum()
    print(f"\nDatasets found in text: {found_in_text}/{len(df)} ({found_in_text/len(df)*100:.1f}%)")
    
    # Text length statistics
    print(f"\nText length statistics:")
    print(f"Mean: {df['text_length'].mean():.0f}")
    print(f"Median: {df['text_length'].median():.0f}")
    
    return df

def save_quick_data(df):
    """Save the quick training data."""
    output_path = MODELS_DIR / "quick_training_data.csv"
    df.to_csv(output_path, index=False)
    print(f"\nQuick training data saved to: {output_path}")
    
    # Save summary
    summary = {
        'total_samples': len(df),
        'unique_articles': df['article_id'].nunique(),
        'type_distribution': df['type'].value_counts().to_dict(),
        'avg_text_length': df['text_length'].mean(),
        'datasets_found_in_text': df['found_in_text'].sum()
    }
    
    summary_file = output_path.with_suffix('.json')
    import json
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_file}")

def create_model_training_script():
    """Create a simple model training script."""
    training_script = '''
"""
Simple model training script for Make Data Count.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils.config import MODELS_DIR, MODEL_NAME

def load_training_data():
    """Load the quick training data."""
    data_path = MODELS_DIR / "quick_training_data.csv"
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} training samples")
    return df

def prepare_data_for_training(df):
    """Prepare data for transformer training."""
    # Filter out samples not found in text
    df = df[df['found_in_text'] == True].copy()
    
    # Create label mapping
    label_map = {'Primary': 0, 'Secondary': 1, 'Missing': 2}
    df['label'] = df['type'].map(label_map)
    
    # Use context as input text
    texts = df['context'].fillna('').tolist()
    labels = df['label'].tolist()
    
    print(f"Prepared {len(texts)} samples for training")
    print(f"Label distribution: {df['type'].value_counts().to_dict()}")
    
    return texts, labels, label_map

def train_model(texts, labels, label_map):
    """Train a simple transformer model."""
    print("\\n=== Training Model ===")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=len(label_map)
    )
    
    # Split data
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Tokenize data
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=256)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=256)
    
    # Create datasets
    class Dataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels
        
        def __getitem__(self, idx):
            item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
            item['labels'] = torch.tensor(self.labels[idx])
            return item
        
        def __len__(self):
            return len(self.labels)
    
    train_dataset = Dataset(train_encodings, train_labels)
    val_dataset = Dataset(val_encodings, val_labels)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    
    # Train model
    trainer.train()
    
    # Evaluate
    predictions = trainer.predict(val_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=1)
    
    # Calculate F1 score
    f1 = f1_score(val_labels, pred_labels, average='weighted')
    print(f"\\nValidation F1 Score: {f1:.4f}")
    
    # Save model
    model_path = MODELS_DIR / "trained_model"
    trainer.save_model(str(model_path))
    tokenizer.save_pretrained(str(model_path))
    print(f"\\nModel saved to: {model_path}")
    
    return model, tokenizer, label_map

if __name__ == "__main__":
    # Load data
    df = load_training_data()
    
    # Prepare data
    texts, labels, label_map = prepare_data_for_training(df)
    
    # Train model
    model, tokenizer, label_map = train_model(texts, labels, label_map)
    
    print("\\n🎉 Training completed!")
'''
    
    script_path = MODELS_DIR / "train_model.py"
    with open(script_path, 'w') as f:
        f.write(training_script)
    
    print(f"\nModel training script created: {script_path}")

def main():
    """Main quick training function."""
    print("Make Data Count - Quick Training Pipeline")
    print("=" * 50)
    
    # Quick data processing
    df = quick_data_processing(max_documents=50)
    
    if df.empty:
        print("No training data created!")
        return
    
    # Analyze data
    df = analyze_quick_data(df)
    
    # Save data
    save_quick_data(df)
    
    # Create model training script
    create_model_training_script()
    
    print("\n" + "=" * 50)
    print("🚀 Quick Training Pipeline Completed!")
    print("\n📁 Generated files:")
    print("   - models/quick_training_data.csv")
    print("   - models/train_model.py")
    
    print("\n🎯 Next Steps:")
    print("1. Run the model training:")
    print("   cd models")
    print("   python train_model.py")
    print("\n2. After training, generate submission:")
    print("   cd ..")
    print("   python src/generate_submission.py --model-path models/trained_model")

if __name__ == "__main__":
    main()
