#!/usr/bin/env python3
"""
Simple test script to verify the training pipeline works.
"""

import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
import torch
from transformers import AutoTokenizer, AutoModel
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_data():
    """Load training data."""
    logger.info("Loading training data...")
    
    # Load training labels
    train_labels = pd.read_csv('data/train_labels.csv')
    logger.info(f"Loaded {len(train_labels)} training samples")
    
    # Filter out 'Missing' class for binary classification
    train_labels = train_labels[train_labels['type'] != 'Missing'].copy()
    logger.info(f"After filtering 'Missing': {len(train_labels)} samples")
    
    # Create simple text data for testing
    # In a real scenario, this would be extracted from PDFs/XMLs
    texts = []
    labels = []
    
    for _, row in train_labels.iterrows():
        # Create simple text representation
        text = f"Article {row['article_id']} with dataset {row['dataset_id']} is a {row['type']} reference."
        texts.append(text)
        labels.append(row['type'])
    
    logger.info(f"Created {len(texts)} text samples")
    logger.info(f"Label distribution: {pd.Series(labels).value_counts().to_dict()}")
    
    return texts, labels

def create_simple_model():
    """Create a simple transformer model for testing."""
    logger.info("Creating simple transformer model...")
    
    # Use a smaller model for testing
    model_name = "distilbert-base-uncased"
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    # Add classification head
    class SimpleClassifier(torch.nn.Module):
        def __init__(self, base_model, num_classes=2):
            super().__init__()
            self.base_model = base_model
            self.classifier = torch.nn.Linear(base_model.config.hidden_size, num_classes)
            self.dropout = torch.nn.Dropout(0.1)
            
        def forward(self, input_ids, attention_mask):
            outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
            pooled_output = outputs.last_hidden_state[:, 0, :]  # Use [CLS] token
            pooled_output = self.dropout(pooled_output)
            logits = self.classifier(pooled_output)
            return logits
    
    classifier = SimpleClassifier(model)
    
    return tokenizer, classifier

def train_simple_model(texts, labels, tokenizer, model, epochs=2):
    """Train the simple model."""
    logger.info("Training simple model...")
    
    # Prepare data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    model.to(device)
    
    # Convert labels to numbers
    label_map = {'Primary': 0, 'Secondary': 1}
    numeric_labels = [label_map[label] for label in labels]
    
    # Split data
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, numeric_labels, test_size=0.2, random_state=42, stratify=numeric_labels
    )
    
    logger.info(f"Train samples: {len(train_texts)}, Val samples: {len(val_texts)}")
    
    # Tokenize
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128, return_tensors='pt')
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128, return_tensors='pt')
    
    train_labels = torch.tensor(train_labels)
    val_labels = torch.tensor(val_labels)
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    criterion = torch.nn.CrossEntropyLoss()
    
    # Training loop
    for epoch in range(epochs):
        logger.info(f"Epoch {epoch + 1}/{epochs}")
        
        # Training
        model.train()
        optimizer.zero_grad()
        
        outputs = model(
            input_ids=train_encodings['input_ids'].to(device),
            attention_mask=train_encodings['attention_mask'].to(device)
        )
        
        loss = criterion(outputs, train_labels.to(device))
        loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(
                input_ids=val_encodings['input_ids'].to(device),
                attention_mask=val_encodings['attention_mask'].to(device)
            )
            
            val_loss = criterion(val_outputs, val_labels.to(device))
            val_preds = torch.argmax(val_outputs, dim=1)
            val_f1 = f1_score(val_labels, val_preds.cpu(), average='weighted')
            
            logger.info(f"Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}, Val F1: {val_f1:.4f}")
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        val_outputs = model(
            input_ids=val_encodings['input_ids'].to(device),
            attention_mask=val_encodings['attention_mask'].to(device)
        )
        val_preds = torch.argmax(val_outputs, dim=1)
        
        # Calculate metrics
        f1 = f1_score(val_labels, val_preds.cpu(), average='weighted')
        report = classification_report(val_labels, val_preds.cpu(), target_names=['Primary', 'Secondary'])
        
        logger.info(f"Final Validation F1: {f1:.4f}")
        logger.info("Classification Report:")
        logger.info(report)
    
    return model, f1

def main():
    """Main function."""
    logger.info("Starting simple training test...")
    
    try:
        # Load data
        texts, labels = load_data()
        
        # Create model
        tokenizer, model = create_simple_model()
        
        # Train model
        trained_model, f1_score = train_simple_model(texts, labels, tokenizer, model)
        
        logger.info("✅ Training test completed successfully!")
        logger.info(f"Final F1 Score: {f1_score:.4f}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Training test failed: {e}")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 Training pipeline is working! Ready to proceed with full training.")
    else:
        print("\n❌ Training pipeline needs fixes. Check the error messages above.")
