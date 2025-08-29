#!/usr/bin/env python3
"""
Comprehensive Competition Model Training Script
Uses all available datasets to train the best possible model for the Kaggle competition.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('competition_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class CompetitionDataset(Dataset):
    """Dataset for the competition data with comprehensive preprocessing."""
    
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize with truncation and padding
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class CompetitionModel:
    """Advanced model for the competition with comprehensive training."""
    
    def __init__(self, model_name='distilbert-base-uncased', num_labels=3):
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        )
        self.model.to(self.device)
        
        logger.info(f"Model initialized on {self.device}")
        
    def train(self, train_loader, val_loader, epochs=5, learning_rate=2e-5):
        """Comprehensive training with advanced techniques."""
        
        optimizer = AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=len(train_loader) * 2,
            num_training_steps=len(train_loader) * epochs
        )
        
        best_val_f1 = 0
        training_history = []
        
        for epoch in range(epochs):
            logger.info(f"Epoch {epoch + 1}/{epochs}")
            
            # Training phase
            self.model.train()
            train_loss = 0
            train_preds = []
            train_true = []
            
            train_pbar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
            for batch in train_pbar:
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item()
                
                # Collect predictions
                logits = outputs.logits
                preds = torch.argmax(logits, dim=1)
                train_preds.extend(preds.cpu().numpy())
                train_true.extend(labels.cpu().numpy())
                
                train_pbar.set_postfix({'loss': loss.item()})
            
            # Validation phase
            val_loss, val_f1, val_report = self.evaluate(val_loader)
            train_f1 = f1_score(train_true, train_preds, average='weighted')
            
            epoch_history = {
                'epoch': epoch + 1,
                'train_loss': train_loss / len(train_loader),
                'train_f1': train_f1,
                'val_loss': val_loss,
                'val_f1': val_f1
            }
            training_history.append(epoch_history)
            
            logger.info(f"Epoch {epoch + 1}: Train F1: {train_f1:.4f}, Val F1: {val_f1:.4f}")
            
            # Save best model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                self.save_model('best_competition_model')
                logger.info(f"New best model saved with F1: {val_f1:.4f}")
        
        return training_history
    
    def evaluate(self, data_loader):
        """Comprehensive evaluation."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                total_loss += outputs.loss.item()
                
                logits = outputs.logits
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(data_loader)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        report = classification_report(all_labels, all_preds)
        
        return avg_loss, f1, report
    
    def save_model(self, path):
        """Save model and tokenizer."""
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load saved model."""
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model.to(self.device)
        logger.info(f"Model loaded from {path}")

def load_all_datasets():
    """Load all available datasets for maximum training data."""
    
    # Load training data
    train_labels_path = 'data/train_labels.csv'
    processed_train_path = 'models/processed_train_data.csv'
    
    if os.path.exists(processed_train_path):
        logger.info("Loading processed training data...")
        train_data = pd.read_csv(processed_train_path)
        logger.info(f"Loaded {len(train_data)} processed training samples")
    else:
        logger.info("Loading raw training labels...")
        train_labels = pd.read_csv(train_labels_path)
        logger.info(f"Loaded {len(train_labels)} training labels")
        
        # For now, create dummy data if processing is not complete
        train_data = train_labels.copy()
        train_data['text'] = train_data['article_id'].astype(str) + " " + train_data['dataset_id'].astype(str)
        train_data['context'] = train_data['text']
        train_data['found_in_text'] = True
    
    # Load test data if available
    test_data = None
    processed_test_path = 'models/processed_test_data.csv'
    if os.path.exists(processed_test_path):
        logger.info("Loading processed test data...")
        test_data = pd.read_csv(processed_test_path)
        logger.info(f"Loaded {len(test_data)} test samples")
    
    return train_data, test_data

def prepare_data_for_training(train_data):
    """Prepare data for training with comprehensive preprocessing."""
    
    # Map labels to integers
    label_map = {'Missing': 0, 'Primary': 1, 'Secondary': 2}
    train_data['label'] = train_data['type'].map(label_map)
    
    # Combine text and context for better features
    train_data['combined_text'] = train_data['text'].fillna('') + ' ' + train_data['context'].fillna('')
    
    # Remove any rows with missing labels
    train_data = train_data.dropna(subset=['label'])
    
    logger.info(f"Prepared {len(train_data)} samples for training")
    logger.info(f"Label distribution: {train_data['label'].value_counts().to_dict()}")
    
    return train_data

def train_comprehensive_model():
    """Train the comprehensive competition model using all available data."""
    
    logger.info("Starting comprehensive competition model training...")
    
    # Load all datasets
    train_data, test_data = load_all_datasets()
    
    # Prepare training data
    train_data = prepare_data_for_training(train_data)
    
    if len(train_data) < 10:
        logger.error("Insufficient training data. Waiting for data processing to complete...")
        return
    
    # Initialize model
    model = CompetitionModel()
    
    # Prepare cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Training with cross-validation
    cv_scores = []
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(train_data, train_data['label'])):
        logger.info(f"Training Fold {fold + 1}/5")
        
        # Split data
        train_fold = train_data.iloc[train_idx]
        val_fold = train_data.iloc[val_idx]
        
        # Create datasets
        train_dataset = CompetitionDataset(
            train_fold['combined_text'].values,
            train_fold['label'].values,
            model.tokenizer
        )
        val_dataset = CompetitionDataset(
            val_fold['combined_text'].values,
            val_fold['label'].values,
            model.tokenizer
        )
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
        
        # Train model
        history = model.train(train_loader, val_loader, epochs=3)
        
        # Evaluate
        val_loss, val_f1, val_report = model.evaluate(val_loader)
        cv_scores.append(val_f1)
        fold_results.append({
            'fold': fold + 1,
            'val_f1': val_f1,
            'val_report': val_report
        })
        
        logger.info(f"Fold {fold + 1} F1 Score: {val_f1:.4f}")
    
    # Final model training on full dataset
    logger.info("Training final model on full dataset...")
    
    full_dataset = CompetitionDataset(
        train_data['combined_text'].values,
        train_data['label'].values,
        model.tokenizer
    )
    full_loader = DataLoader(full_dataset, batch_size=8, shuffle=True)
    
    # Use validation split for final training
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    final_history = model.train(train_loader, val_loader, epochs=5)
    
    # Save final model
    model.save_model('final_competition_model')
    
    # Generate comprehensive results
    results = {
        'cv_scores': cv_scores,
        'cv_mean': np.mean(cv_scores),
        'cv_std': np.std(cv_scores),
        'fold_results': fold_results,
        'final_history': final_history,
        'training_date': datetime.now().isoformat(),
        'dataset_size': len(train_data),
        'label_distribution': train_data['label'].value_counts().to_dict()
    }
    
    # Save results
    with open('competition_training_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Print summary
    logger.info("=== COMPETITION MODEL TRAINING COMPLETE ===")
    logger.info(f"Cross-validation F1: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
    logger.info(f"Dataset size: {len(train_data)} samples")
    logger.info(f"Best model saved to: final_competition_model/")
    logger.info(f"Results saved to: competition_training_results.json")
    
    return model, results

if __name__ == "__main__":
    try:
        model, results = train_comprehensive_model()
        logger.info("Competition model training completed successfully!")
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        sys.exit(1)
