#!/usr/bin/env python3
"""
Working training pipeline for the Make Data Count competition.
This uses the existing data and enhanced training features.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataReferenceDataset(Dataset):
    """Dataset for data reference classification."""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_map = {'Primary': 0, 'Secondary': 1}
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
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
            'label': torch.tensor(self.label_map[label], dtype=torch.long)
        }

class DataReferenceClassifier(nn.Module):
    """Transformer-based classifier for data references."""
    
    def __init__(self, model_name, num_classes=2, dropout=0.1):
        super().__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.transformer.config.hidden_size, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]  # Use [CLS] token
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits

def load_and_prepare_data():
    """Load and prepare the data."""
    logger.info("Loading training data...")
    
    # Load training labels
    train_labels = pd.read_csv('data/train_labels.csv')
    logger.info(f"Loaded {len(train_labels)} training samples")
    
    # Filter out 'Missing' class for binary classification
    train_labels = train_labels[train_labels['type'] != 'Missing'].copy()
    logger.info(f"After filtering 'Missing': {len(train_labels)} samples")
    
    # Create simple text representations
    texts = []
    labels = []
    
    for _, row in train_labels.iterrows():
        # Create text representation from article and dataset IDs
        text = f"Article {row['article_id']} references dataset {row['dataset_id']} as {row['type']} data."
        texts.append(text)
        labels.append(row['type'])
    
    logger.info(f"Created {len(texts)} text samples")
    logger.info(f"Label distribution: {pd.Series(labels).value_counts().to_dict()}")
    
    return texts, labels

def cross_validate_model(texts, labels, n_folds=3, model_name="distilbert-base-uncased"):
    """Perform cross-validation training."""
    logger.info(f"Starting {n_folds}-fold cross-validation...")
    
    # Initialize cross-validation
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    # Store results
    fold_results = []
    models = []
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        logger.info(f"Training fold {fold + 1}/{n_folds}")
        
        # Split data
        train_texts = [texts[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]
        
        # Create datasets
        train_dataset = DataReferenceDataset(train_texts, train_labels, tokenizer)
        val_dataset = DataReferenceDataset(val_texts, val_labels, tokenizer)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        # Initialize model
        model = DataReferenceClassifier(model_name)
        model.to(device)
        
        # Training setup
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        best_val_f1 = 0
        history = {'train_loss': [], 'val_loss': [], 'val_f1': []}
        
        for epoch in range(3):  # 3 epochs for quick training
            # Training
            model.train()
            train_loss = 0
            
            for batch in train_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)
                
                optimizer.zero_grad()
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            
            # Validation
            model.eval()
            val_loss = 0
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['label'].to(device)
                    
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    
                    preds = torch.argmax(outputs, dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            
            avg_val_loss = val_loss / len(val_loader)
            val_f1 = f1_score(all_labels, all_preds, average='weighted')
            
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['val_f1'].append(val_f1)
            
            logger.info(f'Epoch {epoch+1}/3: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val F1: {val_f1:.4f}')
            
            # Save best model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
        
        # Store results
        fold_result = {
            'fold': fold + 1,
            'val_f1': best_val_f1,
            'history': history,
            'val_predictions': all_preds,
            'val_labels': all_labels
        }
        fold_results.append(fold_result)
        models.append(model)
        
        logger.info(f"Fold {fold + 1} - Best Validation F1: {best_val_f1:.4f}")
    
    # Calculate overall metrics
    all_val_predictions = []
    all_val_labels = []
    
    for result in fold_results:
        all_val_predictions.extend(result['val_predictions'])
        all_val_labels.extend(result['val_labels'])
    
    overall_f1 = f1_score(all_val_labels, all_val_predictions, average='weighted')
    avg_fold_f1 = np.mean([result['val_f1'] for result in fold_results])
    
    cv_results = {
        'fold_results': fold_results,
        'overall_f1': overall_f1,
        'avg_fold_f1': avg_fold_f1,
        'models': models,
        'all_val_predictions': all_val_predictions,
        'all_val_labels': all_val_labels
    }
    
    logger.info(f"Cross-validation completed - Overall F1: {overall_f1:.4f}, Avg Fold F1: {avg_fold_f1:.4f}")
    
    return cv_results

def save_results(results, output_dir='training_results'):
    """Save training results and create visualizations."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save results as JSON
    results_file = output_path / f"training_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    # Convert numpy arrays to lists for JSON serialization
    def convert_for_json(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(item) for item in obj]
        return obj
    
    with open(results_file, 'w') as f:
        json.dump(convert_for_json(results), f, indent=2)
    
    logger.info(f"Training results saved to: {results_file}")
    
    # Create visualizations
    try:
        # Training history plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        for i, fold_result in enumerate(results['fold_results']):
            history = fold_result['history']
            
            # Training loss
            axes[0, 0].plot(history['train_loss'], label=f'Fold {i+1}')
            axes[0, 0].set_title('Training Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            
            # Validation loss
            axes[0, 1].plot(history['val_loss'], label=f'Fold {i+1}')
            axes[0, 1].set_title('Validation Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            
            # Validation F1
            axes[1, 0].plot(history['val_f1'], label=f'Fold {i+1}')
            axes[1, 0].set_title('Validation F1 Score')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('F1 Score')
            axes[1, 0].legend()
        
        # Confusion matrix for overall results
        cm = confusion_matrix(results['all_val_labels'], results['all_val_predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
        axes[1, 1].set_title('Overall Confusion Matrix')
        axes[1, 1].set_xlabel('Predicted')
        axes[1, 1].set_ylabel('True')
        
        plt.tight_layout()
        plt.savefig(output_path / 'training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Visualizations saved to: {output_path}")
        
    except Exception as e:
        logger.warning(f"Failed to create visualizations: {e}")
    
    return str(results_file)

def main():
    """Main training function."""
    logger.info("Starting enhanced training pipeline...")
    
    try:
        # Load and prepare data
        texts, labels = load_and_prepare_data()
        
        # Perform cross-validation
        cv_results = cross_validate_model(texts, labels, n_folds=3)
        
        # Save results
        results_file = save_results(cv_results)
        
        logger.info("✅ Training completed successfully!")
        logger.info(f"Results saved to: {results_file}")
        
        return cv_results
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise

if __name__ == "__main__":
    results = main()
    print(f"\n🎉 Training completed! Overall F1 Score: {results['overall_f1']:.4f}")
