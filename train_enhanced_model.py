#!/usr/bin/env python3
"""
Enhanced Training Script for Make Data Count Competition
Uses advanced transformer models and ensemble methods for better performance.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
import json
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

from src.models.enhanced_transformer_model import EnhancedTransformerModel
from src.models.ensemble_model import create_ensemble, EnsembleModel
from src.utils.config import MODEL_NAME, MAX_TEXT_LENGTH, BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, RANDOM_SEED
from src.preprocessing.document_processor import DocumentProcessor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('enhanced_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class EnhancedTrainer:
    """Enhanced trainer for competition models."""
    
    def __init__(self, model_type: str = 'enhanced_transformer'):
        self.model_type = model_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.train_history = []
        self.val_history = []
        
        logger.info(f"Initializing {model_type} trainer on {self.device}")
    
    def load_data(self, data_path: str = 'models/processed_train_data.csv') -> tuple:
        """Load and prepare training data."""
        logger.info(f"Loading data from {data_path}")
        
        try:
            data = pd.read_csv(data_path)
            logger.info(f"Loaded {len(data)} samples")
            
            # Extract texts and labels
            texts = data['text'].fillna('').tolist()
            labels = data['type'].fillna('Missing').tolist()
            
            # Convert labels to 3-class format
            label_mapping = {'Missing': 'Missing', 'Primary': 'Primary', 'Secondary': 'Secondary'}
            labels = [label_mapping.get(label, 'Missing') for label in labels]
            
            logger.info(f"Label distribution: {pd.Series(labels).value_counts().to_dict()}")
            
            return texts, labels
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def train_enhanced_transformer(self, texts: list, labels: list, 
                                 model_name: str = MODEL_NAME) -> dict:
        """Train enhanced transformer model."""
        logger.info("Training enhanced transformer model...")
        
        # Initialize model
        self.model = EnhancedTransformerModel(
            model_name=model_name,
            device=str(self.device),
            num_classes=3,
            use_mixed_precision=self.device.type == 'cuda'
        )
        
        # Prepare data
        train_loader, val_loader = self.model.prepare_data(
            texts, labels, test_size=0.2, augment=True
        )
        
        # Train model
        results = self.model.train(
            train_loader, val_loader,
            epochs=NUM_EPOCHS,
            learning_rate=LEARNING_RATE,
            gradient_accumulation_steps=2,
            warmup_steps=100
        )
        
        self.train_history = results['train_history']
        self.val_history = results['val_history']
        
        logger.info(f"Enhanced transformer training completed. Best F1: {results['best_val_f1']:.4f}")
        
        return results
    
    def train_ensemble(self, texts: list, labels: list) -> dict:
        """Train ensemble model."""
        logger.info("Training ensemble model...")
        
        # Create ensemble
        self.model = create_ensemble()
        
        # Prepare data (using the first transformer model's tokenizer)
        train_loader, val_loader = self.model.models[0].prepare_data(
            texts, labels, test_size=0.2
        )
        
        # Train ensemble
        results = self.model.train(train_loader, val_loader)
        
        logger.info("Ensemble training completed")
        for model_name, result in results.items():
            if 'error' not in result:
                logger.info(f"  {model_name}: F1 = {result.get('best_val_f1', 'N/A'):.4f}")
            else:
                logger.error(f"  {model_name}: {result['error']}")
        
        return results
    
    def train(self, texts: list, labels: list, model_name: str = MODEL_NAME) -> dict:
        """Train the specified model type."""
        if self.model_type == 'enhanced_transformer':
            return self.train_enhanced_transformer(texts, labels, model_name)
        elif self.model_type == 'ensemble':
            return self.train_ensemble(texts, labels)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def save_model(self, output_path: str):
        """Save the trained model."""
        if self.model is None:
            logger.error("No model to save")
            return
        
        os.makedirs(output_path, exist_ok=True)
        self.model.save_model(output_path)
        
        # Save training history
        history = {
            'train_history': self.train_history,
            'val_history': self.val_history,
            'model_type': self.model_type,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(os.path.join(output_path, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        
        logger.info(f"Model saved to {output_path}")
    
    def evaluate(self, test_texts: list, test_labels: list) -> dict:
        """Evaluate the model on test data."""
        if self.model is None:
            logger.error("No model to evaluate")
            return {}
        
        logger.info("Evaluating model...")
        
        # Prepare test data
        if hasattr(self.model, 'prepare_data'):
            test_loader, _ = self.model.prepare_data(test_texts, test_labels)
        else:
            # For ensemble models
            test_loader, _ = self.model.models[0].prepare_data(test_texts, test_labels)
        
        # Generate predictions
        predictions, probabilities = self.model.predict(test_loader)
        
        # Convert predictions to labels
        label_mapping = {0: 'Missing', 1: 'Primary', 2: 'Secondary'}
        predicted_labels = [label_mapping[pred] for pred in predictions]
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, predicted_labels)
        f1 = f1_score(test_labels, predicted_labels, average='weighted')
        
        # Detailed classification report
        report = classification_report(test_labels, predicted_labels, output_dict=True)
        
        results = {
            'accuracy': accuracy,
            'f1_score': f1,
            'classification_report': report,
            'predictions': predicted_labels,
            'probabilities': probabilities
        }
        
        logger.info(f"Evaluation results - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
        return results

def main():
    """Main training function."""
    try:
        # Configuration
        model_type = 'enhanced_transformer'  # or 'ensemble'
        output_path = f'enhanced_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        
        logger.info("=" * 60)
        logger.info("Enhanced Training for Make Data Count Competition")
        logger.info("=" * 60)
        logger.info(f"Model type: {model_type}")
        logger.info(f"Output path: {output_path}")
        
        # Initialize trainer
        trainer = EnhancedTrainer(model_type=model_type)
        
        # Load data
        texts, labels = trainer.load_data()
        
        # Split data for evaluation
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            texts, labels, test_size=0.1, random_state=RANDOM_SEED, 
            stratify=labels if len(set(labels)) > 1 else None
        )
        
        logger.info(f"Training on {len(train_texts)} samples, testing on {len(test_texts)} samples")
        
        # Train model
        training_results = trainer.train(train_texts, train_labels)
        
        # Save model
        trainer.save_model(output_path)
        
        # Evaluate model
        evaluation_results = trainer.evaluate(test_texts, test_labels)
        
        # Save results
        results = {
            'training_results': training_results,
            'evaluation_results': evaluation_results,
            'model_type': model_type,
            'output_path': output_path,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(f'{output_path}_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info("=" * 60)
        logger.info("Training completed successfully!")
        logger.info(f"Model saved to: {output_path}")
        logger.info(f"Results saved to: {output_path}_results.json")
        
        if 'evaluation_results' in results:
            eval_results = results['evaluation_results']
            logger.info(f"Final Performance:")
            logger.info(f"  Accuracy: {eval_results.get('accuracy', 0):.4f}")
            logger.info(f"  F1 Score: {eval_results.get('f1_score', 0):.4f}")
        
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
