#!/usr/bin/env python3
"""
Competition Submission Generation Script
Generates predictions for the test set and creates a competition-ready submission file.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import json
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('submission_generation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SubmissionGenerator:
    """Generates competition submissions using trained models."""
    
    def __init__(self, model_path='final_competition_model'):
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Label mapping
        self.label_map = {0: 'Missing', 1: 'Primary', 2: 'Secondary'}
        
        logger.info(f"Model loaded from {model_path}")
        logger.info(f"Using device: {self.device}")
    
    def predict_batch(self, texts, batch_size=8):
        """Generate predictions for a batch of texts."""
        predictions = []
        probabilities = []
        
        # Create dataset
        dataset = self._create_dataset(texts)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Generating predictions"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        return predictions, probabilities
    
    def _create_dataset(self, texts):
        """Create dataset for prediction."""
        class PredictionDataset:
            def __init__(self, texts, tokenizer, max_length=512):
                self.texts = texts
                self.tokenizer = tokenizer
                self.max_length = max_length
            
            def __len__(self):
                return len(self.texts)
            
            def __getitem__(self, idx):
                text = str(self.texts[idx])
                encoding = self.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=self.max_length,
                    return_tensors='pt'
                )
                return {
                    'input_ids': encoding['input_ids'].flatten(),
                    'attention_mask': encoding['attention_mask'].flatten()
                }
        
        return PredictionDataset(texts, self.tokenizer)
    
    def generate_submission(self, test_data_path, output_path='submission.csv'):
        """Generate competition submission file."""
        logger.info("Loading test data...")
        
        # Load test data
        if os.path.exists(test_data_path):
            test_data = pd.read_csv(test_data_path)
            logger.info(f"Loaded {len(test_data)} test samples")
        else:
            logger.error(f"Test data not found at {test_data_path}")
            return None
        
        # Prepare texts for prediction
        test_data['combined_text'] = test_data['text'].fillna('') + ' ' + test_data['context'].fillna('')
        
        logger.info("Generating predictions...")
        predictions, probabilities = self.predict_batch(test_data['combined_text'].values)
        
        # Map predictions to labels
        predicted_labels = [self.label_map[pred] for pred in predictions]
        
        # Create submission dataframe
        submission = pd.DataFrame({
            'article_id': test_data['article_id'],
            'dataset_id': test_data['dataset_id'],
            'type': predicted_labels
        })
        
        # Add confidence scores
        max_probs = np.max(probabilities, axis=1)
        submission['confidence'] = max_probs
        
        # Save submission
        submission.to_csv(output_path, index=False)
        logger.info(f"Submission saved to {output_path}")
        
        # Generate submission statistics
        stats = {
            'total_predictions': len(submission),
            'prediction_distribution': submission['type'].value_counts().to_dict(),
            'average_confidence': submission['confidence'].mean(),
            'generation_date': datetime.now().isoformat()
        }
        
        # Save statistics
        with open('submission_statistics.json', 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info("Submission statistics:")
        logger.info(f"Total predictions: {stats['total_predictions']}")
        logger.info(f"Prediction distribution: {stats['prediction_distribution']}")
        logger.info(f"Average confidence: {stats['average_confidence']:.4f}")
        
        return submission, stats

def create_sample_submission():
    """Create sample submission from test data if no predictions available."""
    logger.info("Creating sample submission...")
    
    # Load test data
    test_data_path = 'models/processed_test_data.csv'
    if not os.path.exists(test_data_path):
        logger.error("Test data not found")
        return None
    
    test_data = pd.read_csv(test_data_path)
    
    # Create sample submission with 'Missing' predictions
    sample_submission = pd.DataFrame({
        'article_id': test_data['article_id'],
        'dataset_id': test_data['dataset_id'],
        'type': 'Missing'  # Default prediction
    })
    
    output_path = 'sample_submission.csv'
    sample_submission.to_csv(output_path, index=False)
    logger.info(f"Sample submission saved to {output_path}")
    
    return sample_submission

def validate_submission(submission_path):
    """Validate submission format and content."""
    logger.info("Validating submission...")
    
    try:
        submission = pd.read_csv(submission_path)
        
        # Check required columns
        required_columns = ['article_id', 'dataset_id', 'type']
        missing_columns = [col for col in required_columns if col not in submission.columns]
        
        if missing_columns:
            logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check data types
        if not submission['type'].isin(['Missing', 'Primary', 'Secondary']).all():
            logger.error("Invalid prediction types found")
            return False
        
        # Check for missing values
        if submission.isnull().any().any():
            logger.error("Missing values found in submission")
            return False
        
        logger.info("Submission validation passed!")
        logger.info(f"Submission contains {len(submission)} predictions")
        logger.info(f"Prediction distribution: {submission['type'].value_counts().to_dict()}")
        
        return True
        
    except Exception as e:
        logger.error(f"Submission validation failed: {str(e)}")
        return False

def main():
    """Main submission generation process."""
    logger.info("Starting competition submission generation...")
    
    # Check if trained model exists
    model_paths = ['final_competition_model', 'best_competition_model']
    model_path = None
    
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if model_path is None:
        logger.warning("No trained model found. Creating sample submission...")
        create_sample_submission()
        return
    
    # Generate submission with trained model
    try:
        generator = SubmissionGenerator(model_path)
        
        # Generate submission
        test_data_path = 'models/processed_test_data.csv'
        submission, stats = generator.generate_submission(test_data_path, 'competition_submission.csv')
        
        if submission is not None:
            # Validate submission
            if validate_submission('competition_submission.csv'):
                logger.info("=== SUBMISSION GENERATION COMPLETE ===")
                logger.info("Competition-ready submission file created!")
                logger.info("File: competition_submission.csv")
                logger.info("Statistics: submission_statistics.json")
            else:
                logger.error("Submission validation failed")
        
    except Exception as e:
        logger.error(f"Submission generation failed: {str(e)}")
        logger.info("Creating sample submission as fallback...")
        create_sample_submission()

if __name__ == "__main__":
    main()
