#!/usr/bin/env python3
"""
Optimized Competition Submission Generation Script
Generates predictions for the test set with improved performance.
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
        logging.FileHandler('submission_generation_optimized.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class OptimizedSubmissionGenerator:
    """Generates competition submissions using trained models with optimized performance."""
    
    def __init__(self, model_path='best_competition_model'):
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model and tokenizer
        logger.info(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Label mapping
        self.label_map = {0: 'Missing', 1: 'Primary', 2: 'Secondary'}
        
        logger.info(f"Model loaded from {model_path}")
        logger.info(f"Using device: {self.device}")
    
    def predict_batch(self, texts, batch_size=32):
        """Generate predictions for a batch of texts with optimized batch size."""
        predictions = []
        probabilities = []
        
        # Create dataset
        dataset = self._create_dataset(texts)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        logger.info(f"Generating predictions for {len(texts)} samples with batch size {batch_size}...")
        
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
    
    def generate_submission(self, test_data_path='models/processed_test_data.csv', 
                          output_path='competition_submission_optimized.csv'):
        """Generate competition submission file."""
        logger.info("Starting optimized competition submission generation...")
        
        # Load test data
        logger.info(f"Loading test data from {test_data_path}...")
        try:
            test_data = pd.read_csv(test_data_path)
            logger.info(f"Loaded {len(test_data)} test samples")
        except FileNotFoundError:
            logger.error(f"Test data file not found: {test_data_path}")
            return None
        
        # Prepare texts for prediction
        texts = test_data['text'].fillna('').tolist()
        logger.info(f"Prepared {len(texts)} texts for prediction")
        
        # Generate predictions
        predictions, probabilities = self.predict_batch(texts, batch_size=32)
        
        # Create submission dataframe
        submission_data = []
        for i, (text, pred, prob) in enumerate(zip(texts, predictions, probabilities)):
            # Get the predicted label
            predicted_label = self.label_map.get(pred, 'Missing')
            
            # Create row for submission
            submission_data.append({
                'row_id': i,
                'article_id': test_data.iloc[i]['article_id'] if 'article_id' in test_data.columns else f"test_{i}",
                'dataset_id': test_data.iloc[i]['dataset_id'] if 'dataset_id' in test_data.columns else f"dataset_{i}",
                'type': predicted_label
            })
        
        # Create submission dataframe
        submission_df = pd.DataFrame(submission_data)
        
        # Save submission
        logger.info(f"Saving submission to {output_path}...")
        submission_df.to_csv(output_path, index=False)
        logger.info(f"Submission saved with {len(submission_df)} predictions")
        
        # Generate statistics
        self._generate_statistics(submission_df, output_path)
        
        return submission_df
    
    def _generate_statistics(self, submission_df, output_path):
        """Generate submission statistics."""
        stats = {
            'total_predictions': len(submission_df),
            'label_distribution': submission_df['type'].value_counts().to_dict(),
            'submission_file': output_path,
            'generated_at': datetime.now().isoformat()
        }
        
        # Save statistics
        stats_path = output_path.replace('.csv', '_statistics.json')
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info("Submission statistics:")
        logger.info(f"Total predictions: {stats['total_predictions']}")
        logger.info(f"Label distribution: {stats['label_distribution']}")
        logger.info(f"Statistics saved to: {stats_path}")

def main():
    """Main function to generate competition submission."""
    try:
        # Initialize generator
        generator = OptimizedSubmissionGenerator()
        
        # Generate submission
        submission_df = generator.generate_submission()
        
        if submission_df is not None:
            logger.info("✅ Competition submission generated successfully!")
            logger.info(f"📁 Submission file: competition_submission_optimized.csv")
            logger.info(f"📊 Total predictions: {len(submission_df)}")
            logger.info(f"🏆 Ready for Kaggle submission!")
        else:
            logger.error("❌ Failed to generate submission")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Error generating submission: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
