#!/usr/bin/env python3
"""
Comprehensive training script for the Make Data Count competition.
This script demonstrates all the enhanced features of the training pipeline.
"""

import sys
from pathlib import Path
import argparse
import logging
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# Now import the modules
from train import (
    set_random_seed, load_and_preprocess_data, extract_text_features,
    cross_validate_model, train_ensemble_model, evaluate_model_performance,
    save_training_results, create_submission
)
from evaluate_model import ModelEvaluator

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('comprehensive_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def run_comprehensive_training():
    """Run comprehensive training with all features."""
    logger.info("Starting comprehensive training pipeline...")
    
    # Set random seed for reproducibility
    set_random_seed()
    
    # Load and preprocess data
    logger.info("Step 1: Loading and preprocessing data...")
    train_data, test_data = load_and_preprocess_data()
    
    if train_data.empty:
        logger.error("No training data found!")
        return None
    
    # Extract features
    logger.info("Step 2: Extracting features...")
    train_features, test_features, feature_extractor = extract_text_features(train_data, test_data)
    
    # Initialize results dictionary
    results = {
        'timestamp': datetime.now().isoformat(),
        'train_data_shape': train_data.shape,
        'test_data_shape': test_data.shape,
        'training_config': {
            'cross_validation': True,
            'ensemble_training': True,
            'evaluation': True
        }
    }
    
    # Step 3: Cross-validation training
    logger.info("Step 3: Performing cross-validation...")
    cv_results = cross_validate_model(train_data, n_folds=5)
    results['cross_validation'] = cv_results
    
    # Step 4: Ensemble training
    logger.info("Step 4: Training ensemble models...")
    ensemble_results = train_ensemble_model(train_data, n_models=3)
    results['ensemble_training'] = ensemble_results
    
    # Step 5: Model evaluation
    logger.info("Step 5: Evaluating models...")
    
    # Evaluate best cross-validation model
    best_cv_model_idx = max(range(len(cv_results['fold_results'])), 
                           key=lambda i: cv_results['fold_results'][i]['val_f1'])
    best_cv_model = cv_results['models'][best_cv_model_idx]
    
    if 'type' in test_data.columns:
        test_texts = test_data['text'].fillna('').tolist()
        test_labels = test_data['type'].tolist()
        
        cv_evaluation = evaluate_model_performance(
            best_cv_model, test_texts, test_labels, "Best CV Model"
        )
        results['cv_evaluation'] = cv_evaluation
    
    # Evaluate best ensemble model
    best_ensemble_key = max(ensemble_results.keys(), 
                           key=lambda k: ensemble_results[k]['cv_results']['overall_f1'])
    best_ensemble_model = ensemble_results[best_ensemble_key]['best_model']
    
    if 'type' in test_data.columns:
        ensemble_evaluation = evaluate_model_performance(
            best_ensemble_model, test_texts, test_labels, "Best Ensemble Model"
        )
        results['ensemble_evaluation'] = ensemble_evaluation
    
    # Step 6: Create submission with best model
    logger.info("Step 6: Creating submission...")
    
    # Use the better performing model for submission
    if 'cv_evaluation' in results and 'ensemble_evaluation' in results:
        if results['cv_evaluation']['f1_weighted'] > results['ensemble_evaluation']['f1_weighted']:
            submission_model = best_cv_model
            logger.info("Using best CV model for submission")
        else:
            submission_model = best_ensemble_model
            logger.info("Using best ensemble model for submission")
    else:
        submission_model = best_cv_model
        logger.info("Using best CV model for submission")
    
    submission = create_submission(submission_model, test_data, test_features)
    results['submission'] = submission.to_dict('records') if submission is not None else None
    
    # Step 7: Save results
    logger.info("Step 7: Saving results...")
    output_dir = Path('comprehensive_training_results')
    results_file = save_training_results(results, output_dir)
    
    logger.info("Comprehensive training completed!")
    logger.info(f"Results saved to: {results_file}")
    
    return results

def run_single_model_training():
    """Run single model training with cross-validation."""
    logger.info("Starting single model training...")
    
    # Set random seed
    set_random_seed()
    
    # Load data
    train_data, test_data = load_and_preprocess_data()
    
    if train_data.empty:
        logger.error("No training data found!")
        return None
    
    # Extract features
    train_features, test_features, feature_extractor = extract_text_features(train_data, test_data)
    
    # Cross-validation
    cv_results = cross_validate_model(train_data, n_folds=5)
    
    # Save results
    results = {
        'timestamp': datetime.now().isoformat(),
        'train_data_shape': train_data.shape,
        'test_data_shape': test_data.shape,
        'cv_results': cv_results
    }
    
    output_dir = Path('single_model_results')
    results_file = save_training_results(results, output_dir)
    
    logger.info("Single model training completed!")
    logger.info(f"Results saved to: {results_file}")
    
    return results

def run_ensemble_training():
    """Run ensemble training only."""
    logger.info("Starting ensemble training...")
    
    # Set random seed
    set_random_seed()
    
    # Load data
    train_data, test_data = load_and_preprocess_data()
    
    if train_data.empty:
        logger.error("No training data found!")
        return None
    
    # Extract features
    train_features, test_features, feature_extractor = extract_text_features(train_data, test_data)
    
    # Ensemble training
    ensemble_results = train_ensemble_model(train_data, n_models=3)
    
    # Save results
    results = {
        'timestamp': datetime.now().isoformat(),
        'train_data_shape': train_data.shape,
        'test_data_shape': test_data.shape,
        'ensemble_results': ensemble_results
    }
    
    output_dir = Path('ensemble_results')
    results_file = save_training_results(results, output_dir)
    
    logger.info("Ensemble training completed!")
    logger.info(f"Results saved to: {results_file}")
    
    return results

def evaluate_existing_model(model_path: str):
    """Evaluate an existing trained model."""
    logger.info(f"Evaluating existing model: {model_path}")
    
    # Load data
    train_data, test_data = load_and_preprocess_data()
    
    # Initialize evaluator
    evaluator = ModelEvaluator(model_path=model_path)
    
    # Prepare data
    train_texts = train_data['text'].fillna('').tolist()
    train_labels = train_data['type'].tolist()
    
    test_texts = test_data['text'].fillna('').tolist()
    test_labels = test_data['type'].tolist() if 'type' in test_data.columns else None
    
    # Perform evaluation
    cv_results = evaluator.cross_validate(train_texts, train_labels, n_folds=5)
    evaluator.evaluation_results['cv_results'] = cv_results
    
    if test_labels is not None:
        test_metrics = evaluator.evaluate_on_test_set(test_texts, test_labels)
        evaluator.evaluation_results['test_metrics'] = test_metrics
    
    # Save evaluation report
    output_dir = Path('model_evaluation_results')
    report_file = evaluator.create_evaluation_report(output_dir)
    
    logger.info("Model evaluation completed!")
    logger.info(f"Report saved to: {report_file}")
    
    return evaluator.evaluation_results

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description='Comprehensive training for Make Data Count competition')
    parser.add_argument('--mode', type=str, choices=['comprehensive', 'single', 'ensemble', 'evaluate'],
                       default='comprehensive', help='Training mode')
    parser.add_argument('--model-path', type=str, help='Path to existing model (for evaluation mode)')
    
    args = parser.parse_args()
    
    try:
        if args.mode == 'comprehensive':
            results = run_comprehensive_training()
        elif args.mode == 'single':
            results = run_single_model_training()
        elif args.mode == 'ensemble':
            results = run_ensemble_training()
        elif args.mode == 'evaluate':
            if not args.model_path:
                logger.error("Model path is required for evaluation mode")
                return
            results = evaluate_existing_model(args.model_path)
        else:
            logger.error(f"Unknown mode: {args.mode}")
            return
        
        if results:
            logger.info("Training/evaluation completed successfully!")
        else:
            logger.error("Training/evaluation failed!")
            
    except Exception as e:
        logger.error(f"Error during training/evaluation: {e}")
        raise

if __name__ == "__main__":
    main()
