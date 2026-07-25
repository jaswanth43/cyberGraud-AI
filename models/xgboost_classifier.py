"""
Module 6: XGBoost Multi-Class Attack Classifier

Trains a supervised XGBoost classifier to identify specific attack types.
Classifies detected attacks into 5 categories:
1. Brute Force
2. Impossible Travel
3. Device Spoofing
4. Data Exfiltration
5. Privilege Escalation

Output: data/synthetic/xgboost_predictions.csv
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    log_loss,
)
import matplotlib.pyplot as plt

from generator.constants import (
    RANDOM_SEED,
    FEATURES_FILE,
    XGBOOST_N_ESTIMATORS,
    XGBOOST_MAX_DEPTH,
    XGBOOST_LEARNING_RATE,
)


class XGBoostClassifier:
    """
    XGBoost Multi-Class Attack Classifier.
    
    Identifies specific attack types from engineered features.
    Uses supervised learning with labeled attack data.
    """
    
    def __init__(self):
        """Initialize the classifier."""
        self.features_file = FEATURES_FILE
        self.output_file = "data/synthetic/xgboost_predictions.csv"
        self.model_file = "models/xgboost_classifier.pkl"
        self.features_df = None
        self.model = None
        self.predictions = None
        self.probabilities = None
        self.feature_cols = None
        self.label_encoder = LabelEncoder()
        self.attack_types = []
        
    def load_features(self) -> None:
        """Load engineered features from CSV."""
        print(f"Loading features from {self.features_file}...")
        self.features_df = pd.read_csv(self.features_file)
        print(f"[OK] Loaded {len(self.features_df)} feature vectors")
        
    def prepare_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for model training.
        
        Returns:
            Tuple of (feature_matrix, labels, indices_of_attacked_users)
        """
        # Select numeric features for model training
        exclude_cols = [
            'user_id', 'employee_name', 'role', 'department', 
            'office_location', 'attack_type', 'is_attacked', 'label'
        ]
        
        self.feature_cols = [
            col for col in self.features_df.columns 
            if col not in exclude_cols
        ]
        
        # Only use attacked users (label=1) for training multi-class classifier
        attacked_mask = self.features_df['label'] == 1
        attacked_df = self.features_df[attacked_mask].copy()
        
        X = attacked_df[self.feature_cols].values
        
        # Encode attack types to numeric labels
        # Create list of unique attack types for reference
        self.attack_types = sorted(attacked_df['attack_type'].dropna().unique().tolist())
        print(f"Attack classes: {self.attack_types}")
        
        # Map attack types to labels
        self.label_encoder.fit(self.attack_types)
        y = self.label_encoder.transform(attacked_df['attack_type'])
        
        # Get indices of attacked users in original dataframe
        attacked_indices = attacked_df.index.values
        
        # Handle any NaN values
        X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
        
        print(f"[OK] Prepared data:")
        print(f"  Training samples: {len(X)}")
        print(f"  Features: {len(self.feature_cols)}")
        print(f"  Classes: {len(np.unique(y))}")
        
        # Print class distribution
        unique, counts = np.unique(y, return_counts=True)
        for uc, cnt in zip(unique, counts):
            attack_type = self.label_encoder.inverse_transform([uc])[0]
            print(f"    {attack_type}: {cnt}")
        
        return X, y, attacked_indices
    
    def train_model(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train XGBoost multi-class classifier.
        
        Args:
            X: Feature matrix
            y: Class labels
        """
        print(f"\nTraining XGBoost Classifier...")
        print(f"  N Estimators: {XGBOOST_N_ESTIMATORS}")
        print(f"  Max Depth: {XGBOOST_MAX_DEPTH}")
        print(f"  Learning Rate: {XGBOOST_LEARNING_RATE}")
        
        # For small dataset, use all data for training
        # In production, would use train_test_split
        self.model = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=len(np.unique(y)),
            n_estimators=XGBOOST_N_ESTIMATORS,
            max_depth=XGBOOST_MAX_DEPTH,
            learning_rate=XGBOOST_LEARNING_RATE,
            random_state=RANDOM_SEED,
            eval_metric='mlogloss',
            verbosity=0,
            n_jobs=-1,
        )
        
        self.model.fit(X, y)
        print(f"[OK] Model trained")
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions and probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Tuple of (class_predictions, probability_matrix)
        """
        print(f"\nGenerating predictions...")
        
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        print(f"[OK] Generated {len(predictions)} predictions")
        
        return predictions, probabilities
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Evaluate model performance.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary of metrics
        """
        print("\n" + "=" * 60)
        print("XGBOOST CLASSIFIER EVALUATION")
        print("=" * 60)
        
        accuracy = accuracy_score(y_true, y_pred)
        
        print(f"\nOverall Performance:")
        print(f"  Accuracy: {accuracy:.4f}")
        
        # Classification Report
        print(f"\nDetailed Classification Report:")
        target_names = self.label_encoder.inverse_transform(np.unique(y_true))
        print(classification_report(
            y_true, y_pred,
            target_names=target_names,
            zero_division=0
        ))
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        print(f"\nConfusion Matrix ({len(target_names)} classes):")
        print(cm)
        
        return {
            'accuracy': accuracy,
            'confusion_matrix': cm,
        }
    
    def save_predictions(self, attacked_indices: np.ndarray) -> None:
        """Save predictions to CSV."""
        output_path = Path(self.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving predictions to {self.output_file}...")
        
        # Create results for all users
        results_data = []
        
        for idx, row in self.features_df.iterrows():
            if row['label'] == 1:  # Attacked user
                # Find the prediction for this attacked user
                attacked_idx = list(attacked_indices).index(idx)
                predicted_class = self.predictions[attacked_idx]
                predicted_attack_type = self.label_encoder.inverse_transform([predicted_class])[0]
                
                # Get probabilities for each attack type
                probs = self.probabilities[attacked_idx]
                
                # Find max probability
                max_prob = probs[predicted_class]
                
                results_data.append({
                    'user_id': row['user_id'],
                    'employee_name': row['employee_name'],
                    'role': row['role'],
                    'department': row['department'],
                    'office_location': row['office_location'],
                    'true_attack_type': row['attack_type'],
                    'predicted_attack_type': predicted_attack_type,
                    'prediction_confidence': max_prob,
                    'is_correct': 1 if predicted_attack_type == row['attack_type'] else 0,
                    'total_events': row['total_events'],
                    'max_risk_score': row['max_risk_score'],
                    'mean_risk_score': row['mean_risk_score'],
                })
            else:  # Normal user (not attacked)
                results_data.append({
                    'user_id': row['user_id'],
                    'employee_name': row['employee_name'],
                    'role': row['role'],
                    'department': row['department'],
                    'office_location': row['office_location'],
                    'true_attack_type': 'Normal',
                    'predicted_attack_type': 'Normal',
                    'prediction_confidence': 1.0,
                    'is_correct': 1,
                    'total_events': row['total_events'],
                    'max_risk_score': row['max_risk_score'],
                    'mean_risk_score': row['mean_risk_score'],
                })
        
        results_df = pd.DataFrame(results_data)
        results_df.to_csv(self.output_file, index=False)
        
        print(f"[OK] Saved {len(results_df)} prediction results")
    
    def save_model(self) -> None:
        """Save trained model to disk."""
        model_path = Path(self.model_file)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model and label encoder
        self.model.save_model(self.model_file)
        
        # Also save label encoder as pickle
        encoder_file = self.model_file.replace('.pkl', '_encoder.pkl')
        with open(encoder_file, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        print(f"[OK] Model saved to {self.model_file}")
        print(f"[OK] Label encoder saved to {encoder_file}")
    
    def print_feature_importance(self, n: int = 15) -> None:
        """
        Print top N most important features.
        
        Args:
            n: Number of features to display
        """
        print(f"\nTop {n} Most Important Features:")
        print("=" * 60)
        
        feature_importance = self.model.feature_importances_
        feature_names = self.feature_cols
        
        # Create dataframe and sort
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance,
        }).sort_values('importance', ascending=False)
        
        for idx, row in importance_df.head(n).iterrows():
            bar_length = int(row['importance'] * 50)
            bar = '[' + '=' * bar_length + ' ' * (50 - bar_length) + ']'
            print(f"{row['feature']:25} {bar} {row['importance']:.4f}")
        
        print("=" * 60)
    
    def print_attack_classification_summary(self, attacked_indices: np.ndarray) -> None:
        """
        Print summary of attack classifications.
        
        Args:
            attacked_indices: Indices of attacked users
        """
        print(f"\nAttack Classification Summary:")
        print("=" * 80)
        
        correct_count = 0
        incorrect_count = 0
        
        for attacked_idx, original_idx in enumerate(attacked_indices):
            row = self.features_df.iloc[original_idx]
            predicted_class = self.predictions[attacked_idx]
            predicted_attack_type = self.label_encoder.inverse_transform([predicted_class])[0]
            
            is_correct = (predicted_attack_type == row['attack_type'])
            
            if is_correct:
                correct_count += 1
            else:
                incorrect_count += 1
        
        accuracy_pct = (correct_count / len(attacked_indices)) * 100 if len(attacked_indices) > 0 else 0
        
        print(f"Total Attacks Classified: {len(attacked_indices)}")
        print(f"Correct Classifications:  {correct_count} ({correct_count/len(attacked_indices)*100:.1f}%)")
        print(f"Incorrect Classifications: {incorrect_count} ({incorrect_count/len(attacked_indices)*100:.1f}%)")
        print("=" * 80)


def main():
    """Main execution function."""
    try:
        classifier = XGBoostClassifier()
        
        # Load data
        classifier.load_features()
        
        # Prepare data
        X, y, attacked_indices = classifier.prepare_data()
        
        # Train model
        classifier.train_model(X, y)
        
        # Generate predictions
        predictions, probabilities = classifier.predict(X)
        classifier.predictions = predictions
        classifier.probabilities = probabilities
        
        # Evaluate model
        classifier.evaluate_model(y, predictions)
        
        # Save results
        classifier.save_predictions(attacked_indices)
        classifier.save_model()
        
        # Display feature importance
        classifier.print_feature_importance(n=12)
        
        # Print attack classification summary
        classifier.print_attack_classification_summary(attacked_indices)
        
        print("\n" + "=" * 60)
        print("[OK] Module 6 (XGBoost Classifier) completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"[ERROR] Error in XGBoost Classifier: {str(e)}")
        raise


if __name__ == "__main__":
    main()
