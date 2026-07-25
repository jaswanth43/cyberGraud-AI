"""
Module 5: Isolation Forest Anomaly Detection

Trains an unsupervised Isolation Forest model to detect anomalous user behavior.
Uses engineered features to identify users with unusual activity patterns.

The model identifies users whose behavior deviates significantly from the norm,
without requiring labeled attack data during training (unsupervised approach).

Output: data/synthetic/isolation_forest_predictions.csv
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt

from generator.constants import (
    RANDOM_SEED,
    FEATURES_FILE,
    IF_CONTAMINATION,
    IF_N_ESTIMATORS,
)


class IsolationForestDetector:
    """
    Isolation Forest Anomaly Detection Model.
    
    Uses unsupervised learning to detect anomalous user behavior patterns.
    Identifies users whose feature vectors are significantly different from normal behavior.
    """
    
    def __init__(self):
        """Initialize the detector."""
        self.features_file = FEATURES_FILE
        self.output_file = "data/synthetic/isolation_forest_predictions.csv"
        self.model_file = "models/isolation_forest.pkl"
        self.features_df = None
        self.model = None
        self.predictions = None
        self.scores = None
        self.feature_cols = None
        
    def load_features(self) -> None:
        """Load engineered features from CSV."""
        print(f"Loading features from {self.features_file}...")
        self.features_df = pd.read_csv(self.features_file)
        print(f"[OK] Loaded {len(self.features_df)} feature vectors")
        
    def prepare_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for model training.
        
        Returns:
            Tuple of (feature_matrix, true_labels)
        """
        # Select numeric features for model training
        # Exclude: user_id, employee_name, role, department, office_location, 
        #          attack_type (text), is_attacked (already have label)
        exclude_cols = [
            'user_id', 'employee_name', 'role', 'department', 
            'office_location', 'attack_type', 'is_attacked'
        ]
        
        self.feature_cols = [
            col for col in self.features_df.columns 
            if col not in exclude_cols
        ]
        
        X = self.features_df[self.feature_cols].values
        y = self.features_df['label'].values  # True labels for evaluation
        
        # Handle any NaN values
        X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
        
        return X, y
    
    def train_model(self, X: np.ndarray) -> None:
        """
        Train Isolation Forest model.
        
        Args:
            X: Feature matrix
        """
        print(f"Training Isolation Forest model...")
        print(f"  Contamination: {IF_CONTAMINATION}")
        print(f"  N Estimators: {IF_N_ESTIMATORS}")
        
        self.model = IsolationForest(
            contamination=IF_CONTAMINATION,
            n_estimators=IF_N_ESTIMATORS,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        
        self.model.fit(X)
        print(f"[OK] Model trained on {len(X)} samples")
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions and anomaly scores.
        
        Args:
            X: Feature matrix
            
        Returns:
            Tuple of (predictions, scores)
        """
        print(f"Generating predictions...")
        
        # Get predictions (-1 for anomaly, 1 for normal)
        predictions_raw = self.model.predict(X)
        
        # Convert to binary (0 for normal, 1 for anomaly)
        predictions = (predictions_raw == -1).astype(int)
        
        # Get anomaly scores (higher = more anomalous)
        scores = -self.model.score_samples(X)  # Negate because lower scores indicate anomalies
        
        print(f"[OK] Generated {len(predictions)} predictions")
        print(f"  Anomalies detected: {predictions.sum()} ({predictions.sum()/len(predictions)*100:.1f}%)")
        
        return predictions, scores
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, y_scores: np.ndarray) -> Dict:
        """
        Evaluate model performance against true labels.
        
        Args:
            y_true: True labels (0=normal, 1=attack)
            y_pred: Predicted labels (0=normal, 1=anomaly)
            y_scores: Anomaly scores
            
        Returns:
            Dictionary of metrics
        """
        print("\n" + "=" * 60)
        print("ISOLATION FOREST MODEL EVALUATION")
        print("=" * 60)
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_true, y_scores)
        
        print(f"\nPerformance Metrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {roc_auc:.4f}")
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"  True Negatives:  {cm[0,0]}")
        print(f"  False Positives: {cm[0,1]}")
        print(f"  False Negatives: {cm[1,0]}")
        print(f"  True Positives:  {cm[1,1]}")
        
        # Detection Rate
        if y_true.sum() > 0:
            detection_rate = cm[1,1] / y_true.sum()
            print(f"\nDetection Rate (TP / Total Attacks): {detection_rate:.2%}")
        
        # False Positive Rate
        if cm[0,0] + cm[0,1] > 0:
            fp_rate = cm[0,1] / (cm[0,0] + cm[0,1])
            print(f"False Positive Rate: {fp_rate:.2%}")
        
        # Classification Report
        print(f"\nDetailed Classification Report:")
        print(classification_report(
            y_true, y_pred,
            target_names=['Normal', 'Attack'],
            zero_division=0
        ))
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
        }
    
    def save_predictions(self) -> None:
        """Save predictions to CSV."""
        output_path = Path(self.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving predictions to {self.output_file}...")
        
        results_df = pd.DataFrame({
            'user_id': self.features_df['user_id'],
            'employee_name': self.features_df['employee_name'],
            'role': self.features_df['role'],
            'department': self.features_df['department'],
            'office_location': self.features_df['office_location'],
            'is_normal': 1 - self.predictions,  # 1 for normal, 0 for anomaly
            'is_anomaly': self.predictions,     # 1 for anomaly, 0 for normal
            'anomaly_score': self.scores,
            'true_label': self.features_df['label'],
            'attack_type': self.features_df['attack_type'],
            'total_events': self.features_df['total_events'],
            'max_risk_score': self.features_df['max_risk_score'],
            'mean_risk_score': self.features_df['mean_risk_score'],
        })
        
        results_df = results_df.sort_values('anomaly_score', ascending=False).reset_index(drop=True)
        results_df.to_csv(self.output_file, index=False)
        
        print(f"[OK] Saved {len(results_df)} prediction results")
    
    def save_model(self) -> None:
        """Save trained model to disk."""
        model_path = Path(self.model_file)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.model_file, 'wb') as f:
            pickle.dump(self.model, f)
        
        print(f"[OK] Model saved to {self.model_file}")
    
    def print_top_anomalies(self, n: int = 10) -> None:
        """
        Print top N detected anomalies.
        
        Args:
            n: Number of top anomalies to print
        """
        print(f"\nTop {n} Detected Anomalies:")
        print("=" * 100)
        
        results_df = pd.DataFrame({
            'user_id': self.features_df['user_id'],
            'employee_name': self.features_df['employee_name'],
            'anomaly_score': self.scores,
            'prediction': self.predictions,
            'true_label': self.features_df['label'],
            'total_events': self.features_df['total_events'],
            'max_risk_score': self.features_df['max_risk_score'],
        })
        
        results_df = results_df.sort_values('anomaly_score', ascending=False)
        
        for idx, row in results_df.head(n).iterrows():
            label_str = "ATTACK" if row['true_label'] == 1 else "NORMAL"
            pred_str = "ANOMALY" if row['prediction'] == 1 else "NORMAL"
            match = "[OK]" if (row['true_label'] == row['prediction']) else "[X]"
            
            print(f"{match} {row['user_id']:12} {row['employee_name']:20} "
                  f"Score: {row['anomaly_score']:6.2f}  "
                  f"Pred: {pred_str:8}  True: {label_str:8}  "
                  f"Events: {row['total_events']:4.0f}  "
                  f"MaxRisk: {row['max_risk_score']:5.2f}")
        
        print("=" * 100)


def main():
    """Main execution function."""
    try:
        detector = IsolationForestDetector()
        
        # Load data
        detector.load_features()
        
        # Prepare data
        X, y = detector.prepare_data()
        
        # Train model
        detector.train_model(X)
        
        # Generate predictions
        predictions, scores = detector.predict(X)
        detector.predictions = predictions
        detector.scores = scores
        
        # Evaluate performance
        detector.evaluate_model(y, predictions, scores)
        
        # Save results
        detector.save_predictions()
        detector.save_model()
        
        # Display top anomalies
        detector.print_top_anomalies(n=15)
        
        print("\n" + "=" * 60)
        print("[OK] Module 5 (Isolation Forest) completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"[ERROR] Error in Isolation Forest: {str(e)}")
        raise


if __name__ == "__main__":
    main()