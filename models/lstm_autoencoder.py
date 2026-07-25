"""
Module 9: Sequence-Aware LSTM Autoencoder

Trains an unsupervised LSTM Autoencoder on sequential events.
Learns normal event sequence patterns and flags deviations (intrusions).
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # suppress TF logs

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import LSTM, RepeatVector, TimeDistributed, Dense, Input
import pickle

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from generator.constants import (
    RANDOM_SEED,
    EVENTS_WITH_ATTACKS_FILE,
    LSTM_PREDICTIONS_FILE,
)

# Set random seeds for reproducibility
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

WINDOW_SIZE = 10
EVENT_TYPES_MAP = {
    "Logon": 0, "Logoff": 1, "HTTP": 2, "File": 3, "API": 4,
    "USB Connect": 5, "USB Disconnect": 6, "Print": 7, "Email Send": 8, "Email Receive": 9
}
NUM_EVENT_TYPES = len(EVENT_TYPES_MAP)
FEATURE_DIM = NUM_EVENT_TYPES + 3  # event types (10) + risk_score (1) + hour (1) + status (1) = 13


class LSTMAutoencoderDetector:
    """
    LSTM Autoencoder for sequence-aware behavioral anomaly detection.
    """
    
    def __init__(self, events_file: str = EVENTS_WITH_ATTACKS_FILE, output_file: str = LSTM_PREDICTIONS_FILE):
        self.events_file = events_file
        self.output_file = output_file
        self.model_dir = Path("models")
        self.model_dir.mkdir(exist_ok=True)
        self.model_path = self.model_dir / "lstm_autoencoder.keras"
        self.scaler_path = self.model_dir / "lstm_scaler.pkl"
        
        self.events_df = None
        self.model = None
        self.threshold = None
        
    def load_events(self) -> None:
        """Load events from CSV."""
        print(f"Loading events from {self.events_file}...")
        self.events_df = pd.read_csv(self.events_file)
        self.events_df['timestamp'] = pd.to_datetime(self.events_df['timestamp'])
        self.events_df = self.events_df.sort_values(['user_id', 'timestamp'])
        print(f"[OK] Loaded {len(self.events_df)} events")

    def preprocess_events(self) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
        """
        Encode events into sequences per user.
        
        Returns:
            Dict mapping user_id to an array of sequences shape: (num_sequences, WINDOW_SIZE, FEATURE_DIM)
            Dict mapping user_id to user's true label (0/1)
        """
        user_sequences = {}
        user_labels = {}
        
        grouped = self.events_df.groupby('user_id')
        
        for user_id, grp in grouped:
            user_labels[user_id] = grp['label'].max()
            
            # Encode each event to vector of size 13
            event_vectors = []
            for _, r in grp.iterrows():
                vec = np.zeros(FEATURE_DIM)
                # Event type (one-hot)
                et = r['event_type']
                if et in EVENT_TYPES_MAP:
                    vec[EVENT_TYPES_MAP[et]] = 1.0
                
                # Risk score normalized (0-1)
                vec[NUM_EVENT_TYPES] = float(r['risk_score']) / 100.0
                
                # Hour normalized (0-1)
                vec[NUM_EVENT_TYPES + 1] = float(r['timestamp'].hour) / 23.0
                
                # Status
                vec[NUM_EVENT_TYPES + 2] = 1.0 if r['status'] == 'Success' else 0.0
                
                event_vectors.append(vec)
            
            event_vectors = np.array(event_vectors)
            
            # Build rolling sequences of WINDOW_SIZE
            seqs = []
            if len(event_vectors) >= WINDOW_SIZE:
                for i in range(len(event_vectors) - WINDOW_SIZE + 1):
                    seqs.append(event_vectors[i:i + WINDOW_SIZE])
                user_sequences[user_id] = np.array(seqs)
            else:
                # Pad sequence if too short
                pad_len = WINDOW_SIZE - len(event_vectors)
                padding = np.zeros((pad_len, FEATURE_DIM))
                padded = np.vstack([padding, event_vectors])
                user_sequences[user_id] = np.expand_dims(padded, axis=0)
                
        return user_sequences, user_labels

    def build_model(self) -> Model:
        """Create LSTM Autoencoder architecture."""
        inputs = Input(shape=(WINDOW_SIZE, FEATURE_DIM))
        
        # Encoder
        encoder = LSTM(16, activation='relu', return_sequences=False)(inputs)
        
        # Bridge
        bridge = RepeatVector(WINDOW_SIZE)(encoder)
        
        # Decoder
        decoder = LSTM(16, activation='relu', return_sequences=True)(bridge)
        
        # Outputs
        outputs = TimeDistributed(Dense(FEATURE_DIM))(decoder)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer='adam', loss='mse')
        return model

    def train(self, user_sequences: Dict[str, np.ndarray], user_labels: Dict[str, int]) -> None:
        """
        Train on normal sequence baselines (semi-supervised).
        """
        # Collect training sequences only from normal users (label == 0)
        train_seqs = []
        for uid, seqs in user_sequences.items():
            if user_labels[uid] == 0:
                train_seqs.append(seqs)
                
        X_train = np.vstack(train_seqs)
        print(f"Training LSTM Autoencoder on {len(X_train)} normal sequences...")
        
        self.model = self.build_model()
        
        # Fit model
        self.model.fit(
            X_train, X_train,
            epochs=5,
            batch_size=128,
            validation_split=0.1,
            verbose=1
        )
        
        # Save model
        self.model.save(str(self.model_path))
        print(f"[OK] Saved model to {self.model_path}")
        
        # Compute threshold based on 95th percentile of normal training errors
        predictions = self.model.predict(X_train)
        mse = np.mean(np.square(X_train - predictions), axis=(1, 2))
        self.threshold = float(np.percentile(mse, 95))
        print(f"[OK] Calculated normal reconstruction threshold: {self.threshold:.6f}")
        
        # Save threshold info
        with open(self.scaler_path, 'wb') as f:
            pickle.dump({'threshold': self.threshold}, f)
        print(f"[OK] Saved metadata to {self.scaler_path}")

    def evaluate_and_predict(self, user_sequences: Dict[str, np.ndarray], user_labels: Dict[str, int]) -> None:
        """
        Calculate reconstruction error for each user and save scores.
        """
        if self.model is None:
            self.model = tf.keras.models.load_model(str(self.model_path))
            with open(self.scaler_path, 'rb') as f:
                self.threshold = pickle.load(f)['threshold']
                
        results = []
        
        for uid, seqs in user_sequences.items():
            predictions = self.model.predict(seqs, verbose=0)
            # MSE per sequence
            mse_seqs = np.mean(np.square(seqs - predictions), axis=(1, 2))
            
            # User overall score is the max error among their sequences (to catch brief attacks)
            max_error = float(np.max(mse_seqs))
            mean_error = float(np.mean(mse_seqs))
            
            # Anomaly is flagged if any sequence exceeds threshold
            is_anomaly = 1 if max_error > self.threshold else 0
            
            results.append({
                'user_id': uid,
                'lstm_score': max_error,
                'lstm_mean_score': mean_error,
                'lstm_is_anomaly': is_anomaly,
                'true_label': user_labels[uid]
            })
            
        results_df = pd.DataFrame(results)
        results_df.to_csv(self.output_file, index=False)
        print(f"[OK] Saved predictions to {self.output_file}")
        
        # print performance metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        y_true = results_df['true_label'].values
        y_pred = results_df['lstm_is_anomaly'].values
        scores = results_df['lstm_score'].values
        
        print("\n" + "=" * 60)
        print("LSTM AUTOENCODER SEQUENCE DETECTOR EVALUATION")
        print("=" * 60)
        print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
        print(f"Precision: {precision_score(y_true, y_pred):.4f}")
        print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
        print(f"F1 Score:  {f1_score(y_true, y_pred):.4f}")
        print(f"ROC-AUC:   {roc_auc_score(y_true, scores):.4f}")
        print("=" * 60 + "\n")


def main():
    try:
        detector = LSTMAutoencoderDetector()
        detector.load_events()
        user_seqs, user_lbls = detector.preprocess_events()
        detector.train(user_seqs, user_lbls)
        detector.evaluate_and_predict(user_seqs, user_lbls)
        print("[OK] Module 9 (LSTM Autoencoder) completed successfully!")
    except Exception as e:
        print(f"[ERROR] Error in LSTM Autoencoder: {str(e)}")
        raise


if __name__ == "__main__":
    main()
