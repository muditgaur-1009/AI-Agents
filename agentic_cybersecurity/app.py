# Enterprise Log Anomaly Detection System
# Advanced implementation with BERT-based transformers and automated retraining

import os
import re
import json
import logging
import sqlite3
import schedule
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, BertTokenizer, BertModel
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib

# Configuration
@dataclass
class Config:
    # Database settings
    DB_PATH: str = "logs_anomaly_detection.db"
    
    # Model settings
    MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    BERT_MODEL: str = "bert-base-uncased"
    EMBEDDING_DIM: int = 384
    
    # Training settings
    ANOMALY_THRESHOLD: float = -0.1
    CONTAMINATION: float = 0.1
    BATCH_SIZE: int = 32
    
    # Retraining settings
    RETRAIN_INTERVAL_HOURS: int = 24
    MIN_NEW_LOGS_FOR_RETRAIN: int = 1000
    
    # Log processing
    MAX_LOG_LENGTH: int = 512
    TIMESTAMP_PATTERNS: List[str] = None
    
    def __post_init__(self):
        if self.TIMESTAMP_PATTERNS is None:
            self.TIMESTAMP_PATTERNS = [
                r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}',
                r'\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}',
                r'\[.*?\]',
                r'\d{13}',  # Unix timestamp milliseconds
                r'\d{10}',  # Unix timestamp seconds
            ]

class DatabaseManager:
    """Handles all database operations for logs and model metadata"""
    
    def __init__(self, config: Config):
        self.config = config
        self.ensure_db_directory()
        self.init_database()
    
    def ensure_db_directory(self):
        """Ensure database directory exists and is writable"""
        try:
            db_path = Path(self.config.DB_PATH)
            db_dir = db_path.parent
            
            # Create directory if it doesn't exist
            db_dir.mkdir(parents=True, exist_ok=True)
            
            # Test write permissions
            test_file = db_dir / "test_write.tmp"
            try:
                test_file.write_text("test")
                test_file.unlink()
            except PermissionError:
                # Fallback to user directory
                import tempfile
                self.config.DB_PATH = os.path.join(tempfile.gettempdir(), "logs_anomaly_detection.db")
                print(f"Using fallback database path: {self.config.DB_PATH}")
        
        except Exception as e:
            # Ultimate fallback to current directory
            self.config.DB_PATH = "logs_anomaly_detection.db"
            print(f"Using current directory for database: {self.config.DB_PATH}")
    
    def init_database(self):
        """Initialize database with required tables"""
        
        conn = sqlite3.connect(self.config.DB_PATH)
        cursor = conn.cursor()
        
        # Logs table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_log TEXT NOT NULL,
                cleaned_log TEXT NOT NULL,
                embedding BLOB,
                is_anomaly BOOLEAN DEFAULT 0,
                confidence_score REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                source_system TEXT,
                processed BOOLEAN DEFAULT 0
            )
        ''')
        
        # Model metadata table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version TEXT NOT NULL,
                training_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                training_data_size INTEGER,
                performance_metrics TEXT,
                model_path TEXT,
                is_active BOOLEAN DEFAULT 0
            )
        ''')
        
        # System metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                logs_processed INTEGER,
                anomalies_detected INTEGER,
                false_positive_rate REAL,
                model_accuracy REAL
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def insert_log(self, raw_log: str, cleaned_log: str, source_system: str = "unknown"):
        """Insert a new log entry"""
        conn = sqlite3.connect(self.config.DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO logs (raw_log, cleaned_log, source_system)
            VALUES (?, ?, ?)
        ''', (raw_log, cleaned_log, source_system))
        
        log_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return log_id
    
    def update_log_anomaly(self, log_id: int, is_anomaly: bool, confidence: float, embedding: np.ndarray):
        """Update log with anomaly detection results"""
        conn = sqlite3.connect(self.config.DB_PATH)
        cursor = conn.cursor()
        
        embedding_blob = embedding.tobytes()
        
        cursor.execute('''
            UPDATE logs 
            SET is_anomaly = ?, confidence_score = ?, embedding = ?, processed = 1
            WHERE id = ?
        ''', (is_anomaly, confidence, embedding_blob, log_id))
        
        conn.commit()
        conn.close()
    
    def get_unprocessed_logs(self, limit: int = 1000) -> List[Tuple]:
        """Get unprocessed logs for training/detection"""
        conn = sqlite3.connect(self.config.DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, cleaned_log FROM logs 
            WHERE processed = 0 
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', (limit,))
        
        results = cursor.fetchall()
        conn.close()
        return results
    
    def get_training_data(self, days_back: int = 30) -> pd.DataFrame:
        """Get processed logs for model training"""
        conn = sqlite3.connect(self.config.DB_PATH)
        
        query = '''
            SELECT id, cleaned_log, is_anomaly, confidence_score, embedding
            FROM logs 
            WHERE processed = 1 
            AND timestamp >= datetime('now', '-{} days')
            ORDER BY timestamp DESC
        '''.format(days_back)
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

class LogPreprocessor:
    """Advanced log preprocessing with multiple cleaning strategies"""
    
    def __init__(self, config: Config):
        self.config = config
        self.timestamp_patterns = [re.compile(pattern) for pattern in config.TIMESTAMP_PATTERNS]
        
        # Common log noise patterns
        self.noise_patterns = [
            re.compile(r'\b\d+\.\d+\.\d+\.\d+\b'),  # IP addresses
            re.compile(r'\b[A-Fa-f0-9]{8}-[A-Fa-f0-9]{4}-[A-Fa-f0-9]{4}-[A-Fa-f0-9]{4}-[A-Fa-f0-9]{12}\b'),  # UUIDs
            re.compile(r'\b[A-Za-z0-9+/]{20,}={0,2}\b'),  # Base64 encoded strings
            re.compile(r'\b\d{10,}\b'),  # Long numbers (likely IDs or timestamps)
        ]
    
    def remove_timestamps(self, log_line: str) -> str:
        """Remove various timestamp formats from log lines"""
        cleaned = log_line
        for pattern in self.timestamp_patterns:
            cleaned = pattern.sub('', cleaned)
        return cleaned.strip()
    
    def normalize_log_levels(self, log_line: str) -> str:
        """Standardize log levels"""
        log_level_patterns = {
            r'\b(ERROR|ERR|FATAL|CRIT)\b': 'ERROR',
            r'\b(WARN|WARNING)\b': 'WARN',
            r'\b(INFO|INFORMATION)\b': 'INFO',
            r'\b(DEBUG|DBG|TRACE)\b': 'DEBUG'
        }
        
        normalized = log_line
        for pattern, replacement in log_level_patterns.items():
            normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
        
        return normalized
    
    def remove_variable_data(self, log_line: str) -> str:
        """Remove variable data while preserving log structure"""
        cleaned = log_line
        
        # Replace variable data with placeholders
        for pattern in self.noise_patterns:
            if pattern.pattern.find('IP') != -1:
                cleaned = pattern.sub('<IP_ADDRESS>', cleaned)
            elif pattern.pattern.find('UUID') != -1:
                cleaned = pattern.sub('<UUID>', cleaned)
            elif pattern.pattern.find('Base64') != -1:
                cleaned = pattern.sub('<ENCODED_DATA>', cleaned)
            else:
                cleaned = pattern.sub('<NUMERIC_ID>', cleaned)
        
        return cleaned
    
    def clean_and_normalize(self, raw_log: str) -> str:
        """Complete preprocessing pipeline"""
        if not raw_log or not raw_log.strip():
            return ""
        
        # Step 1: Remove timestamps
        cleaned = self.remove_timestamps(raw_log)
        
        # Step 2: Normalize log levels
        cleaned = self.normalize_log_levels(cleaned)
        
        # Step 3: Remove variable data
        cleaned = self.remove_variable_data(cleaned)
        
        # Step 4: Clean whitespace and special characters
        cleaned = re.sub(r'\s+', ' ', cleaned)  # Multiple spaces to single
        cleaned = re.sub(r'[^\w\s\-\.<>]', ' ', cleaned)  # Keep basic punctuation
        cleaned = cleaned.strip()
        
        # Step 5: Truncate if too long
        if len(cleaned) > self.config.MAX_LOG_LENGTH:
            cleaned = cleaned[:self.config.MAX_LOG_LENGTH]
        
        return cleaned

class BERTAnomalyDetector:
    """BERT-based anomaly detection with hybrid approach"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained sentence transformer
        self.sentence_model = SentenceTransformer(config.MODEL_NAME)
        
        # Isolation Forest for anomaly detection
        self.isolation_forest = IsolationForest(
            contamination=config.CONTAMINATION,
            random_state=42,
            n_estimators=100
        )
        
        self.scaler = StandardScaler()
        self.is_trained = False
        self.model_version = None
    
    def encode_logs(self, logs: List[str]) -> np.ndarray:
        """Convert logs to embeddings using sentence transformer"""
        if not logs:
            return np.array([])
        
        embeddings = self.sentence_model.encode(
            logs, 
            batch_size=self.config.BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def train_model(self, training_logs: List[str], labels: Optional[List[int]] = None):
        """Train the anomaly detection model"""
        print(f"Training model on {len(training_logs)} log entries...")
        
        # Generate embeddings
        embeddings = self.encode_logs(training_logs)
        
        if embeddings.size == 0:
            raise ValueError("No valid embeddings generated from training logs")
        
        # Scale features
        scaled_embeddings = self.scaler.fit_transform(embeddings)
        
        # Train isolation forest (unsupervised)
        self.isolation_forest.fit(scaled_embeddings)
        
        self.is_trained = True
        self.model_version = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print(f"Model training completed. Version: {self.model_version}")
        
        # Evaluate on training data if labels provided
        if labels:
            predictions = self.isolation_forest.predict(scaled_embeddings)
            predictions = [1 if p == -1 else 0 for p in predictions]  # Convert to binary
            print("\nTraining Data Evaluation:")
            print(classification_report(labels, predictions))
    
    def detect_anomalies(self, logs: List[str]) -> List[Tuple[bool, float]]:
        """Detect anomalies in new logs"""
        if not self.is_trained:
            raise ValueError("Model must be trained before detection")
        
        if not logs:
            return []
        
        # Generate embeddings
        embeddings = self.encode_logs(logs)
        scaled_embeddings = self.scaler.transform(embeddings)
        
        # Predict anomalies
        anomaly_predictions = self.isolation_forest.predict(scaled_embeddings)
        anomaly_scores = self.isolation_forest.decision_function(scaled_embeddings)
        
        # Convert to boolean and confidence scores
        results = []
        for pred, score in zip(anomaly_predictions, anomaly_scores):
            is_anomaly = pred == -1
            confidence = abs(score)  # Higher absolute score = higher confidence
            results.append((is_anomaly, confidence))
        
        return results
    
    def save_model(self, path: str):
        """Save trained model to disk"""
        if not self.is_trained:
            raise ValueError("No trained model to save")
        
        model_data = {
            'isolation_forest': self.isolation_forest,
            'scaler': self.scaler,
            'model_version': self.model_version,
            'config': self.config
        }
        
        joblib.dump(model_data, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load trained model from disk"""
        model_data = joblib.load(path)
        
        self.isolation_forest = model_data['isolation_forest']
        self.scaler = model_data['scaler']
        self.model_version = model_data['model_version']
        self.is_trained = True
        
        print(f"Model loaded. Version: {self.model_version}")

class LogAnomalyDetectionSystem:
    """Main system orchestrating all components"""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.db_manager = DatabaseManager(self.config)
        self.preprocessor = LogPreprocessor(self.config)
        self.detector = BERTAnomalyDetector(self.config)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('anomaly_detection_system.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # Initialize retraining scheduler
        self.setup_retraining_schedule()
    
    def ingest_logs(self, log_file_path: str, source_system: str = "unknown") -> int:
        """Ingest logs from file and store in database"""
        processed_count = 0
        
        try:
            with open(log_file_path, 'r', encoding='utf-8') as file:
                for line_num, raw_log in enumerate(file, 1):
                    raw_log = raw_log.strip()
                    if not raw_log:
                        continue
                    
                    try:
                        # Clean and preprocess the log
                        cleaned_log = self.preprocessor.clean_and_normalize(raw_log)
                        
                        if cleaned_log:  # Only process non-empty cleaned logs
                            log_id = self.db_manager.insert_log(raw_log, cleaned_log, source_system)
                            processed_count += 1
                            
                            if processed_count % 1000 == 0:
                                self.logger.info(f"Processed {processed_count} logs...")
                    
                    except Exception as e:
                        self.logger.error(f"Error processing line {line_num}: {e}")
                        continue
        
        except Exception as e:
            self.logger.error(f"Error reading log file {log_file_path}: {e}")
            return 0
        
        self.logger.info(f"Successfully ingested {processed_count} logs from {log_file_path}")
        return processed_count
    
    def ingest_log_batch(self, logs: List[str], source_system: str = "api") -> int:
        """Ingest a batch of logs from API or real-time source"""
        processed_count = 0
        
        for raw_log in logs:
            try:
                cleaned_log = self.preprocessor.clean_and_normalize(raw_log)
                if cleaned_log:
                    self.db_manager.insert_log(raw_log, cleaned_log, source_system)
                    processed_count += 1
            except Exception as e:
                self.logger.error(f"Error processing log: {e}")
                continue
        
        return processed_count
    
    def train_initial_model(self, min_logs: int = 5000):
        """Train the initial model with historical data"""
        # Get training data
        training_df = self.db_manager.get_training_data(days_back=90)
        
        if len(training_df) < min_logs:
            self.logger.warning(f"Insufficient training data: {len(training_df)} logs (minimum: {min_logs})")
            return False
        
        training_logs = training_df['cleaned_log'].tolist()
        
        # Train the model
        self.detector.train_model(training_logs)
        
        # Save model
        model_path = f"models/anomaly_model_{self.detector.model_version}.joblib"
        os.makedirs("models", exist_ok=True)
        self.detector.save_model(model_path)
        
        # Update database with model metadata
        conn = sqlite3.connect(self.config.DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO model_metadata 
            (model_version, training_data_size, model_path, is_active)
            VALUES (?, ?, ?, 1)
        ''', (self.detector.model_version, len(training_logs), model_path))
        
        # Deactivate previous models
        cursor.execute('''
            UPDATE model_metadata 
            SET is_active = 0 
            WHERE model_version != ? AND is_active = 1
        ''', (self.detector.model_version,))
        
        conn.commit()
        conn.close()
        
        self.logger.info(f"Initial model training completed with {len(training_logs)} logs")
        return True
    
    def process_unprocessed_logs(self):
        """Process logs that haven't been analyzed yet"""
        unprocessed_logs = self.db_manager.get_unprocessed_logs()
        
        if not unprocessed_logs:
            self.logger.info("No unprocessed logs found")
            return
        
        if not self.detector.is_trained:
            self.logger.warning("Model not trained. Cannot process logs.")
            return
        
        # Extract log IDs and text
        log_ids = [log[0] for log in unprocessed_logs]
        log_texts = [log[1] for log in unprocessed_logs]
        
        # Generate embeddings and detect anomalies
        embeddings = self.detector.encode_logs(log_texts)
        anomaly_results = self.detector.detect_anomalies(log_texts)
        
        # Update database with results
        for log_id, embedding, (is_anomaly, confidence) in zip(log_ids, embeddings, anomaly_results):
            self.db_manager.update_log_anomaly(log_id, is_anomaly, confidence, embedding)
            
            if is_anomaly:
                self.logger.warning(f"ANOMALY DETECTED - Log ID: {log_id}, Confidence: {confidence:.3f}")
        
        anomaly_count = sum(1 for result in anomaly_results if result[0])
        self.logger.info(f"Processed {len(unprocessed_logs)} logs. Detected {anomaly_count} anomalies.")
    
    def retrain_model(self):
        """Retrain the model with recent data"""
        self.logger.info("Starting model retraining...")
        
        # Check if we have enough new data
        unprocessed_count = len(self.db_manager.get_unprocessed_logs())
        
        if unprocessed_count < self.config.MIN_NEW_LOGS_FOR_RETRAIN:
            self.logger.info(f"Insufficient new data for retraining: {unprocessed_count} logs")
            return
        
        # Get recent training data
        training_df = self.db_manager.get_training_data(days_back=7)  # Last week's data
        
        if len(training_df) < 1000:
            self.logger.warning("Insufficient recent data for retraining")
            return
        
        # Retrain model
        training_logs = training_df['cleaned_log'].tolist()
        self.detector.train_model(training_logs)
        
        # Save new model
        model_path = f"models/anomaly_model_{self.detector.model_version}.joblib"
        self.detector.save_model(model_path)
        
        # Update database
        conn = sqlite3.connect(self.config.DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO model_metadata 
            (model_version, training_data_size, model_path, is_active)
            VALUES (?, ?, ?, 1)
        ''', (self.detector.model_version, len(training_logs), model_path))
        
        cursor.execute('''
            UPDATE model_metadata 
            SET is_active = 0 
            WHERE model_version != ? AND is_active = 1
        ''', (self.detector.model_version,))
        
        conn.commit()
        conn.close()
        
        self.logger.info(f"Model retrained successfully. New version: {self.detector.model_version}")
    
    def setup_retraining_schedule(self):
        """Setup automatic retraining schedule"""
        schedule.every(self.config.RETRAIN_INTERVAL_HOURS).hours.do(self.retrain_model)
        schedule.every(10).minutes.do(self.process_unprocessed_logs)
    
    def get_anomaly_report(self, hours_back: int = 24) -> Dict:
        """Generate anomaly detection report"""
        conn = sqlite3.connect(self.config.DB_PATH)
        
        query = '''
            SELECT 
                COUNT(*) as total_logs,
                SUM(CASE WHEN is_anomaly = 1 THEN 1 ELSE 0 END) as anomalies,
                AVG(confidence_score) as avg_confidence,
                source_system
            FROM logs 
            WHERE timestamp >= datetime('now', '-{} hours')
            AND processed = 1
            GROUP BY source_system
        '''.format(hours_back)
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'period_hours': hours_back,
            'systems': df.to_dict('records') if not df.empty else [],
            'total_anomalies': int(df['anomalies'].sum()) if not df.empty else 0,
            'total_logs': int(df['total_logs'].sum()) if not df.empty else 0
        }
        
        return report
    
    def run_monitoring_loop(self):
        """Main monitoring loop"""
        self.logger.info("Starting log anomaly detection monitoring...")
        
        while True:
            try:
                # Run scheduled tasks
                schedule.run_pending()
                
                # Sleep for a short interval
                import time
                time.sleep(60)  # Check every minute
                
            except KeyboardInterrupt:
                self.logger.info("Monitoring stopped by user")
                break
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                import time
                time.sleep(300)  # Wait 5 minutes before retrying

class SecurityAlertManager:
    """Handles security alerts and notifications"""
    
    def __init__(self, config: Config):
        self.config = config
        self.alert_thresholds = {
            'high_anomaly_rate': 0.05,  # 5% of logs are anomalies
            'critical_confidence': 0.8,  # Very high confidence anomalies
            'burst_detection': 10       # 10+ anomalies in 10 minutes
        }
    
    def check_security_alerts(self, db_manager: DatabaseManager):
        """Check for security alert conditions"""
        conn = sqlite3.connect(self.config.DB_PATH)
        
        # Check for high anomaly rate in last hour
        cursor = conn.cursor()
        cursor.execute('''
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN is_anomaly = 1 THEN 1 ELSE 0 END) as anomalies
            FROM logs 
            WHERE timestamp >= datetime('now', '-1 hour')
            AND processed = 1
        ''')
        
        result = cursor.fetchone()
        if result and result[0] > 0:
            anomaly_rate = result[1] / result[0]
            
            if anomaly_rate >= self.alert_thresholds['high_anomaly_rate']:
                self.send_alert(
                    "HIGH_ANOMALY_RATE",
                    f"Anomaly rate: {anomaly_rate:.2%} in the last hour"
                )
        
        # Check for critical confidence anomalies
        cursor.execute('''
            SELECT COUNT(*) FROM logs 
            WHERE timestamp >= datetime('now', '-10 minutes')
            AND is_anomaly = 1 
            AND confidence_score >= ?
            AND processed = 1
        ''', (self.alert_thresholds['critical_confidence'],))
        
        critical_count = cursor.fetchone()[0]
        if critical_count >= 3:
            self.send_alert(
                "CRITICAL_ANOMALIES",
                f"{critical_count} high-confidence anomalies detected in 10 minutes"
            )
        
        conn.close()
    
    def send_alert(self, alert_type: str, message: str):
        """Send security alert (implement your notification system here)"""
        alert_data = {
            'timestamp': datetime.now().isoformat(),
            'type': alert_type,
            'message': message,
            'severity': 'HIGH' if 'CRITICAL' in alert_type else 'MEDIUM'
        }
        
        # Log the alert
        logging.error(f"SECURITY ALERT [{alert_type}]: {message}")
        
        # Here you would integrate with your notification system:
        # - Email alerts
        # - Slack/Teams notifications
        # - SIEM integration
        # - SMS alerts for critical issues
        
        print(f"🚨 SECURITY ALERT: {message}")

# Example usage and testing
def main():
    """Example usage of the log anomaly detection system"""
    
    # Initialize system
    config = Config()
    system = LogAnomalyDetectionSystem(config)
    alert_manager = SecurityAlertManager(config)
    
    # Example log data for testing
    sample_logs = [
        "2024-08-18 10:30:15 INFO User login successful for user123",
        "2024-08-18 10:30:16 INFO Database connection established",
        "2024-08-18 10:30:17 ERROR Failed login attempt from 192.168.1.100",
        "2024-08-18 10:30:18 WARN High memory usage detected: 85%",
        "2024-08-18 10:30:19 INFO File upload completed successfully",
        # Anomalous logs
        "2024-08-18 10:30:20 ERROR SQL injection attempt detected in parameter",
        "2024-08-18 10:30:21 CRITICAL Unauthorized access to admin panel",
        "2024-08-18 10:30:22 ERROR Multiple failed login attempts from 10.0.0.1",
        # Normal logs
        "2024-08-18 10:30:23 INFO Backup process started",
        "2024-08-18 10:30:24 INFO User logout successful",
    ]
    
    print("=== Log Anomaly Detection System Demo ===\n")
    
    # 1. Ingest sample logs
    print("1. Ingesting sample logs...")
    processed = system.ingest_log_batch(sample_logs, "demo_system")
    print(f"Processed {processed} logs\n")
    
    # 2. Train initial model
    print("2. Training initial model...")
    success = system.train_initial_model(min_logs=5)  # Lower threshold for demo
    
    if not success:
        print("Training failed - insufficient data. Adding more sample data...")
        # Add more sample data for training
        extended_logs = sample_logs * 100  # Duplicate for training
        system.ingest_log_batch(extended_logs, "demo_system")
        success = system.train_initial_model(min_logs=5)
    
    if success:
        print("Model trained successfully!\n")
        
        # 3. Process unprocessed logs
        print("3. Processing logs for anomaly detection...")
        system.process_unprocessed_logs()
        
        # 4. Generate report
        print("\n4. Generating anomaly report...")
        report = system.get_anomaly_report(hours_back=24)
        print(json.dumps(report, indent=2))
        
        # 5. Check for alerts
        print("\n5. Checking for security alerts...")
        alert_manager.check_security_alerts(system.db_manager)
        
        print("\n=== Demo completed successfully! ===")
        print("\nTo run continuous monitoring, call: system.run_monitoring_loop()")
        print("This will start the automated retraining and detection pipeline.")
    
    else:
        print("Training failed. Please check your data and try again.")

# API endpoints for integration (Flask/FastAPI example)
class LogAnomalyAPI:
    """REST API for the log anomaly detection system"""
    
    def __init__(self, system: LogAnomalyDetectionSystem):
        self.system = system
    
    def submit_logs(self, logs: List[str], source_system: str = "api") -> Dict:
        """API endpoint to submit logs for processing"""
        try:
            processed_count = self.system.ingest_log_batch(logs, source_system)
            
            # Process immediately if model is trained
            if self.system.detector.is_trained:
                self.system.process_unprocessed_logs()
            
            return {
                "status": "success",
                "processed_logs": processed_count,
                "timestamp": datetime.now().isoformat()
            }
        
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    def get_anomalies(self, hours_back: int = 24) -> Dict:
        """API endpoint to get recent anomalies"""
        try:
            conn = sqlite3.connect(self.system.config.DB_PATH)
            
            query = '''
                SELECT id, raw_log, cleaned_log, confidence_score, timestamp, source_system
                FROM logs 
                WHERE is_anomaly = 1 
                AND timestamp >= datetime('now', '-{} hours')
                ORDER BY confidence_score DESC, timestamp DESC
            '''.format(hours_back)
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            anomalies = df.to_dict('records') if not df.empty else []
            
            return {
                "status": "success",
                "anomalies": anomalies,
                "count": len(anomalies),
                "period_hours": hours_back,
                "timestamp": datetime.now().isoformat()
            }
        
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    def get_system_health(self) -> Dict:
        """API endpoint for system health check"""
        try:
            # Get basic metrics
            conn = sqlite3.connect(self.system.config.DB_PATH)
            cursor = conn.cursor()
            
            # Total logs processed
            cursor.execute("SELECT COUNT(*) FROM logs WHERE processed = 1")
            total_processed = cursor.fetchone()[0]
            
            # Recent anomalies
            cursor.execute('''
                SELECT COUNT(*) FROM logs 
                WHERE is_anomaly = 1 
                AND timestamp >= datetime('now', '-24 hours')
                AND processed = 1
            ''')
            recent_anomalies = cursor.fetchone()[0]
            
            # Model info
            cursor.execute('''
                SELECT model_version, training_timestamp, training_data_size
                FROM model_metadata 
                WHERE is_active = 1 
                ORDER BY training_timestamp DESC 
                LIMIT 1
            ''')
            model_info = cursor.fetchone()
            
            conn.close()
            
            return {
                "status": "healthy",
                "model_trained": self.system.detector.is_trained,
                "model_version": model_info[0] if model_info else None,
                "total_logs_processed": total_processed,
                "recent_anomalies_24h": recent_anomalies,
                "last_training": model_info[1] if model_info else None,
                "training_data_size": model_info[2] if model_info else None,
                "timestamp": datetime.now().isoformat()
            }
        
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }

# Advanced Features

class LogPatternAnalyzer:
    """Advanced pattern analysis for log categorization"""
    
    def __init__(self):
        self.common_patterns = {
            'authentication': [
                r'login|logout|authentication|auth|signin|signout',
                r'password|credential|token|session'
            ],
            'database': [
                r'database|db|sql|query|connection|transaction',
                r'insert|update|delete|select|commit|rollback'
            ],
            'network': [
                r'network|connection|socket|tcp|udp|http|https',
                r'request|response|timeout|refused|unreachable'
            ],
            'security': [
                r'security|breach|attack|threat|malware|virus',
                r'unauthorized|forbidden|denied|blocked|suspicious'
            ],
            'error': [
                r'error|exception|failure|crash|abort|fatal',
                r'stack trace|null pointer|out of memory'
            ]
        }
    
    def categorize_log(self, log_text: str) -> str:
        """Categorize log based on patterns"""
        log_lower = log_text.lower()
        
        for category, patterns in self.common_patterns.items():
            for pattern in patterns:
                if re.search(pattern, log_lower):
                    return category
        
        return 'general'
    
    def extract_features(self, log_text: str) -> Dict:
        """Extract additional features from logs"""
        features = {
            'length': len(log_text),
            'word_count': len(log_text.split()),
            'has_numbers': bool(re.search(r'\d', log_text)),
            'has_special_chars': bool(re.search(r'[!@#$%^&*()_+\-=\[\]{};:"\\|,.<>\?]', log_text)),
            'category': self.categorize_log(log_text),
            'uppercase_ratio': sum(1 for c in log_text if c.isupper()) / len(log_text) if log_text else 0
        }
        
        return features

class ModelPerformanceMonitor:
    """Monitor model performance and detect drift"""
    
    def __init__(self, config: Config):
        self.config = config
        self.performance_history = []
    
    def evaluate_model_performance(self, 
                                 detector: BERTAnomalyDetector, 
                                 test_logs: List[str], 
                                 true_labels: List[int]) -> Dict:
        """Evaluate current model performance"""
        if not detector.is_trained:
            return {"error": "Model not trained"}
        
        predictions = detector.detect_anomalies(test_logs)
        pred_labels = [1 if pred[0] else 0 for pred in predictions]
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        metrics = {
            'accuracy': accuracy_score(true_labels, pred_labels),
            'precision': precision_score(true_labels, pred_labels, zero_division=0),
            'recall': recall_score(true_labels, pred_labels, zero_division=0),
            'f1_score': f1_score(true_labels, pred_labels, zero_division=0),
            'timestamp': datetime.now().isoformat()
        }
        
        self.performance_history.append(metrics)
        return metrics
    
    def detect_model_drift(self, threshold: float = 0.1) -> bool:
        """Detect if model performance has degraded"""
        if len(self.performance_history) < 2:
            return False
        
        recent_f1 = self.performance_history[-1]['f1_score']
        baseline_f1 = np.mean([h['f1_score'] for h in self.performance_history[:-1]])
        
        drift = baseline_f1 - recent_f1
        return drift > threshold

# Flask API Implementation
def create_flask_app(system: LogAnomalyDetectionSystem):
    """Create Flask API for the system"""
    try:
        from flask import Flask, request, jsonify
        from flask_cors import CORS
    except ImportError:
        print("Flask not installed. Install with: pip install flask flask-cors")
        return None
    
    app = Flask(__name__)
    CORS(app)
    
    api = LogAnomalyAPI(system)
    
    @app.route('/health', methods=['GET'])
    def health_check():
        return jsonify(api.get_system_health())
    
    @app.route('/logs', methods=['POST'])
    def submit_logs():
        data = request.get_json()
        logs = data.get('logs', [])
        source = data.get('source_system', 'api')
        
        result = api.submit_logs(logs, source)
        return jsonify(result)
    
    @app.route('/anomalies', methods=['GET'])
    def get_anomalies():
        hours_back = request.args.get('hours', 24, type=int)
        result = api.get_anomalies(hours_back)
        return jsonify(result)
    
    @app.route('/report', methods=['GET'])
    def get_report():
        hours_back = request.args.get('hours', 24, type=int)
        report = system.get_anomaly_report(hours_back)
        return jsonify(report)
    
    @app.route('/retrain', methods=['POST'])
    def trigger_retrain():
        try:
            system.retrain_model()
            return jsonify({"status": "success", "message": "Retraining initiated"})
        except Exception as e:
            return jsonify({"status": "error", "error": str(e)})
    
    return app

# Production deployment utilities
class ProductionDeployment:
    """Production deployment utilities and configurations"""
    
    @staticmethod
    def setup_environment():
        """Setup production environment"""
        required_dirs = ['models', 'logs', 'data', 'backups']
        for dir_name in required_dirs:
            os.makedirs(dir_name, exist_ok=True)
        
        print("Production directories created")
    
    @staticmethod
    def create_systemd_service():
        """Generate systemd service file for Linux deployment"""
        service_content = """[Unit]
Description=Log Anomaly Detection System
After=network.target

[Service]
Type=simple
User=logmonitor
WorkingDirectory=/opt/log-anomaly-detection
ExecStart=/opt/log-anomaly-detection/venv/bin/python main.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
"""
        with open('log-anomaly-detection.service', 'w') as f:
            f.write(service_content)
        
        print("Systemd service file created: log-anomaly-detection.service")
    
    @staticmethod
    def create_docker_compose():
        """Generate Docker Compose for containerized deployment"""
        compose_content = """version: '3.8'

services:
  log-anomaly-detector:
    build: .
    ports:
      - "5000:5000"
    volumes:
      - ./data:/app/data
      - ./models:/app/models
      - ./logs:/app/logs
    environment:
      - FLASK_ENV=production
      - DB_PATH=/app/data/logs_anomaly_detection.db
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  prometheus:
    image: prom/prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml

  grafana:
    image: grafana/grafana
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana-storage:/var/lib/grafana

volumes:
  grafana-storage:
"""
        with open('docker-compose.yml', 'w') as f:
            f.write(compose_content)
        
        print("Docker Compose file created: docker-compose.yml")

# Performance optimization utilities
class PerformanceOptimizer:
    """Optimize system performance for large-scale deployments"""
    
    @staticmethod
    def batch_process_logs(system: LogAnomalyDetectionSystem, batch_size: int = 1000):
        """Process logs in optimized batches"""
        while True:
            unprocessed = system.db_manager.get_unprocessed_logs(batch_size)
            
            if not unprocessed:
                break
            
            # Process in smaller chunks for memory efficiency
            chunk_size = min(100, len(unprocessed))
            
            for i in range(0, len(unprocessed), chunk_size):
                chunk = unprocessed[i:i + chunk_size]
                log_ids = [log[0] for log in chunk]
                log_texts = [log[1] for log in chunk]
                
                # Generate embeddings and detect anomalies
                embeddings = system.detector.encode_logs(log_texts)
                anomaly_results = system.detector.detect_anomalies(log_texts)
                
                # Update database
                for log_id, embedding, (is_anomaly, confidence) in zip(log_ids, embeddings, anomaly_results):
                    system.db_manager.update_log_anomaly(log_id, is_anomaly, confidence, embedding)
            
            print(f"Processed batch of {len(unprocessed)} logs")
    
    @staticmethod
    def optimize_database(db_path: str):
        """Optimize database performance"""
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Create indexes for better query performance
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON logs(timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_logs_anomaly ON logs(is_anomaly)",
            "CREATE INDEX IF NOT EXISTS idx_logs_processed ON logs(processed)",
            "CREATE INDEX IF NOT EXISTS idx_logs_source ON logs(source_system)",
            "CREATE INDEX IF NOT EXISTS idx_model_active ON model_metadata(is_active)"
        ]
        
        for index_sql in indexes:
            cursor.execute(index_sql)
        
        # Vacuum database
        cursor.execute("VACUUM")
        
        conn.commit()
        conn.close()
        
        print("Database optimized with indexes")

# Example configuration for different environments
class EnvironmentConfigs:
    """Pre-configured settings for different deployment environments"""
    
    @staticmethod
    def development_config() -> Config:
        config = Config()
        config.RETRAIN_INTERVAL_HOURS = 1  # Retrain every hour for testing
        config.MIN_NEW_LOGS_FOR_RETRAIN = 100
        config.BATCH_SIZE = 16
        return config
    
    @staticmethod
    def production_config() -> Config:
        config = Config()
        config.RETRAIN_INTERVAL_HOURS = 24  # Daily retraining
        config.MIN_NEW_LOGS_FOR_RETRAIN = 5000
        config.BATCH_SIZE = 64
        
        # Use absolute path for production database
        if os.name == 'nt':  # Windows
            config.DB_PATH = os.path.join(os.environ.get('APPDATA', '.'), 'LogAnomalyDetection', 'production.db')
        else:  # Linux/Mac
            config.DB_PATH = os.path.join(os.path.expanduser('~'), '.log-anomaly-detection', 'production.db')
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
        
        return config
    
    @staticmethod
    def high_volume_config() -> Config:
        config = Config()
        config.RETRAIN_INTERVAL_HOURS = 12  # Twice daily
        config.MIN_NEW_LOGS_FOR_RETRAIN = 10000
        config.BATCH_SIZE = 128
        config.CONTAMINATION = 0.05  # Lower contamination for high volume
        return config

# Usage examples and testing suite
class TestSuite:
    """Comprehensive testing for the anomaly detection system"""
    
    def __init__(self, system: LogAnomalyDetectionSystem):
        self.system = system
    
    def generate_test_data(self, num_normal: int = 1000, num_anomalous: int = 100) -> Tuple[List[str], List[int]]:
        """Generate synthetic test data"""
        normal_logs = [
            "INFO User authentication successful",
            "INFO Database query executed in 45ms",
            "INFO File upload completed",
            "INFO Cache hit for user data",
            "INFO Backup process started",
            "WARN High CPU usage detected: 78%",
            "INFO Session created for user",
            "INFO Email sent successfully",
            "INFO Configuration loaded",
            "INFO Health check passed"
        ]
        
        anomalous_logs = [
            "ERROR SQL injection attempt detected",
            "CRITICAL Unauthorized admin access",
            "ERROR Multiple failed login attempts",
            "CRITICAL Data exfiltration detected",
            "ERROR Buffer overflow attempt",
            "CRITICAL Privilege escalation detected",
            "ERROR Malformed request with suspicious payload",
            "CRITICAL Unusual data access pattern",
            "ERROR Cross-site scripting attempt",
            "CRITICAL Unusual network traffic spike"
        ]
        
        # Generate test dataset
        logs = []
        labels = []
        
        # Add normal logs
        for _ in range(num_normal):
            log = np.random.choice(normal_logs)
            logs.append(log + f" - ID{np.random.randint(1000, 9999)}")
            labels.append(0)
        
        # Add anomalous logs
        for _ in range(num_anomalous):
            log = np.random.choice(anomalous_logs)
            logs.append(log + f" - ID{np.random.randint(1000, 9999)}")
            labels.append(1)
        
        # Shuffle the data
        combined = list(zip(logs, labels))
        np.random.shuffle(combined)
        logs, labels = zip(*combined)
        
        return list(logs), list(labels)
    
    def run_performance_test(self):
        """Run comprehensive performance test"""
        print("=== Running Performance Test ===\n")
        
        # Generate test data
        test_logs, test_labels = self.generate_test_data(2000, 200)
        
        # Split into training and testing
        split_idx = int(0.8 * len(test_logs))
        train_logs = test_logs[:split_idx]
        test_logs_subset = test_logs[split_idx:]
        test_labels_subset = test_labels[split_idx:]
        
        # Ingest training data
        print("Ingesting training data...")
        self.system.ingest_log_batch(train_logs, "test_system")
        
        # Train model
        print("Training model...")
        success = self.system.train_initial_model(min_logs=100)
        
        if not success:
            print("Training failed!")
            return
        
        # Test on remaining data
        print("Testing model performance...")
        predictions = self.system.detector.detect_anomalies([
            self.system.preprocessor.clean_and_normalize(log) 
            for log in test_logs_subset
        ])
        
        pred_labels = [1 if pred[0] else 0 for pred in predictions]
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        metrics = {
            'accuracy': accuracy_score(test_labels_subset, pred_labels),
            'precision': precision_score(test_labels_subset, pred_labels, zero_division=0),
            'recall': recall_score(test_labels_subset, pred_labels, zero_division=0),
            'f1_score': f1_score(test_labels_subset, pred_labels, zero_division=0)
        }
        
        print("\n=== Performance Results ===")
        for metric, value in metrics.items():
            print(f"{metric.capitalize()}: {value:.3f}")
        
        return metrics

# Installation and setup script
def install_requirements():
    """Install required dependencies"""
    requirements = [
        "torch>=1.9.0",
        "transformers>=4.20.0",
        "sentence-transformers>=2.2.0",
        "scikit-learn>=1.1.0",
        "pandas>=1.4.0",
        "numpy>=1.21.0",
        "schedule>=1.2.0",
        "flask>=2.2.0",
        "flask-cors>=3.0.0",
        "joblib>=1.1.0"
    ]
    
    print("Required packages:")
    for req in requirements:
        print(f"  - {req}")
    
    print("\nInstall with:")
    print("pip install " + " ".join(req.split('>=')[0] for req in requirements))

if __name__ == "__main__":
    # Example deployment with error handling
    print("=== Log Anomaly Detection System ===\n")
    
    try:
        # Setup environment
        ProductionDeployment.setup_environment()
        
        # Initialize system with development config for testing
        print("Initializing system...")
        config = EnvironmentConfigs.development_config()  # Use dev config for testing
        system = LogAnomalyDetectionSystem(config)
        
        print("System initialized successfully!")
        
        # Run tests
        print("\nRunning performance tests...")
        test_suite = TestSuite(system)
        metrics = test_suite.run_performance_test()
        
        if metrics:
            # Optimize database
            print("\nOptimizing database...")
            PerformanceOptimizer.optimize_database(config.DB_PATH)
            
            print("\n=== System Ready ===")
            print("System is fully operational!")
            
            # Example of real-time log processing
            print("\n=== Real-time Log Processing Example ===")
            
            # Simulate incoming logs
            incoming_logs = [
                "2024-08-18 15:30:01 INFO User logged in successfully",
                "2024-08-18 15:30:02 ERROR SQL injection attempt detected in user input",
                "2024-08-18 15:30:03 INFO Database backup completed",
                "2024-08-18 15:30:04 CRITICAL Unusual admin access from new location",
                "2024-08-18 15:30:05 INFO Cache refresh completed"
            ]
            
            # Process logs
            processed = system.ingest_log_batch(incoming_logs, "live_system")
            print(f"Processed {processed} incoming logs")
            
            # Check for anomalies
            system.process_unprocessed_logs()
            
            # Get recent anomalies
            api = LogAnomalyAPI(system)
            recent_anomalies = api.get_anomalies(1)
            
            if recent_anomalies['count'] > 0:
                print(f"\n🚨 Found {recent_anomalies['count']} anomalies in recent logs:")
                for anomaly in recent_anomalies['anomalies'][:3]:  # Show top 3
                    print(f"  - Confidence: {anomaly['confidence_score']:.3f} | {anomaly['raw_log'][:100]}...")
            else:
                print("\n✅ No anomalies detected in recent logs")
            
            # Create Flask app (optional)
            print("\n=== API Server Setup ===")
            try:
                app = create_flask_app(system)
                if app:
                    print("Flask API created successfully!")
                    print("To start the server, run:")
                    print("  app.run(host='0.0.0.0', port=5000, debug=False)")
                    print("\nAPI Endpoints:")
                    print("  GET  /health          - System health check")
                    print("  POST /logs            - Submit new logs")
                    print("  GET  /anomalies       - Get recent anomalies")
                    print("  GET  /report          - Get anomaly report")
                    print("  POST /retrain         - Trigger model retraining")
                else:
                    print("Flask not available. Install with: pip install flask flask-cors")
            except Exception as e:
                print(f"API setup failed: {e}")
            
            print("\n=== Monitoring Setup ===")
            print("To start continuous monitoring:")
            print("  system.run_monitoring_loop()")
            print("\nThis will:")
            print("  - Process new logs every 10 minutes")
            print("  - Retrain model every 24 hours")
            print("  - Generate security alerts for suspicious activity")
        
        else:
            print("Performance test failed. Check your configuration.")
    
    except Exception as e:
        print(f"System initialization failed: {e}")
        print("\nTroubleshooting steps:")
        print("1. Check file permissions in the current directory")
        print("2. Ensure you have write access to the database location")
        print("3. Try running as administrator/sudo if needed")
        print("4. Check disk space availability")
        
        # Try minimal fallback
        print("\nAttempting minimal system initialization...")
        try:
            simple_config = Config()
            simple_config.DB_PATH = "simple_test.db"
            simple_system = LogAnomalyDetectionSystem(simple_config)
            print("✅ Minimal system initialized successfully!")
            print("You can now use the system with basic functionality.")
        except Exception as fallback_error:
            print(f"❌ Minimal initialization also failed: {fallback_error}")
    
    # Print installation requirements regardless
    print("\n=== Installation Requirements ===")
    install_requirements()