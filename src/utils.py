"""
Utility functions for Dog Emotion Recognition System
"""
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from datetime import datetime

import config


def setup_logging(log_file: str = None) -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        log_file: Optional log file path
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger('DogEmotionRecognition')
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(config.LOG_FORMAT)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def save_json(data: dict, filepath: Path) -> None:
    """
    Save dictionary to JSON file
    
    Args:
        data: Dictionary to save
        filepath: Path to save file
    """
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=4)


def load_json(filepath: Path) -> dict:
    """
    Load JSON file
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Dictionary from JSON
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def verify_data_structure(data_dir: Path, logger: logging.Logger) -> Tuple[bool, List[str]]:
    """
    Verify that data directory has correct structure
    
    Args:
        data_dir: Path to data directory
        logger: Logger instance
        
    Returns:
        Tuple of (is_valid, list of class names)
    """
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        return False, []
    
    class_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    if len(class_dirs) < 2:
        logger.error(f"Need at least 2 class folders. Found: {len(class_dirs)}")
        return False, []
    
    class_names = [d.name for d in class_dirs]
    
    # Check each class has images
    for class_dir in class_dirs:
        images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg')) + \
                 list(class_dir.glob('*.png'))
        if len(images) == 0:
            logger.warning(f"No images found in {class_dir.name}")
    
    logger.info(f"Found {len(class_names)} classes: {class_names}")
    return True, class_names


def calculate_class_weights(class_counts: Dict[int, int]) -> Dict[int, float]:
    """
    Calculate balanced class weights
    
    Args:
        class_counts: Dictionary mapping class index to count
        
    Returns:
        Dictionary mapping class index to weight
    """
    total = sum(class_counts.values())
    num_classes = len(class_counts)
    
    weights = {}
    for class_idx, count in class_counts.items():
        weights[class_idx] = total / (num_classes * count)
    
    return weights


def format_predictions(predictions: np.ndarray, class_labels: List[str], 
                       top_k: int = 3) -> List[Tuple[str, float]]:
    """
    Format model predictions into readable format
    
    Args:
        predictions: Model prediction array
        class_labels: List of class label names
        top_k: Number of top predictions to return
        
    Returns:
        List of (label, confidence) tuples
    """
    # Get top k indices
    top_indices = np.argsort(predictions[0])[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        label = class_labels[idx]
        confidence = predictions[0][idx] * 100
        results.append((label, confidence))
    
    return results


def get_timestamp() -> str:
    """
    Get formatted timestamp
    
    Returns:
        Timestamp string
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def validate_image_path(image_path: str, logger: logging.Logger) -> Path:
    """
    Validate image path exists and is valid format
    
    Args:
        image_path: Path to image
        logger: Logger instance
        
    Returns:
        Path object if valid
        
    Raises:
        FileNotFoundError: If image doesn't exist
        ValueError: If image format is invalid
    """
    path = Path(image_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    if path.suffix.lower() not in valid_extensions:
        raise ValueError(f"Invalid image format. Supported: {valid_extensions}")
    
    return path


def print_training_summary(history: dict, logger: logging.Logger) -> None:
    """
    Print training summary
    
    Args:
        history: Training history dictionary
        logger: Logger instance
    """
    logger.info("\n" + "="*60)
    logger.info("TRAINING SUMMARY")
    logger.info("="*60)
    
    final_train_acc = history['accuracy'][-1] * 100
    final_val_acc = history['val_accuracy'][-1] * 100
    final_train_loss = history['loss'][-1]
    final_val_loss = history['val_loss'][-1]
    
    logger.info(f"Final Training Accuracy: {final_train_acc:.2f}%")
    logger.info(f"Final Validation Accuracy: {final_val_acc:.2f}%")
    logger.info(f"Final Training Loss: {final_train_loss:.4f}")
    logger.info(f"Final Validation Loss: {final_val_loss:.4f}")
    
    best_val_acc = max(history['val_accuracy']) * 100
    best_epoch = history['val_accuracy'].index(max(history['val_accuracy'])) + 1
    
    logger.info(f"Best Validation Accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
    logger.info("="*60 + "\n")