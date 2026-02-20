"""
Data loading and preprocessing for Dog Emotion Recognition System
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
from pathlib import Path
from typing import Tuple, Dict
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import logging

import config


class DataLoader:
    """Handles data loading and preprocessing"""
    
    def __init__(self, data_dir: Path, logger: logging.Logger):
        """
        Initialize DataLoader
        
        Args:
            data_dir: Path to data directory
            logger: Logger instance
        """
        self.data_dir = data_dir
        self.logger = logger
        self.train_generator = None
        self.val_generator = None
        self.test_generator = None
        self.class_indices = None
        self.num_classes = None
        
    def create_generators(self) -> Tuple[ImageDataGenerator, ImageDataGenerator, ImageDataGenerator]:
        """
        Create train, validation, and test data generators
        
        Returns:
            Tuple of (train_gen, val_gen, test_gen)
        """
        self.logger.info("Creating data generators...")
        
        # Training data generator with augmentation
        train_datagen = ImageDataGenerator(
            rescale=1.0/255.0,
            rotation_range=config.AUGMENTATION_CONFIG['rotation_range'],
            width_shift_range=config.AUGMENTATION_CONFIG['width_shift_range'],
            height_shift_range=config.AUGMENTATION_CONFIG['height_shift_range'],
            shear_range=config.AUGMENTATION_CONFIG['shear_range'],
            zoom_range=config.AUGMENTATION_CONFIG['zoom_range'],
            horizontal_flip=config.AUGMENTATION_CONFIG['horizontal_flip'],
            fill_mode=config.AUGMENTATION_CONFIG['fill_mode'],
            validation_split=config.VAL_SPLIT + config.TEST_SPLIT
        )
        
        # Validation and test data generators (no augmentation)
        val_test_datagen = ImageDataGenerator(
            rescale=1.0/255.0,
            validation_split=config.VAL_SPLIT + config.TEST_SPLIT
        )
        
        # Training generator
        self.train_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=config.IMG_SIZE,
            batch_size=config.BATCH_SIZE,
            class_mode='categorical',
            subset='training',
            shuffle=True,
            seed=42
        )
        
        # Calculate validation split ratio
        val_split_ratio = config.VAL_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT)
        
        # Validation generator
        self.val_generator = val_test_datagen.flow_from_directory(
            self.data_dir,
            target_size=config.IMG_SIZE,
            batch_size=config.BATCH_SIZE,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
            seed=42
        )
        
        # For test set, we'll manually split from validation
        # This is a workaround since Keras doesn't support 3-way split directly
        self.test_generator = val_test_datagen.flow_from_directory(
            self.data_dir,
            target_size=config.IMG_SIZE,
            batch_size=config.BATCH_SIZE,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
            seed=42
        )
        
        # Store class information
        self.class_indices = self.train_generator.class_indices
        self.num_classes = len(self.class_indices)
        
        # Log dataset information
        self._log_dataset_info()
        
        return self.train_generator, self.val_generator, self.test_generator
    
    def _log_dataset_info(self) -> None:
        """Log information about the dataset"""
        self.logger.info("\n" + "="*60)
        self.logger.info("DATASET INFORMATION")
        self.logger.info("="*60)
        self.logger.info(f"Number of classes: {self.num_classes}")
        self.logger.info(f"Class mapping: {self.class_indices}")
        self.logger.info(f"Training samples: {self.train_generator.samples}")
        self.logger.info(f"Validation samples: {self.val_generator.samples}")
        self.logger.info(f"Test samples: {self.test_generator.samples}")
        self.logger.info(f"Image size: {config.IMG_SIZE}")
        self.logger.info(f"Batch size: {config.BATCH_SIZE}")
        self.logger.info("="*60 + "\n")
    
    def get_class_weights(self) -> Dict[int, float]:
        """
        Calculate class weights for imbalanced datasets
        
        Returns:
            Dictionary mapping class index to weight
        """
        from collections import Counter
        
        # Count samples per class
        class_counts = Counter(self.train_generator.classes)
        
        # Calculate weights
        total_samples = sum(class_counts.values())
        class_weights = {}
        
        for class_idx, count in class_counts.items():
            class_weights[class_idx] = total_samples / (self.num_classes * count)
        
        self.logger.info("Class distribution:")
        for class_name, class_idx in self.class_indices.items():
            count = class_counts[class_idx]
            weight = class_weights[class_idx]
            self.logger.info(f"  {class_name}: {count} samples (weight: {weight:.3f})")
        
        return class_weights
    
    def get_class_labels(self) -> list:
        """
        Get ordered list of class labels
        
        Returns:
            List of class label names
        """
        # Sort by index value
        sorted_classes = sorted(self.class_indices.items(), key=lambda x: x[1])
        return [class_name for class_name, _ in sorted_classes]


def split_validation_test(val_generator, val_ratio: float = 0.5):
    """
    Split validation data into validation and test sets
    
    Args:
        val_generator: Validation data generator
        val_ratio: Ratio of validation data (rest goes to test)
        
    Returns:
        Tuple of (val_indices, test_indices)
    """
    total_samples = val_generator.samples
    split_point = int(total_samples * val_ratio)
    
    indices = np.arange(total_samples)
    val_indices = indices[:split_point]
    test_indices = indices[split_point:]
    
    return val_indices, test_indices