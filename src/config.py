"""
Configuration file for Dog Emotion Recognition System
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "images"
MODEL_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
MODEL_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Model configuration
MODEL_NAME = "dog_emotion_model"
MODEL_PATH = MODEL_DIR / f"{MODEL_NAME}.keras"
CLASS_LABELS_PATH = MODEL_DIR / "class_labels.json"
TRAINING_HISTORY_PATH = MODEL_DIR / "training_history.json"

# Image configuration
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS = 3

# Training configuration
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.0001
FINE_TUNE_LEARNING_RATE = 1e-5
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LAYERS = 30  # Number of layers to unfreeze for fine-tuning

# Data split ratios
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Data augmentation parameters
AUGMENTATION_CONFIG = {
    'rotation_range': 25,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'shear_range': 0.2,
    'zoom_range': 0.2,
    'horizontal_flip': True,
    'fill_mode': 'nearest'
}

# Model architecture
DROPOUT_RATE = 0.3
DENSE_UNITS = 256

# Callbacks configuration
EARLY_STOPPING_PATIENCE = 7
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5
MIN_LEARNING_RATE = 1e-7

# Prediction configuration
CONFIDENCE_THRESHOLD = 0.6  # Warn if prediction confidence is below this
TOP_K_PREDICTIONS = 3  # Show top K predictions

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# TensorFlow configuration
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'