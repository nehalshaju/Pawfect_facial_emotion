"""
Model architecture for Dog Emotion Recognition System
"""
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, 
    BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, 
    ModelCheckpoint, TensorBoard
)
from pathlib import Path
import logging

import config


class ModelBuilder:
    """Builds and configures the dog emotion recognition model"""
    
    def __init__(self, num_classes: int, logger: logging.Logger):
        """
        Initialize ModelBuilder
        
        Args:
            num_classes: Number of emotion classes
            logger: Logger instance
        """
        self.num_classes = num_classes
        self.logger = logger
        self.model = None
        self.base_model = None
        
    def build_model(self) -> Model:
        """
        Build the model architecture using MobileNetV2
        
        Returns:
            Compiled Keras model
        """
        self.logger.info("Building model architecture...")
        
        # Input layer
        input_tensor = Input(shape=(*config.IMG_SIZE, config.IMG_CHANNELS))
        
        # Base model (MobileNetV2)
        self.base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_tensor=input_tensor,
            pooling=None
        )
        
        # Freeze base model layers initially
        self.base_model.trainable = False
        
        # Classification head
        x = self.base_model.output
        x = GlobalAveragePooling2D(name='global_avg_pool')(x)
        x = BatchNormalization(name='bn_1')(x)
        x = Dense(config.DENSE_UNITS, activation='relu', name='dense_1')(x)
        x = Dropout(config.DROPOUT_RATE, name='dropout_1')(x)
        x = BatchNormalization(name='bn_2')(x)
        x = Dense(config.DENSE_UNITS // 2, activation='relu', name='dense_2')(x)
        x = Dropout(config.DROPOUT_RATE / 2, name='dropout_2')(x)
        output = Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        # Create model
        self.model = Model(inputs=input_tensor, outputs=output, name='dog_emotion_model')
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=config.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy')]
        )
        
        self.logger.info(f"Model built successfully with {self.num_classes} output classes")
        self._log_model_summary()
        
        return self.model
    
    def _log_model_summary(self) -> None:
        """Log model architecture summary"""
        self.logger.info("\n" + "="*60)
        self.logger.info("MODEL ARCHITECTURE")
        self.logger.info("="*60)
        
        # Count parameters
        total_params = self.model.count_params()
        trainable_params = sum([tf.size(w).numpy() for w in self.model.trainable_weights])
        non_trainable_params = total_params - trainable_params
        
        self.logger.info(f"Total parameters: {total_params:,}")
        self.logger.info(f"Trainable parameters: {trainable_params:,}")
        self.logger.info(f"Non-trainable parameters: {non_trainable_params:,}")
        self.logger.info("="*60 + "\n")
    
    def unfreeze_base_model(self, num_layers: int = None) -> None:
        """
        Unfreeze base model layers for fine-tuning
        
        Args:
            num_layers: Number of layers to unfreeze from the top. 
                       If None, unfreezes all layers.
        """
        if num_layers is None:
            num_layers = len(self.base_model.layers)
        
        self.logger.info(f"Unfreezing last {num_layers} layers for fine-tuning...")
        
        # Freeze all layers first
        self.base_model.trainable = True
        
        # Keep early layers frozen
        for layer in self.base_model.layers[:-num_layers]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=Adam(learning_rate=config.FINE_TUNE_LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy')]
        )
        
        trainable_params = sum([tf.size(w).numpy() for w in self.model.trainable_weights])
        self.logger.info(f"Trainable parameters after unfreezing: {trainable_params:,}")
    
    def get_callbacks(self, fine_tuning: bool = False) -> list:
        """
        Get training callbacks
        
        Args:
            fine_tuning: Whether this is for fine-tuning phase
            
        Returns:
            List of Keras callbacks
        """
        callbacks = []
        
        # Model checkpoint
        checkpoint_path = config.MODEL_PATH
        if fine_tuning:
            checkpoint_path = config.MODEL_DIR / f"{config.MODEL_NAME}_finetuned.keras"
        
        callbacks.append(
            ModelCheckpoint(
                filepath=checkpoint_path,
                monitor='val_accuracy',
                mode='max',
                save_best_only=True,
                verbose=1
            )
        )
        
        # Early stopping
        callbacks.append(
            EarlyStopping(
                monitor='val_loss',
                patience=config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            )
        )
        
        # Reduce learning rate on plateau
        callbacks.append(
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=config.REDUCE_LR_FACTOR,
                patience=config.REDUCE_LR_PATIENCE,
                min_lr=config.MIN_LEARNING_RATE,
                verbose=1
            )
        )
        
        # TensorBoard (optional, commented out by default)
        # log_dir = config.LOGS_DIR / f"tensorboard_{utils.get_timestamp()}"
        # callbacks.append(TensorBoard(log_dir=log_dir, histogram_freq=1))
        
        return callbacks
    
    def load_model(self, model_path: Path = None) -> Model:
        """
        Load a trained model
        
        Args:
            model_path: Path to model file. If None, uses default path.
            
        Returns:
            Loaded Keras model
        """
        if model_path is None:
            model_path = config.MODEL_PATH
        
        self.logger.info(f"Loading model from {model_path}")
        
        try:
            self.model = tf.keras.models.load_model(model_path)
            self.logger.info("Model loaded successfully")
            return self.model
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise
    
    def save_model(self, model_path: Path = None) -> None:
        """
        Save the model
        
        Args:
            model_path: Path to save model. If None, uses default path.
        """
        if model_path is None:
            model_path = config.MODEL_PATH
        
        self.logger.info(f"Saving model to {model_path}")
        self.model.save(model_path)
        self.logger.info("Model saved successfully")