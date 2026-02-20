"""
Training script for Dog Emotion Recognition System
"""
import warnings
warnings.filterwarnings('ignore')

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

import config
import utils
from data_loader import DataLoader
from model_builder import ModelBuilder


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train Dog Emotion Recognition Model'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=str(config.DATA_DIR),
        help='Path to data directory'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=config.EPOCHS,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=config.BATCH_SIZE,
        help='Batch size for training'
    )
    parser.add_argument(
        '--fine-tune',
        action='store_true',
        help='Enable fine-tuning after initial training'
    )
    parser.add_argument(
        '--fine-tune-epochs',
        type=int,
        default=config.FINE_TUNE_EPOCHS,
        help='Number of fine-tuning epochs'
    )
    parser.add_argument(
        '--no-class-weights',
        action='store_true',
        help='Disable class weights for imbalanced datasets'
    )
    
    return parser.parse_args()


def train_model(args):
    """
    Main training function
    
    Args:
        args: Command line arguments
    """
    # Setup logging
    log_file = config.LOGS_DIR / f"training_{utils.get_timestamp()}.log"
    logger = utils.setup_logging(log_file)
    
    logger.info("="*60)
    logger.info("DOG EMOTION RECOGNITION - TRAINING")
    logger.info("="*60)
    logger.info(f"Log file: {log_file}")
    
    try:
        # Verify data structure
        data_dir = Path(args.data_dir)
        is_valid, class_names = utils.verify_data_structure(data_dir, logger)
        
        if not is_valid:
            logger.error("Invalid data structure. Exiting.")
            sys.exit(1)
        
        # Load data
        data_loader = DataLoader(data_dir, logger)
        train_gen, val_gen, test_gen = data_loader.create_generators()
        
        # Get class information
        class_labels = data_loader.get_class_labels()
        num_classes = data_loader.num_classes
        
        # Calculate class weights if needed
        class_weights = None
        if not args.no_class_weights:
            class_weights = data_loader.get_class_weights()
        
        # Build model
        model_builder = ModelBuilder(num_classes, logger)
        model = model_builder.build_model()
        
        # Get callbacks
        callbacks = model_builder.get_callbacks(fine_tuning=False)
        
        # Train model
        logger.info("\n" + "="*60)
        logger.info("STARTING INITIAL TRAINING")
        logger.info("="*60)
        
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.epochs,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        # Print training summary
        utils.print_training_summary(history.history, logger)
        
        # Fine-tuning phase
        if args.fine_tune:
            logger.info("\n" + "="*60)
            logger.info("STARTING FINE-TUNING")
            logger.info("="*60)
            
            model_builder.unfreeze_base_model(num_layers=config.FINE_TUNE_LAYERS)
            callbacks = model_builder.get_callbacks(fine_tuning=True)
            
            history_fine = model.fit(
                train_gen,
                validation_data=val_gen,
                epochs=args.fine_tune_epochs,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=1
            )
            
            utils.print_training_summary(history_fine.history, logger)
            
            # Combine histories
            for key in history.history.keys():
                history.history[key].extend(history_fine.history[key])
        
        # Evaluate on test set
        logger.info("\n" + "="*60)
        logger.info("EVALUATING ON TEST SET")
        logger.info("="*60)
        
        test_loss, test_acc, test_top2_acc = model.evaluate(test_gen, verbose=1)
        
        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test Accuracy: {test_acc*100:.2f}%")
        logger.info(f"Test Top-2 Accuracy: {test_top2_acc*100:.2f}%")
        
        # Save model
        model_builder.save_model()
        
        # Save class labels
        class_labels_dict = {
            'labels': class_labels,
            'class_indices': data_loader.class_indices,
            'num_classes': num_classes
        }
        utils.save_json(class_labels_dict, config.CLASS_LABELS_PATH)
        logger.info(f"Class labels saved to {config.CLASS_LABELS_PATH}")
        
        # Save training history
        history_dict = {
            'history': {k: [float(v) for v in vals] for k, vals in history.history.items()},
            'test_metrics': {
                'test_loss': float(test_loss),
                'test_accuracy': float(test_acc),
                'test_top2_accuracy': float(test_top2_acc)
            },
            'config': {
                'epochs': args.epochs,
                'batch_size': args.batch_size,
                'fine_tuning': args.fine_tune,
                'image_size': config.IMG_SIZE
            }
        }
        utils.save_json(history_dict, config.TRAINING_HISTORY_PATH)
        logger.info(f"Training history saved to {config.TRAINING_HISTORY_PATH}")
        
        logger.info("\n" + "="*60)
        logger.info("TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*60)
        logger.info(f"Model saved to: {config.MODEL_PATH}")
        logger.info(f"Class labels saved to: {config.CLASS_LABELS_PATH}")
        logger.info(f"Training history saved to: {config.TRAINING_HISTORY_PATH}")
        
    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error during training: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    args = parse_arguments()
    train_model(args)