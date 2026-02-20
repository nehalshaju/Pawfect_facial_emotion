"""
Prediction script for Dog Emotion Recognition System
"""
import warnings
warnings.filterwarnings('ignore')

import sys
import argparse
from pathlib import Path
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

import config
import utils
from model_builder import ModelBuilder

try:
    from tensorflow.keras.preprocessing import image
    import tensorflow as tf
except ImportError as e:
    print(f"Error importing TensorFlow: {e}")
    print("Please install TensorFlow: pip install tensorflow")
    sys.exit(1)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Predict dog emotion from image'
    )
    parser.add_argument(
        'image_path',
        type=str,
        help='Path to image file'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        default=str(config.MODEL_PATH),
        help='Path to trained model'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=config.TOP_K_PREDICTIONS,
        help='Show top K predictions'
    )
    parser.add_argument(
        '--show-confidence',
        action='store_true',
        help='Show confidence scores for all classes'
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Process multiple images (pass directory path)'
    )
    
    return parser.parse_args()


def load_and_preprocess_image(img_path: Path, logger):
    """
    Load and preprocess image for prediction
    
    Args:
        img_path: Path to image
        logger: Logger instance
        
    Returns:
        Preprocessed image array
    """
    try:
        # Load image
        img = image.load_img(img_path, target_size=config.IMG_SIZE)
        
        # Convert to array
        img_array = image.img_to_array(img)
        
        # Expand dimensions (add batch dimension)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Normalize (same as training)
        img_array = img_array / 255.0
        
        return img_array
        
    except Exception as e:
        logger.error(f"Error loading image {img_path}: {e}")
        raise


def predict_single_image(model, img_path: Path, class_labels: list, 
                        top_k: int, show_confidence: bool, logger):
    """
    Make prediction on a single image
    
    Args:
        model: Trained Keras model
        img_path: Path to image
        class_labels: List of class labels
        top_k: Number of top predictions to show
        show_confidence: Whether to show all confidence scores
        logger: Logger instance
    """
    try:
        # Validate image path
        img_path = utils.validate_image_path(str(img_path), logger)
        
        # Load and preprocess image
        img_array = load_and_preprocess_image(img_path, logger)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        
        # Get top K predictions
        top_predictions = utils.format_predictions(
            predictions, class_labels, top_k
        )
        
        # Get primary prediction
        predicted_label, confidence = top_predictions[0]
        
        # Print results
        print("\n" + "="*60)
        print(f"IMAGE: {img_path.name}")
        print("="*60)
        print(f"Predicted Emotion: {predicted_label.upper()}")
        print(f"Confidence: {confidence:.2f}%")
        
        # Warning for low confidence
        if confidence < config.CONFIDENCE_THRESHOLD * 100:
            print(f"\n⚠️  WARNING: Low confidence ({confidence:.2f}%)")
            print("   Consider reviewing the prediction manually.")
        
        # Show top K predictions
        if top_k > 1:
            print(f"\nTop {top_k} Predictions:")
            for i, (label, conf) in enumerate(top_predictions, 1):
                print(f"  {i}. {label}: {conf:.2f}%")
        
        # Show all confidence scores
        if show_confidence:
            print("\nAll Class Confidences:")
            for i, label in enumerate(class_labels):
                conf = predictions[0][i] * 100
                bar = "█" * int(conf / 2)
                print(f"  {label:12s}: {conf:6.2f}% {bar}")
        
        print("="*60 + "\n")
        
    except Exception as e:
        logger.error(f"Error predicting image: {e}", exc_info=True)
        raise


def predict_batch(model, directory_path: Path, class_labels: list, 
                 top_k: int, show_confidence: bool, logger):
    """
    Make predictions on all images in a directory
    
    Args:
        model: Trained Keras model
        directory_path: Path to directory containing images
        class_labels: List of class labels
        top_k: Number of top predictions to show
        show_confidence: Whether to show all confidence scores
        logger: Logger instance
    """
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(list(directory_path.glob(f'*{ext}')))
        image_files.extend(list(directory_path.glob(f'*{ext.upper()}')))
    
    if not image_files:
        logger.error(f"No images found in {directory_path}")
        return
    
    logger.info(f"Found {len(image_files)} images to process")
    
    # Process each image
    results = []
    for img_path in image_files:
        try:
            predict_single_image(
                model, img_path, class_labels, 
                top_k, show_confidence, logger
            )
            results.append((img_path.name, "Success"))
        except Exception as e:
            logger.error(f"Failed to process {img_path.name}: {e}")
            results.append((img_path.name, "Failed"))
    
    # Summary
    successful = sum(1 for _, status in results if status == "Success")
    print("\n" + "="*60)
    print(f"BATCH PROCESSING SUMMARY")
    print("="*60)
    print(f"Total images: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(results) - successful}")
    print("="*60 + "\n")


def main():
    """Main prediction function"""
    args = parse_arguments()
    
    # Setup logging
    log_file = config.LOGS_DIR / f"prediction_{utils.get_timestamp()}.log"
    logger = utils.setup_logging(log_file)
    
    logger.info("="*60)
    logger.info("DOG EMOTION RECOGNITION - PREDICTION")
    logger.info("="*60)
    
    try:
        # Check if model exists
        model_path = Path(args.model_path)
        if not model_path.exists():
            logger.error(f"Model not found at {model_path}")
            print(f"\n❌ Error: Model not found at {model_path}")
            print("Please train the model first using train.py")
            sys.exit(1)
        
        # Check if class labels exist
        if not config.CLASS_LABELS_PATH.exists():
            logger.error(f"Class labels not found at {config.CLASS_LABELS_PATH}")
            print(f"\n❌ Error: Class labels not found")
            print("Please train the model first using train.py")
            sys.exit(1)
        
        # Load class labels
        class_labels_data = utils.load_json(config.CLASS_LABELS_PATH)
        class_labels = class_labels_data['labels']
        num_classes = class_labels_data['num_classes']
        
        logger.info(f"Loaded {num_classes} classes: {class_labels}")
        
        # Load model
        model_builder = ModelBuilder(num_classes, logger)
        model = model_builder.load_model(model_path)
        
        # Determine if batch or single prediction
        input_path = Path(args.image_path)
        
        if args.batch or input_path.is_dir():
            # Batch prediction
            if not input_path.is_dir():
                logger.error(f"{input_path} is not a directory")
                print(f"\n❌ Error: {input_path} is not a directory")
                sys.exit(1)
            
            predict_batch(
                model, input_path, class_labels,
                args.top_k, args.show_confidence, logger
            )
        else:
            # Single image prediction
            predict_single_image(
                model, input_path, class_labels,
                args.top_k, args.show_confidence, logger
            )
        
    except KeyboardInterrupt:
        logger.warning("\nPrediction interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error during prediction: {e}", exc_info=True)
        print(f"\n Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()