"""
Flask API for Dog Emotion Recognition
Provides both web UI and REST API endpoints for Flutter integration
"""
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import io
import base64
import traceback

import config
from utils import load_json, setup_logging
from model_builder import ModelBuilder

try:
    from tensorflow.keras.utils import load_img, img_to_array
    import tensorflow as tf
except ImportError:
    print("Error: TensorFlow not installed. Run: pip install tensorflow")
    sys.exit(1)

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp'}

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for model
model = None
class_labels = None
logger = None


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def load_model_and_labels():
    """Load the trained model and class labels"""
    global model, class_labels, logger
    
    logger = setup_logging()
    
    try:
        # Check if model exists
        if not config.MODEL_PATH.exists():
            logger.error(f"Model not found at {config.MODEL_PATH}")
            return False
        
        # Check if class labels exist
        if not config.CLASS_LABELS_PATH.exists():
            logger.error(f"Class labels not found at {config.CLASS_LABELS_PATH}")
            return False
        
        # Load class labels
        class_labels_data = load_json(config.CLASS_LABELS_PATH)
        class_labels = class_labels_data['labels']
        num_classes = class_labels_data['num_classes']
        
        logger.info(f"Loaded {num_classes} classes: {class_labels}")
        
        # Load model
        model_builder = ModelBuilder(num_classes, logger)
        model = model_builder.load_model(config.MODEL_PATH)
        
        logger.info("Model loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False


def preprocess_image(image_file):
    """
    Preprocess image for prediction
    
    Args:
        image_file: File object or path
        
    Returns:
        Preprocessed image array
    """
    # Load image
    img = Image.open(image_file)
    img = img.convert('RGB')
    img = img.resize(config.IMG_SIZE)
    
    # Convert to array
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    
    return img_array


def predict_emotion(image_file):
    """
    Make prediction on image
    
    Args:
        image_file: File object or path
        
    Returns:
        Dictionary with prediction results
    """
    try:
        # Preprocess image
        img_array = preprocess_image(image_file)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        
        # Get results
        predicted_idx = np.argmax(predictions[0])
        predicted_label = class_labels[predicted_idx]
        confidence = float(predictions[0][predicted_idx] * 100)
        
        # Get all class probabilities
        all_predictions = {
            class_labels[i]: float(predictions[0][i] * 100)
            for i in range(len(class_labels))
        }
        
        # Sort predictions by confidence
        sorted_predictions = sorted(
            all_predictions.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return {
            'success': True,
            'predicted_emotion': predicted_label,
            'confidence': round(confidence, 2),
            'all_predictions': all_predictions,
            'top_predictions': [
                {'emotion': label, 'confidence': round(conf, 2)}
                for label, conf in sorted_predictions[:3]
            ],
            'low_confidence': confidence < (config.CONFIDENCE_THRESHOLD * 100)
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {
            'success': False,
            'error': str(e)
        }


# ==================== WEB UI ROUTES ====================

@app.route('/')
def index():
    """Render web UI"""
    return render_template('index.html', classes=class_labels)


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'classes': class_labels
    })


# ==================== API ROUTES FOR FLUTTER ====================

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    API endpoint for prediction (for Flutter)
    
    Request:
        - file: Image file (multipart/form-data)
        OR
        - image: Base64 encoded image (JSON)
    
    Response:
        {
            "success": true,
            "predicted_emotion": "happy",
            "confidence": 87.45,
            "all_predictions": {...},
            "top_predictions": [...],
            "low_confidence": false
        }
    """
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded'
            }), 500
        
        # Handle file upload
        if 'file' in request.files:
            file = request.files['file']
            
            if file.filename == '':
                return jsonify({
                    'success': False,
                    'error': 'No file selected'
                }), 400
            
            if not allowed_file(file.filename):
                return jsonify({
                    'success': False,
                    'error': 'Invalid file type. Allowed: png, jpg, jpeg, bmp'
                }), 400
            
            # Make prediction
            result = predict_emotion(file)
            return jsonify(result)
        
        # Handle base64 image (for Flutter)
        elif request.is_json and 'image' in request.json:
            base64_image = request.json['image']
            
            # Remove data URL prefix if present
            if ',' in base64_image:
                base64_image = base64_image.split(',')[1]
            
            # Decode base64
            image_data = base64.b64decode(base64_image)
            image_file = io.BytesIO(image_data)
            
            # Make prediction
            result = predict_emotion(image_file)
            return jsonify(result)
        
        else:
            return jsonify({
                'success': False,
                'error': 'No image provided. Send either "file" or "image" (base64)'
            }), 400
            
    except Exception as e:
        logger.error(f"API error: {traceback.format_exc()}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/classes', methods=['GET'])
def api_classes():
    """
    Get available emotion classes
    
    Response:
        {
            "classes": ["angry", "happy", "relaxed", "sad"],
            "num_classes": 4
        }
    """
    return jsonify({
        'classes': class_labels,
        'num_classes': len(class_labels)
    })


@app.route('/api/model-info', methods=['GET'])
def api_model_info():
    """
    Get model information
    
    Response:
        {
            "model_path": "...",
            "classes": [...],
            "input_size": [224, 224],
            "confidence_threshold": 0.6
        }
    """
    return jsonify({
        'model_path': str(config.MODEL_PATH),
        'classes': class_labels,
        'input_size': list(config.IMG_SIZE),
        'confidence_threshold': config.CONFIDENCE_THRESHOLD,
        'model_loaded': model is not None
    })


# ==================== WEB UI UPLOAD ROUTE ====================

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload from web UI"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Make prediction
        result = predict_emotion(file)
        
        # Convert image to base64 for display
        file.seek(0)
        img = Image.open(file)
        img.thumbnail((400, 400))
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        result['image'] = f"data:image/jpeg;base64,{img_base64}"
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Upload error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500


# ==================== ERROR HANDLERS ====================

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({
        'success': False,
        'error': 'File too large. Maximum size: 16MB'
    }), 413


@app.errorhandler(404)
def not_found(e):
    """Handle 404 error"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def server_error(e):
    """Handle 500 error"""
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


# ==================== MAIN ====================

if __name__ == '__main__':
    print("="*60)
    print("DOG EMOTION RECOGNITION - FLASK API")
    print("="*60)
    
    # Load model
    print("\nLoading model...")
    if not load_model_and_labels():
        print("\n❌ Error: Could not load model")
        print("Please train the model first using: python src/train.py")
        sys.exit(1)
    
    print("✅ Model loaded successfully")
    print(f"✅ Classes: {class_labels}")
    
    print("\n" + "="*60)
    print("SERVER STARTING")
    print("="*60)
    print("\n🌐 Web UI: http://localhost:5000")
    print("🔌 API Endpoint: http://localhost:5000/api/predict")
    print("\nPress Ctrl+C to stop\n")
    
    # Run Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        use_reloader=False
    )