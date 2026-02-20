"""
Test script for Dog Emotion Recognition API
"""
import requests
import json
import sys
from pathlib import Path

# Configuration
API_URL = "http://localhost:5000"
TEST_IMAGE = "test_dog.jpg"  # Change this to your test image


def print_section(title):
    """Print section header"""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)


def test_health():
    """Test health endpoint"""
    print_section("Testing Health Endpoint")
    
    try:
        response = requests.get(f"{API_URL}/health")
        data = response.json()
        
        print(f"✅ Status: {response.status_code}")
        print(f"✅ Model Loaded: {data.get('model_loaded')}")
        print(f"✅ Classes: {data.get('classes')}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_classes():
    """Test classes endpoint"""
    print_section("Testing Classes Endpoint")
    
    try:
        response = requests.get(f"{API_URL}/api/classes")
        data = response.json()
        
        print(f"✅ Status: {response.status_code}")
        print(f"✅ Number of classes: {data.get('num_classes')}")
        print(f"✅ Classes: {data.get('classes')}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_model_info():
    """Test model info endpoint"""
    print_section("Testing Model Info Endpoint")
    
    try:
        response = requests.get(f"{API_URL}/api/model-info")
        data = response.json()
        
        print(f"✅ Status: {response.status_code}")
        print(f"✅ Model Path: {data.get('model_path')}")
        print(f"✅ Input Size: {data.get('input_size')}")
        print(f"✅ Confidence Threshold: {data.get('confidence_threshold')}")
        print(f"✅ Model Loaded: {data.get('model_loaded')}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_prediction(image_path):
    """Test prediction endpoint with image file"""
    print_section("Testing Prediction Endpoint")
    
    if not Path(image_path).exists():
        print(f"❌ Error: Image not found at {image_path}")
        print("Please update TEST_IMAGE variable with a valid image path")
        return False
    
    try:
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{API_URL}/api/predict", files=files)
        
        data = response.json()
        
        if response.status_code == 200 and data.get('success'):
            print(f"✅ Status: {response.status_code}")
            print(f"✅ Predicted Emotion: {data.get('predicted_emotion').upper()}")
            print(f"✅ Confidence: {data.get('confidence')}%")
            
            if data.get('low_confidence'):
                print("⚠️  Warning: Low confidence prediction")
            
            print("\n📊 Top Predictions:")
            for i, pred in enumerate(data.get('top_predictions', []), 1):
                print(f"   {i}. {pred['emotion']}: {pred['confidence']}%")
            
            print("\n📈 All Predictions:")
            for emotion, conf in data.get('all_predictions', {}).items():
                bar = "█" * int(conf / 2)
                print(f"   {emotion:12s}: {conf:6.2f}% {bar}")
            
            return True
        else:
            print(f"❌ Status: {response.status_code}")
            print(f"❌ Error: {data.get('error', 'Unknown error')}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_prediction_base64(image_path):
    """Test prediction endpoint with base64 encoded image"""
    print_section("Testing Prediction with Base64")
    
    if not Path(image_path).exists():
        print(f"❌ Error: Image not found at {image_path}")
        return False
    
    try:
        import base64
        
        # Read and encode image
        with open(image_path, 'rb') as f:
            image_data = f.read()
        
        base64_image = base64.b64encode(image_data).decode('utf-8')
        
        # Send request
        response = requests.post(
            f"{API_URL}/api/predict",
            headers={'Content-Type': 'application/json'},
            json={'image': base64_image}
        )
        
        data = response.json()
        
        if response.status_code == 200 and data.get('success'):
            print(f"✅ Status: {response.status_code}")
            print(f"✅ Base64 method works!")
            print(f"✅ Predicted Emotion: {data.get('predicted_emotion').upper()}")
            print(f"✅ Confidence: {data.get('confidence')}%")
            return True
        else:
            print(f"❌ Status: {response.status_code}")
            print(f"❌ Error: {data.get('error', 'Unknown error')}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def run_all_tests():
    """Run all API tests"""
    print("\n" + "🚀"*30)
    print("  DOG EMOTION RECOGNITION API - TEST SUITE")
    print("🚀"*30)
    
    print(f"\n📡 Testing API at: {API_URL}")
    
    # Check if server is running
    try:
        requests.get(f"{API_URL}/health", timeout=5)
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Cannot connect to Flask server!")
        print(f"   Make sure the server is running at {API_URL}")
        print("   Run: python app.py")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        sys.exit(1)
    
    # Run tests
    results = []
    
    results.append(("Health Check", test_health()))
    results.append(("Get Classes", test_classes()))
    results.append(("Get Model Info", test_model_info()))
    
    # Only test prediction if image exists
    if Path(TEST_IMAGE).exists():
        results.append(("Prediction (File)", test_prediction(TEST_IMAGE)))
        results.append(("Prediction (Base64)", test_prediction_base64(TEST_IMAGE)))
    else:
        print_section("Skipping Prediction Tests")
        print(f"⚠️  Test image not found: {TEST_IMAGE}")
        print("   To test predictions, update TEST_IMAGE variable")
    
    # Print summary
    print_section("TEST SUMMARY")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print(f"\n{'='*60}")
    print(f"Results: {passed}/{total} tests passed")
    print(f"{'='*60}")
    
    if passed == total:
        print("\n🎉 All tests passed! API is working correctly.")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Check the output above.")
    
    return passed == total


def interactive_test():
    """Interactive testing mode"""
    print("\n" + "🔬"*30)
    print("  INTERACTIVE API TESTING")
    print("🔬"*30)
    
    while True:
        print("\n" + "="*60)
        print("Select a test:")
        print("="*60)
        print("1. Test Health")
        print("2. Test Classes")
        print("3. Test Model Info")
        print("4. Test Prediction (provide image path)")
        print("5. Run All Tests")
        print("6. Exit")
        print("="*60)
        
        choice = input("\nEnter choice (1-6): ").strip()
        
        if choice == '1':
            test_health()
        elif choice == '2':
            test_classes()
        elif choice == '3':
            test_model_info()
        elif choice == '4':
            image_path = input("Enter image path: ").strip()
            if Path(image_path).exists():
                test_prediction(image_path)
            else:
                print(f"❌ Image not found: {image_path}")
        elif choice == '5':
            run_all_tests()
        elif choice == '6':
            print("\n👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1-6.")


def main():
    """Main function"""
    if len(sys.argv) > 1:
        # Command line arguments
        if sys.argv[1] == '--interactive' or sys.argv[1] == '-i':
            interactive_test()
        elif sys.argv[1] == '--url':
            if len(sys.argv) > 2:
                global API_URL
                API_URL = sys.argv[2]
                run_all_tests()
            else:
                print("Usage: python test_api.py --url http://localhost:5000")
        elif sys.argv[1] == '--image':
            if len(sys.argv) > 2:
                global TEST_IMAGE
                TEST_IMAGE = sys.argv[2]
                run_all_tests()
            else:
                print("Usage: python test_api.py --image path/to/image.jpg")
        elif sys.argv[1] == '--help' or sys.argv[1] == '-h':
            print("""
Dog Emotion Recognition API Test Script

Usage:
    python test_api.py                          # Run all tests with defaults
    python test_api.py --interactive            # Interactive mode
    python test_api.py --url http://localhost:5000  # Custom URL
    python test_api.py --image path/to/dog.jpg  # Custom test image
    python test_api.py --help                   # Show this help

Examples:
    # Test local server
    python test_api.py
    
    # Test remote server
    python test_api.py --url http://192.168.1.100:5000
    
    # Test with specific image
    python test_api.py --image my_dog.jpg
    
    # Interactive mode
    python test_api.py --interactive
            """)
        else:
            print(f"Unknown argument: {sys.argv[1]}")
            print("Use --help for usage information")
    else:
        # Default: run all tests
        run_all_tests()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Tests interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)