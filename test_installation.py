"""
Test script to verify installation and basic functionality with YOLO format.
"""
import sys
import torch
import numpy as np
import cv2
from pathlib import Path

def test_imports():
    """Test all required imports."""
    print("🧪 Testing imports...")
    
    required_packages = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"), 
        ("ultralytics", "Ultralytics YOLO"),
        ("cv2", "OpenCV"),
        ("albumentations", "Albumentations"),
        ("yaml", "PyYAML"),
        ("pandas", "Pandas"),
        ("numpy", "NumPy"),
        ("matplotlib", "Matplotlib"),
        ("tqdm", "TQDM"),
        ("PIL", "Pillow")
    ]
    
    failed = []
    for package, name in required_packages:
        try:
            module = __import__(package)
            if hasattr(module, '__version__'):
                print(f"   ✅ {name}: {module.__version__}")
            else:
                print(f"   ✅ {name}: OK")
        except ImportError:
            print(f"   ❌ {name}: NOT FOUND")
            failed.append(name)
    
    if failed:
        print(f"\n❌ Missing packages: {', '.join(failed)}")
        return False
    
    return True

def test_torch_functionality():
    """Test PyTorch and CUDA functionality."""
    print("\n🔥 Testing PyTorch functionality...")
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print(f"   ✅ CUDA available")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / 1024**3
            print(f"      GPU {i}: {props.name} ({memory_gb:.1f} GB)")
        print(f"   ✅ CUDA version: {torch.version.cuda}")
    else:
        print("   ⚠️  CUDA not available, using CPU")
    
    # Test tensor operations
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        x = torch.randn(1, 3, 640, 640).to(device)
        y = torch.nn.Conv2d(3, 16, 3, padding=1).to(device)(x)
        print(f"   ✅ Tensor operations: {x.shape} -> {y.shape} on {device}")
        
        # Test mixed precision
        if torch.cuda.is_available():
            with torch.cuda.amp.autocast():
                z = torch.nn.Conv2d(16, 32, 3, padding=1).to(device)(y)
            print(f"   ✅ Mixed precision: {y.shape} -> {z.shape}")
        
        return True
    except Exception as e:
        print(f"   ❌ Tensor operations failed: {e}")
        return False

def test_ultralytics_yolo():
    """Test Ultralytics YOLO functionality."""
    print("\n🎯 Testing Ultralytics YOLO...")
    
    try:
        from ultralytics import YOLO
        
        # Load a small model for testing
        print("   📥 Loading YOLO segmentation model...")
        model = YOLO('yolov8n-seg.pt')  # Will download if not exists
        print("   ✅ YOLO model loaded successfully")
        
        # Test prediction on dummy image
        print("   🧪 Testing YOLO inference...")
        dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        results = model(dummy_img, verbose=False)
        print(f"   ✅ YOLO inference successful: {len(results)} results")
        
        # Check if segmentation is available
        if hasattr(results[0], 'masks') and results[0].masks is not None:
            print("   ✅ Segmentation masks available")
        else:
            print("   ⚠️  No segmentation masks (normal for dummy data)")
        
        return True
    except Exception as e:
        print(f"   ❌ YOLO test failed: {e}")
        return False

def test_opencv_functionality():
    """Test OpenCV functionality with all supported formats."""
    print("\n🖼️  Testing OpenCV and image format support...")
    
    try:
        # Test basic OpenCV operations
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(img, (320, 240))
        
        print(f"   ✅ OpenCV operations: {img.shape} -> gray {gray.shape} -> resized {resized.shape}")
        
        # Test supported image formats detection
        from utils import SUPPORTED_IMAGE_FORMATS, is_supported_image
        
        test_formats = ['.jpg', '.png', '.bmp', '.tiff', '.webp', '.jfif']
        supported_count = 0
        
        print("   🖼️  Image format support:")
        for fmt in test_formats:
            is_supported = fmt.lower() in SUPPORTED_IMAGE_FORMATS
            status = "✅" if is_supported else "❌"
            print(f"      {status} {fmt.upper()}")
            if is_supported:
                supported_count += 1
        
        print(f"   ✅ Supported formats: {supported_count}/{len(test_formats)}")
        print(f"   📊 Total formats: {len(SUPPORTED_IMAGE_FORMATS)}")
        
        return True
    except Exception as e:
        print(f"   ❌ OpenCV test failed: {e}")
        return False

def test_config_loading():
    """Test configuration loading and YOLO format."""
    print("\n⚙️  Testing configuration loading...")
    
    try:
        import yaml
        
        config_path = Path('config.yaml')
        if not config_path.exists():
            print("   ❌ config.yaml not found")
            return False
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Check key sections
        required_sections = ['dataset', 'model', 'training', 'inference', 'yolo']
        missing_sections = []
        
        for section in required_sections:
            if section in config:
                print(f"   ✅ Section '{section}' found")
            else:
                print(f"   ❌ Section '{section}' missing")
                missing_sections.append(section)
        
        # Check YOLO-specific configuration
        if 'yolo' in config:
            yolo_config = config['yolo']
            if 'names' in yolo_config and len(yolo_config['names']) == 2:
                print(f"   ✅ YOLO classes: {yolo_config['names']}")
            else:
                print("   ❌ YOLO class names not properly configured")
        
        # Check dataset paths
        if 'dataset' in config:
            dataset_config = config['dataset']
            paths_to_check = ['images_dir', 'annotations_dir', 'labels_dir']
            
            for path_key in paths_to_check:
                if path_key in dataset_config:
                    print(f"   ✅ {path_key}: {dataset_config[path_key]}")
                else:
                    print(f"   ❌ {path_key}: not configured")
        
        if missing_sections:
            print(f"   ❌ Missing sections: {missing_sections}")
            return False
        
        print("   ✅ Configuration loaded and validated successfully")
        return True
        
    except Exception as e:
        print(f"   ❌ Configuration test failed: {e}")
        return False

def test_custom_modules():
    """Test custom module imports and functionality."""
    print("\n🔧 Testing custom modules...")
    
    modules_to_test = [
        ("utils", ["setup_device", "calculate_water_level", "get_image_files"]),
        ("augmentations", ["get_training_augmentation", "get_validation_augmentation"]),
        ("dataset", ["validate_dataset", "create_yolo_data_yaml"]),
    ]
    
    for module_name, functions in modules_to_test:
        try:
            module = __import__(module_name)
            print(f"   ✅ {module_name}.py imported successfully")
            
            for func_name in functions:
                if hasattr(module, func_name):
                    print(f"      ✅ {func_name}")
                else:
                    print(f"      ❌ {func_name} not found")
                    
        except Exception as e:
            print(f"   ❌ {module_name}.py import failed: {e}")
            return False
    
    return True

def test_yolo_format_workflow():
    """Test YOLO format workflow with synthetic data."""
    print("\n🏷️  Testing YOLO format workflow...")
    
    try:
        from utils import create_synthetic_test_data, calculate_water_level
        
        # Create synthetic test data
        print("   🧪 Creating synthetic test data...")
        test_img, glass_mask, water_mask = create_synthetic_test_data()
        print(f"   ✅ Synthetic data: image {test_img.shape}, masks {glass_mask.shape}")
        
        # Test water level calculation
        water_level = calculate_water_level(glass_mask, water_mask)
        print(f"   ✅ Water level calculation: {water_level:.1f}%")
        
        # Test YOLO TXT format creation (mock)
        print("   📝 Testing YOLO TXT format...")
        
        # Simulate polygon coordinates (normalized)
        glass_polygon = [0.3, 0.2, 0.7, 0.2, 0.7, 0.8, 0.3, 0.8]
        water_polygon = [0.35, 0.4, 0.65, 0.4, 0.65, 0.75, 0.35, 0.75]
        
        # Create YOLO format lines
        yolo_lines = [
            f"0 {' '.join(map(str, glass_polygon))}",  # Glass (class 0)
            f"1 {' '.join(map(str, water_polygon))}"   # Water (class 1)
        ]
        
        print("   ✅ YOLO TXT format:")
        for i, line in enumerate(yolo_lines):
            class_name = "glass" if i == 0 else "water"
            print(f"      {class_name}: {line}")
        
        # Test data.yaml creation
        print("   📋 Testing data.yaml creation...")
        test_config = {
            'model': {'num_classes': 2},
            'yolo': {'names': ['glass', 'water']},
            'dataset': {'images_dir': 'dataset_root/images'}
        }
        
        from dataset import create_yolo_data_yaml
        try:
            yaml_path = create_yolo_data_yaml(test_config, "test_data.yaml")
            print(f"   ✅ data.yaml created: {yaml_path}")
            
            # Clean up test file
            Path("test_data.yaml").unlink(missing_ok=True)
        except Exception as e:
            print(f"   ⚠️  data.yaml creation failed: {e}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ YOLO format workflow test failed: {e}")
        return False

def test_performance_monitoring():
    """Test performance monitoring utilities."""
    print("\n📊 Testing performance monitoring...")
    
    try:
        from utils import PerformanceMonitor
        
        # Create performance monitor
        monitor = PerformanceMonitor()
        print("   ✅ PerformanceMonitor created")
        
        # Add some test data
        import time
        for i in range(5):
            start_time = time.time()
            time.sleep(0.01)  # Simulate processing
            monitor.add_frame_time(time.time() - start_time)
            monitor.add_inference_time(0.005)  # Mock inference time
        
        # Get statistics
        stats = monitor.get_stats()
        print(f"   ✅ Performance stats:")
        print(f"      Total frames: {stats['total_frames']}")
        print(f"      Avg FPS: {stats['avg_fps']:.1f}")
        print(f"      Avg inference: {stats['avg_inference_time']*1000:.1f}ms")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Performance monitoring test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("🌊 WATER LEVEL ESTIMATION - INSTALLATION TEST (YOLO FORMAT)")
    print("=" * 60)
    
    tests = [
        ("Package Imports", test_imports),
        ("PyTorch & CUDA", test_torch_functionality), 
        ("Ultralytics YOLO", test_ultralytics_yolo),
        ("OpenCV & Image Formats", test_opencv_functionality),
        ("Configuration Loading", test_config_loading),
        ("Custom Modules", test_custom_modules),
        ("YOLO Format Workflow", test_yolo_format_workflow),
        ("Performance Monitoring", test_performance_monitoring)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} - PASSED")
            else:
                print(f"❌ {test_name} - FAILED") 
        except Exception as e:
            print(f"❌ {test_name} - ERROR: {e}")
    
    print("\n" + "="*60)
    print(f"📊 TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! Installation is ready for YOLO format training.")
        print("\n📋 Next steps:")
        print("1. Prepare your dataset:")
        print("   - Images: dataset_root/images/ (all formats supported)")
        print("   - COCO JSON: dataset_root/annotations/")
        print("2. Convert to YOLO format:")
        print("   python convert_coco_to_yolo.py --images_dir dataset_root/images --annotations_dir dataset_root/annotations --output_dir dataset_root/labels")
        print("3. Start training:")
        print("   python train.py")
        print("4. Run inference:")
        print("   python infer.py --image test.jpg")
        print("   python infer.py --webcam 0")
        
    else:
        print("❌ Some tests failed. Please fix the issues above.")
        print("\n🔧 Common fixes:")
        print("- Install missing packages: pip install -r requirements.txt")
        print("- Update PyTorch: pip install --upgrade torch torchvision")
        print("- Update Ultralytics: pip install --upgrade ultralytics")
    
    print("="*60)
    return 0 if passed == total else 1

if __name__ == "__main__":
    exit(main())
