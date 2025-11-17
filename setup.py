#!/usr/bin/env python3
"""
Setup script for Water Level Estimation repository with YOLO format support.
"""
import os
import sys
import subprocess
import argparse
from pathlib import Path

def run_command(cmd, description=""):
    """Run a command and handle errors."""
    print(f"{'🔧 ' + description if description else '🔧'} Running: {cmd}")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        if result.stdout:
            print(f"   Output: {result.stdout.strip()}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: {e}")
        if e.stdout:
            print(f"   Stdout: {e.stdout}")
        if e.stderr:
            print(f"   Stderr: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        return False
    
    print("✅ Python version is compatible")
    return True

def install_dependencies():
    """Install Python dependencies."""
    print("📦 Installing Python dependencies...")
    
    if not run_command("pip install --upgrade pip", "Upgrading pip"):
        return False
    
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        return False
    
    print("✅ Dependencies installed successfully")
    return True

def verify_installation():
    """Verify that key packages are installed correctly."""
    print("🔍 Verifying installation...")
    
    packages = [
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
    for package, name in packages:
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
        print(f"❌ Failed to import: {', '.join(failed)}")
        return False
    
    print("✅ All packages verified successfully")
    return True

def create_directories():
    """Create necessary directories with proper structure."""
    print("📁 Creating directory structure...")
    
    dirs = [
        "weights",
        "outputs", 
        "logs",
        "dataset_root/images",
        "dataset_root/annotations",  # COCO JSON files
        "dataset_root/labels"        # YOLO TXT files
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"   ✅ {dir_path}")
    
    print("✅ Directory structure created for YOLO format")
    return True

def download_sample_model():
    """Download a sample YOLO segmentation model for testing."""
    print("⬇️ Downloading sample YOLO segmentation model...")
    
    try:
        from ultralytics import YOLO
        # Download YOLOv8 nano segmentation model
        model = YOLO('yolov8n-seg.pt')
        print("   ✅ YOLOv8 nano segmentation model downloaded")
        
        # Test basic functionality
        print("   🧪 Testing model functionality...")
        import numpy as np
        test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        results = model(test_img, verbose=False)
        print("   ✅ Model test successful")
        
        return True
    except Exception as e:
        print(f"   ⚠️ Could not download/test model: {e}")
        return False

def test_yolo_format_support():
    """Test YOLO format support and utilities."""
    print("🏷️ Testing YOLO format support...")
    
    try:
        # Test image format support
        from utils import SUPPORTED_IMAGE_FORMATS, is_supported_image
        print(f"   ✅ Supported image formats: {len(SUPPORTED_IMAGE_FORMATS)}")
        
        # Test some common formats
        test_formats = ['.jpg', '.png', '.bmp', '.tiff', '.webp']
        for fmt in test_formats:
            if is_supported_image(f"test{fmt}"):
                print(f"      ✅ {fmt.upper()}")
            else:
                print(f"      ❌ {fmt.upper()}")
        
        # Test YOLO conversion utilities
        from dataset import create_yolo_data_yaml
        print("   ✅ YOLO data.yaml creation utility available")
        
        return True
    except Exception as e:
        print(f"   ❌ YOLO format test failed: {e}")
        return False

def run_installation_tests():
    """Run comprehensive installation tests."""
    print("🧪 Running installation tests...")
    
    if not run_command("python test_installation.py", "Running comprehensive tests"):
        return False
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Setup Water Level Estimation environment with YOLO format")
    parser.add_argument("--skip-deps", action="store_true", help="Skip dependency installation")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running tests")
    parser.add_argument("--skip-model", action="store_true", help="Skip model download")
    parser.add_argument("--quick", action="store_true", help="Quick setup (skip tests and model download)")
    
    args = parser.parse_args()
    
    if args.quick:
        args.skip_tests = True
        args.skip_model = True
    
    print("=" * 70)
    print("🌊 WATER LEVEL ESTIMATION - YOLO FORMAT SETUP")
    print("=" * 70)
    
    # Check Python version
    if not check_python_version():
        return 1
    
    # Create directories
    if not create_directories():
        return 1
    
    # Install dependencies
    if not args.skip_deps:
        if not install_dependencies():
            print("❌ Dependency installation failed")
            return 1
    else:
        print("⏭️ Skipping dependency installation")
    
    # Verify installation
    if not verify_installation():
        print("❌ Installation verification failed")
        return 1
    
    # Test YOLO format support
    if not test_yolo_format_support():
        print("❌ YOLO format support test failed")
        return 1
    
    # Download sample model
    if not args.skip_model:
        download_sample_model()
    else:
        print("⏭️ Skipping model download")
    
    # Run tests
    if not args.skip_tests:
        if not run_installation_tests():
            print("❌ Installation tests failed")
            return 1
    else:
        print("⏭️ Skipping installation tests")
    
    print("\n" + "=" * 70)
    print("🎉 SETUP COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\n🌊 YOLO Format Water Level Estimation System Ready!")
    print("\n📋 Next steps:")
    print("1. 📁 Prepare your dataset:")
    print("   - Images (all formats): dataset_root/images/")
    print("   - COCO annotations: dataset_root/annotations/")
    print("\n2. 🏷️ Convert to YOLO format:")
    print("   python convert_coco_to_yolo.py \\")
    print("     --images_dir dataset_root/images \\")
    print("     --annotations_dir dataset_root/annotations \\")
    print("     --output_dir dataset_root/labels")
    print("\n3. 🎯 Train your model:")
    print("   python train.py")
    print("\n4. 🔍 Test inference:")
    print("   python infer.py --image test.jpg")
    print("   python infer.py --webcam 0")
    print("\n📚 For detailed documentation, see README.md")
    print("\n🖼️ Supported image formats:")
    print("   .jpg .jpeg .png .bmp .tiff .tif .webp .jfif .ppm .pgm")
    
    return 0

if __name__ == "__main__":
    exit(main())
