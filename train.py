"""
Training script for YOLOv9e-based water level estimation with YOLO format.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import yaml
import argparse
from pathlib import Path
import logging
from tqdm import tqdm
import numpy as np
from ultralytics import YOLO
from dataset import create_yolo_dataloaders, validate_dataset, create_yolo_data_yaml
from utils import setup_device, create_dirs, set_seed, setup_logging, get_image_files
import matplotlib.pyplot as plt
from typing import Dict, Tuple
import time
import os

class WaterLevelYOLOTrainer:
    """
    Trainer for YOLO segmentation model adapted for water level estimation.
    Uses Ultralytics YOLO with proper YOLO format dataset.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = setup_device()
        self.logger = setup_logging(f"{config['paths']['logs_dir']}/training.log")
        
        # Validate dataset before training
        if not validate_dataset(config):
            raise ValueError("Dataset validation failed. Please check your dataset structure.")
        
        # Create YOLO data.yaml file
        self.data_yaml_path = create_yolo_data_yaml(config, "data.yaml")
        
        # Initialize YOLO model
        self.model = YOLO(config['model']['model_name'])
        
        self.logger.info(f"Initialized YOLO segmentation model: {config['model']['model_name']}")
        self.logger.info(f"Dataset configuration: {self.data_yaml_path}")
    
    def prepare_dataset_structure(self) -> bool:
        """
        Ensure dataset structure is correct for YOLO training.
        YOLO expects: dataset_root/images/ and dataset_root/labels/
        """
        try:
            images_dir = Path(self.config['dataset']['images_dir'])
            labels_dir = Path(self.config['dataset']['labels_dir'])
            
            # Check if images and labels directories exist
            if not images_dir.exists():
                self.logger.error(f"Images directory not found: {images_dir}")
                return False
            
            if not labels_dir.exists():
                self.logger.error(f"Labels directory not found: {labels_dir}")
                return False
            
            # Get image files
            image_files = get_image_files(str(images_dir))
            if not image_files:
                self.logger.error("No supported image files found")
                return False
            
            # Check label files
            label_files = list(labels_dir.glob("*.txt"))
            if not label_files:
                self.logger.error("No TXT label files found")
                return False
            
            # Count matching pairs
            matching_pairs = 0
            for img_path in image_files:
                label_path = labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    matching_pairs += 1
            
            self.logger.info(f"Dataset structure validated:")
            self.logger.info(f"  Images: {len(image_files)}")
            self.logger.info(f"  Labels: {len(label_files)}")
            self.logger.info(f"  Matching pairs: {matching_pairs}")
            
            if matching_pairs == 0:
                self.logger.error("No matching image-label pairs found")
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error preparing dataset structure: {e}")
            return False
    
    def train(self) -> Dict:
        """
        Train the YOLO model.
        
        Returns:
            Training results dictionary
        """
        if not self.prepare_dataset_structure():
            raise RuntimeError("Dataset preparation failed")
        
        self.logger.info("Starting YOLO training...")
        start_time = time.time()
        
        try:
            # Configure training parameters
            train_args = {
                'data': self.data_yaml_path,
                'epochs': self.config['training']['epochs'],
                'imgsz': self.config['model']['input_size'],
                'batch': self.config['training']['batch_size'],
                'lr0': self.config['training']['learning_rate'],
                'weight_decay': self.config['training']['weight_decay'],
                'patience': self.config['training']['patience'],
                'device': self.device.type if hasattr(self.device, 'type') else str(self.device),
                'amp': self.config['training']['mixed_precision'],
                'project': self.config['paths']['weights_dir'],
                'name': 'water_level_model',
                'save_period': 10,
                'val': True,
                'plots': True,
                'verbose': True,
                'seed': 42,
                'deterministic': True,
                'workers': self.config['training']['num_workers'],
                'rect': False,  # Rectangular training
                'cos_lr': True,  # Cosine learning rate scheduler
                'close_mosaic': 10,  # Close mosaic augmentation in last N epochs
                'resume': False,  # Resume from last checkpoint
                'overlap_mask': True,  # Use overlapping masks for segmentation
                'mask_ratio': 4,  # Mask downsample ratio
            }
            
            self.logger.info("Training arguments:")
            for key, value in train_args.items():
                self.logger.info(f"  {key}: {value}")
            
            # Train the model
            results = self.model.train(**train_args)
            
            # Log training completion
            training_time = time.time() - start_time
            self.logger.info(f"Training completed in {training_time:.2f} seconds")
            
            # Save final model
            final_model_path = Path(self.config['paths']['weights_dir']) / 'water_level_model' / 'weights' / 'best.pt'
            if final_model_path.exists():
                # Copy best model to main weights directory
                import shutil
                best_model_dest = Path(self.config['paths']['weights_dir']) / 'best.pt'
                shutil.copy2(final_model_path, best_model_dest)
                self.logger.info(f"Best model saved to: {best_model_dest}")
            
            return {
                'success': True,
                'training_time': training_time,
                'model_path': str(final_model_path) if final_model_path.exists() else None,
                'results': results
            }
            
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': str(e),
                'training_time': time.time() - start_time
            }
    
    def validate_model(self, model_path: str = None) -> Dict:
        """
        Validate trained model.
        
        Args:
            model_path: Path to model weights
            
        Returns:
            Validation results
        """
        try:
            if model_path:
                model = YOLO(model_path)
            else:
                model = self.model
            
            # Run validation
            val_results = model.val(
                data=self.data_yaml_path,
                imgsz=self.config['model']['input_size'],
                batch=self.config['training']['batch_size'],
                device=self.device.type if hasattr(self.device, 'type') else str(self.device),
                plots=True,
                save_json=True,
                split='val'
            )
            
            return {
                'success': True,
                'results': val_results
            }
            
        except Exception as e:
            self.logger.error(f"Validation failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def export_model(self, model_path: str, formats: list = ['onnx']) -> Dict:
        """
        Export model to different formats.
        
        Args:
            model_path: Path to trained model
            formats: List of export formats
            
        Returns:
            Export results
        """
        try:
            model = YOLO(model_path)
            exported_paths = {}
            
            for fmt in formats:
                self.logger.info(f"Exporting to {fmt.upper()}...")
                export_path = model.export(format=fmt)
                exported_paths[fmt] = export_path
                self.logger.info(f"Exported {fmt.upper()} model: {export_path}")
            
            return {
                'success': True,
                'exported_paths': exported_paths
            }
            
        except Exception as e:
            self.logger.error(f"Export failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }

def check_system_requirements() -> bool:
    """Check if system meets training requirements."""
    print("🔍 Checking system requirements...")
    
    # Check Python version
    import sys
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Check PyTorch
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"✅ CUDA {torch.version.cuda} available")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                memory_gb = props.total_memory / 1024**3
                print(f"   GPU {i}: {props.name} ({memory_gb:.1f} GB)")
        else:
            print("⚠️  CUDA not available, training will use CPU")
            
    except ImportError:
        print("❌ PyTorch not installed")
        return False
    
    # Check Ultralytics
    try:
        from ultralytics import YOLO
        print("✅ Ultralytics YOLO available")
    except ImportError:
        print("❌ Ultralytics not installed")
        return False
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Train water level estimation model with YOLO format")
    parser.add_argument("--config", default="F:\\Yolov9Seg\\water-level-estimation\\config.yaml", help="Config file path")
    parser.add_argument("--validate-only", action="store_true", help="Only run validation on existing model")
    parser.add_argument("--export", nargs="+", choices=["onnx", "torchscript", "coreml", "tflite"], 
                       help="Export model formats")
    parser.add_argument("--model-path", help="Path to existing model for validation/export")
    parser.add_argument("--dry-run", action="store_true", help="Perform dry run without actual training")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🌊 WATER LEVEL ESTIMATION - YOLO TRAINING")
    print("=" * 60)
    
    # Check system requirements
    if not check_system_requirements():
        print("❌ System requirements not met")
        return 1
    
    # Load configuration
    if not Path(args.config).exists():
        print(f"❌ Config file not found: {args.config}")
        return 1
    
    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"❌ Error loading config: {e}")
        return 1
    
    # Setup
    set_seed(42)
    create_dirs([
        config['paths']['weights_dir'], 
        config['paths']['logs_dir'],
        config['paths']['outputs_dir']
    ])
    
    # Initialize trainer
    try:
        trainer = WaterLevelYOLOTrainer(config)
    except Exception as e:
        print(f"❌ Trainer initialization failed: {e}")
        return 1
    
    # Perform requested action
    if args.validate_only:
        print("📊 Running validation only...")
        model_path = args.model_path or Path(config['paths']['weights_dir']) / 'best.pt'
        
        if not Path(model_path).exists():
            print(f"❌ Model not found: {model_path}")
            return 1
        
        results = trainer.validate_model(model_path)
        if results['success']:
            print("✅ Validation completed successfully")
        else:
            print(f"❌ Validation failed: {results['error']}")
            return 1
    
    elif args.export:
        print(f"📦 Exporting model to: {', '.join(args.export)}")
        model_path = args.model_path or Path(config['paths']['weights_dir']) / 'best.pt'
        
        if not Path(model_path).exists():
            print(f"❌ Model not found: {model_path}")
            return 1
        
        results = trainer.export_model(model_path, args.export)
        if results['success']:
            print("✅ Export completed successfully")
            for fmt, path in results['exported_paths'].items():
                print(f"   {fmt.upper()}: {path}")
        else:
            print(f"❌ Export failed: {results['error']}")
            return 1
    
    elif args.dry_run:
        print("🧪 Performing dry run...")
        print("✅ Configuration loaded successfully")
        print("✅ Dataset structure validated")
        print("✅ Trainer initialized successfully")
        print("ℹ️  Use --help to see training options")
    
    else:
        print("🚀 Starting training...")
        results = trainer.train()
        
        if results['success']:
            print("\n" + "=" * 60)
            print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
            print("=" * 60)
            print(f"⏱️  Training time: {results['training_time']:.2f} seconds")
            if results['model_path']:
                print(f"💾 Model saved: {results['model_path']}")
            
            # Run validation on trained model
            print("\n📊 Running final validation...")
            val_results = trainer.validate_model()
            if val_results['success']:
                print("✅ Final validation completed")
            
            print("\n📋 Next steps:")
            print("1. Test your model: python infer.py --image test.jpg")
            print("2. Run on webcam: python infer.py --webcam 0")
            print("3. Process video: python infer.py --video test.mp4")
            
        else:
            print("\n" + "=" * 60)
            print("❌ TRAINING FAILED")
            print("=" * 60)
            print(f"Error: {results['error']}")
            print(f"Training time: {results['training_time']:.2f} seconds")
            
            print("\n🔧 Troubleshooting:")
            print("1. Check dataset structure and annotations")
            print("2. Verify config.yaml settings")
            print("3. Ensure sufficient disk space and memory")
            print("4. Check logs for detailed error messages")
            
            return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
