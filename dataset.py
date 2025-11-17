"""
PyTorch Dataset and DataLoader for water level estimation training with YOLO format.
"""
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import albumentations as A
from augmentations import get_training_augmentation, get_validation_augmentation
import logging
import yaml

# Supported image formats
SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.jfif', '.ppm', '.pgm'}

class WaterLevelDataset(Dataset):
    """
    Dataset for water level segmentation training with YOLO format.
    """
    
    def __init__(self, 
                 images_dir: str,
                 labels_dir: str,
                 config: Dict,
                 mode: str = 'train',
                 augmentation: Optional[A.Compose] = None):
        """
        Initialize dataset.
        
        Args:
            images_dir: Directory containing images
            labels_dir: Directory containing YOLO TXT label files
            config: Configuration dictionary
            mode: 'train' or 'val'
            augmentation: Albumentations augmentation pipeline
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.config = config
        self.mode = mode
        self.augmentation = augmentation
        
        # Find all image files with supported formats
        self.image_files = self._get_image_files()
        
        # Filter files that have corresponding label files
        valid_files = []
        for img_path in self.image_files:
            label_path = self.labels_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                valid_files.append(img_path)
        
        self.image_files = valid_files
        
        if len(self.image_files) == 0:
            raise ValueError(f"No valid image-label pairs found in {images_dir} and {labels_dir}")
            
        # Setup augmentation if not provided
        if self.augmentation is None:
            if mode == 'train':
                self.augmentation = get_training_augmentation(config['augmentation'])
            else:
                self.augmentation = get_validation_augmentation(config['augmentation'])
        
        logging.info(f"Dataset initialized with {len(self.image_files)} samples for {mode}")
    
    def _get_image_files(self) -> List[Path]:
        """Get all supported image files from directory."""
        image_files = []
        for fmt in SUPPORTED_FORMATS:
            image_files.extend(list(self.images_dir.glob(f"*{fmt}")))
            image_files.extend(list(self.images_dir.glob(f"*{fmt.upper()}")))
        return sorted(image_files)
    
    def _parse_yolo_label(self, label_path: str, img_width: int, img_height: int) -> List[Dict]:
        """
        Parse YOLO format label file.
        
        Args:
            label_path: Path to YOLO TXT label file
            img_width: Image width
            img_height: Image height
            
        Returns:
            List of annotation dictionaries
        """
        annotations = []
        
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) < 7:  # class + at least 3 points (6 coordinates)
                    continue
                
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                
                # Convert normalized coordinates back to pixel coordinates
                polygon = []
                for i in range(0, len(coords), 2):
                    if i + 1 < len(coords):
                        x = coords[i] * img_width
                        y = coords[i + 1] * img_height
                        polygon.extend([x, y])
                
                annotations.append({
                    'class_id': class_id,
                    'polygon': polygon
                })
        
        except Exception as e:
            logging.warning(f"Error parsing label file {label_path}: {e}")
            return []
        
        return annotations
    
    def _create_segmentation_mask(self, annotations: List[Dict], img_height: int, img_width: int) -> np.ndarray:
        """
        Create segmentation mask from YOLO annotations.
        
        Args:
            annotations: List of annotation dictionaries
            img_height: Image height
            img_width: Image width
            
        Returns:
            Segmentation mask (H, W) with class IDs
        """
        mask = np.zeros((img_height, img_width), dtype=np.uint8)
        
        for ann in annotations:
            class_id = ann['class_id']
            polygon = ann['polygon']
            
            if len(polygon) >= 6:  # At least 3 points
                # Convert to integer points for cv2.fillPoly
                points = []
                for i in range(0, len(polygon), 2):
                    if i + 1 < len(polygon):
                        x = int(round(polygon[i]))
                        y = int(round(polygon[i + 1]))
                        # Clamp to image bounds
                        x = max(0, min(img_width - 1, x))
                        y = max(0, min(img_height - 1, y))
                        points.append([x, y])
                
                if len(points) >= 3:
                    # Fill polygon with class ID + 1 (since 0 is background)
                    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], class_id + 1)
        
        return mask
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str]]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing image and mask tensors
        """
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_height, original_width = image.shape[:2]
        
        # Load YOLO labels
        label_path = self.labels_dir / f"{img_path.stem}.txt"
        annotations = self._parse_yolo_label(str(label_path), original_width, original_height)
        
        # Create segmentation mask
        mask = self._create_segmentation_mask(annotations, original_height, original_width)
        
        # Apply augmentation
        if self.augmentation:
            augmented = self.augmentation(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # Convert to tensors
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3:
                image = torch.from_numpy(image).permute(2, 0, 1).float()
            else:
                image = torch.from_numpy(image).float()
        
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()
        
        return {
            'image': image,
            'mask': mask,
            'image_path': str(img_path),
            'annotations': annotations
        }

def create_yolo_dataloaders(config: Dict) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders for YOLO training.
    Note: For actual YOLO training, we'll use Ultralytics built-in dataloader.
    This is mainly for custom training or validation purposes.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Train and validation dataloaders
    """
    try:
        # Create datasets
        full_dataset = WaterLevelDataset(
            images_dir=config['dataset']['images_dir'],
            labels_dir=config['dataset']['labels_dir'],
            config=config,
            mode='train'
        )
        
        # Split dataset
        dataset_size = len(full_dataset)
        train_size = int(config['dataset']['train_split'] * dataset_size)
        val_size = dataset_size - train_size
        
        if val_size == 0:
            val_size = 1
            train_size = dataset_size - 1
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        # Create validation dataset with proper augmentation
        val_dataset_proper = WaterLevelDataset(
            images_dir=config['dataset']['images_dir'],
            labels_dir=config['dataset']['labels_dir'],
            config=config,
            mode='val'
        )
        
        # Use same indices as val_dataset for validation
        if hasattr(val_dataset, 'indices'):
            val_dataset_proper.image_files = [full_dataset.image_files[i] for i in val_dataset.indices]
        else:
            # If no validation split, use a subset
            val_size = min(len(full_dataset) // 5, 10)  # 20% or max 10 samples
            val_dataset_proper.image_files = full_dataset.image_files[:val_size]
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=True,
            num_workers=config['training']['num_workers'],
            pin_memory=torch.cuda.is_available(),
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset_proper,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=config['training']['num_workers'],
            pin_memory=torch.cuda.is_available()
        )
        
        logging.info(f"Created dataloaders: train={len(train_loader)}, val={len(val_loader)}")
        
        return train_loader, val_loader
        
    except Exception as e:
        logging.error(f"Error creating dataloaders: {e}")
        raise

def create_yolo_data_yaml(config: Dict, output_path: str = "data.yaml") -> str:
    """
    Create YOLO data.yaml file for training.
    
    Args:
        config: Configuration dictionary
        output_path: Output path for data.yaml
        
    Returns:
        Path to created data.yaml file
    """
    # Get absolute path to dataset root
    dataset_root = Path(config['dataset']['images_dir']).parent.absolute()
    
    data_config = {
        'path': str(dataset_root),
        'train': 'images',
        'val': 'images',  # YOLO will handle train/val split
        'nc': config['model']['num_classes'],
        'names': config['yolo']['names']
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    logging.info(f"Created YOLO data.yaml: {output_path}")
    return output_path

def validate_dataset(config: Dict) -> bool:
    """
    Validate that dataset structure is correct for YOLO training.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if dataset is valid
    """
    images_dir = Path(config['dataset']['images_dir'])
    labels_dir = Path(config['dataset']['labels_dir'])
    
    if not images_dir.exists():
        logging.error(f"Images directory not found: {images_dir}")
        return False
    
    if not labels_dir.exists():
        logging.error(f"Labels directory not found: {labels_dir}")
        return False
    
    # Check for images
    image_files = []
    for fmt in SUPPORTED_FORMATS:
        image_files.extend(list(images_dir.glob(f"*{fmt}")))
        image_files.extend(list(images_dir.glob(f"*{fmt.upper()}")))
    
    if not image_files:
        logging.error(f"No supported image files found in {images_dir}")
        return False
    
    # Check for corresponding labels
    label_files = list(labels_dir.glob("*.txt"))
    if not label_files:
        logging.error(f"No TXT label files found in {labels_dir}")
        return False
    
    # Check correspondence
    valid_pairs = 0
    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            valid_pairs += 1
    
    if valid_pairs == 0:
        logging.error("No matching image-label pairs found")
        return False
    
    logging.info(f"Dataset validation passed: {len(image_files)} images, {len(label_files)} labels, {valid_pairs} valid pairs")
    return True

def visualize_dataset_sample(dataset: WaterLevelDataset, idx: int = 0) -> None:
    """
    Visualize a dataset sample for debugging.
    
    Args:
        dataset: Dataset instance
        idx: Sample index to visualize
    """
    try:
        import matplotlib.pyplot as plt
        
        sample = dataset[idx]
        image = sample['image']
        mask = sample['mask']
        
        # Convert tensors to numpy for visualization
        if isinstance(image, torch.Tensor):
            if image.shape[0] == 3:  # CHW format
                image = image.permute(1, 2, 0).numpy()
            # Denormalize if normalized
            if image.max() <= 1.1:  # Check if normalized
                image = (image * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
                image = np.clip(image, 0, 1)
        
        if isinstance(mask, torch.Tensor):
            mask = mask.numpy()
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].imshow(image)
        axes[0].set_title("Image")
        axes[0].axis('off')
        
        axes[1].imshow(mask, cmap='viridis', vmin=0, vmax=2)
        axes[1].set_title("Mask (0=bg, 1=glass, 2=water)")
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        logging.warning("Matplotlib not available for visualization")
    except Exception as e:
        logging.error(f"Error in visualization: {e}")

def get_class_weights(dataset: WaterLevelDataset) -> torch.Tensor:
    """
    Calculate class weights for balanced training.
    
    Args:
        dataset: Dataset instance
        
    Returns:
        Class weights tensor
    """
    class_counts = np.zeros(3)  # background, glass, water
    
    logging.info("Calculating class weights...")
    for i in range(min(len(dataset), 100)):  # Sample up to 100 images
        try:
            sample = dataset[i]
            mask = sample['mask']
            if isinstance(mask, torch.Tensor):
                mask = mask.numpy()
            
            unique, counts = np.unique(mask, return_counts=True)
            for class_id, count in zip(unique, counts):
                if class_id < 3:
                    class_counts[class_id] += count
        except Exception as e:
            logging.warning(f"Error processing sample {i} for class weights: {e}")
            continue
    
    # Calculate weights (inverse frequency)
    total_pixels = np.sum(class_counts)
    if total_pixels == 0:
        return torch.FloatTensor([1.0, 1.0, 1.0])
        
    class_weights = total_pixels / (3 * class_counts + 1e-8)  # Add small epsilon
    
    # Normalize weights
    class_weights = class_weights / np.sum(class_weights) * 3
    
    logging.info(f"Class weights: {class_weights}")
    
    return torch.FloatTensor(class_weights)

# Test the dataset
if __name__ == "__main__":
    import sys
    
    # Load config
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        # Validate dataset structure
        if not validate_dataset(config):
            print("❌ Dataset validation failed")
            sys.exit(1)
        
        # Test dataset creation
        print("🧪 Testing dataset creation...")
        train_loader, val_loader = create_yolo_dataloaders(config)
        print(f"✅ Successfully created dataloaders")
        print(f"📊 Train batches: {len(train_loader)}")
        print(f"📊 Val batches: {len(val_loader)}")
        
        # Test a batch
        print("🔍 Testing batch loading...")
        for batch in train_loader:
            print(f"✅ Batch image shape: {batch['image'].shape}")
            print(f"✅ Batch mask shape: {batch['mask'].shape}")
            break
        
        # Create YOLO data.yaml
        data_yaml_path = create_yolo_data_yaml(config)
        print(f"✅ Created YOLO data.yaml: {data_yaml_path}")
        
    except Exception as e:
        print(f"❌ Error testing dataset: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("🎉 All dataset tests passed!")
