"""
Data augmentation utilities for water level estimation training with YOLO format.
"""
import albumentations as A
import cv2
import numpy as np
from typing import Dict, Tuple, List

def get_training_augmentation(config: Dict) -> A.Compose:
    """
    Get training augmentation pipeline optimized for YOLO segmentation.
    
    Args:
        config: Configuration dictionary with augmentation parameters
        
    Returns:
        Albumentations composition
    """
    input_size = config.get('input_size', 640)
    
    if not config.get('use_augmentation', False):
        return A.Compose([
            A.Resize(input_size, input_size, always_apply=True),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], always_apply=True)
        ], additional_targets={'mask': 'mask'})
    
    augmentations = [
        # Geometric transformations (safe for segmentation)
        A.HorizontalFlip(p=config.get('horizontal_flip', 0.5)),
        
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=config.get('rotation', 10),
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            mask_value=0,
            p=0.5
        ),
        
        # Safe perspective transform for containers
        A.Perspective(
            scale=(0.05, 0.1),
            keep_size=True,
            pad_mode=cv2.BORDER_CONSTANT,
            pad_val=0,
            mask_pad_val=0,
            p=0.3
        ),
        
        # Color transformations (don't affect masks)
        A.RandomBrightnessContrast(
            brightness_limit=config.get('brightness', 0.2),
            contrast_limit=config.get('contrast', 0.2),
            p=0.6
        ),
        
        A.HueSaturationValue(
            hue_shift_limit=15,
            sat_shift_limit=20,
            val_shift_limit=15,
            p=0.4
        ),
        
        # Noise and blur for robustness
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
            A.MotionBlur(blur_limit=5, p=1.0),
        ], p=0.3),
        
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
        ], p=0.3),
        
        # Advanced augmentations for glass/water detection
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
        
        # Cutout/dropout to make model robust to occlusions
        A.CoarseDropout(
            max_holes=3,
            max_height=32,
            max_width=32,
            min_holes=1,
            min_height=8,
            min_width=8,
            fill_value=0,
            mask_fill_value=0,
            p=0.2
        ),
        
        # Always apply resize and normalization at the end
        A.Resize(input_size, input_size, always_apply=True),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], always_apply=True)
    ]
    
    return A.Compose(augmentations, additional_targets={'mask': 'mask'})

def get_validation_augmentation(config: Dict) -> A.Compose:
    """
    Get validation augmentation pipeline (only resize and normalize).
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Albumentations composition for validation
    """
    input_size = config.get('input_size', 640)
    
    return A.Compose([
        A.Resize(input_size, input_size, always_apply=True),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], always_apply=True)
    ], additional_targets={'mask': 'mask'})

def get_inference_augmentation(input_size: int = 640) -> A.Compose:
    """
    Get inference augmentation pipeline.
    
    Args:
        input_size: Target input size
        
    Returns:
        Albumentations composition for inference
    """
    return A.Compose([
        A.Resize(input_size, input_size, always_apply=True),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], always_apply=True)
    ])

def apply_augmentation(image: np.ndarray, 
                      mask: np.ndarray, 
                      augmentation: A.Compose) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply augmentation to image and mask.
    
    Args:
        image: Input image (H, W, 3)
        mask: Input mask (H, W)
        augmentation: Albumentations composition
        
    Returns:
        Augmented image and mask
    """
    try:
        augmented = augmentation(image=image, mask=mask)
        return augmented['image'], augmented['mask']
    except Exception as e:
        print(f"Augmentation failed: {e}")
        # Return original if augmentation fails
        return image, mask

def apply_inference_augmentation(image: np.ndarray, 
                               augmentation: A.Compose) -> np.ndarray:
    """
    Apply inference augmentation to image only.
    
    Args:
        image: Input image (H, W, 3)
        augmentation: Albumentations composition
        
    Returns:
        Augmented image
    """
    try:
        augmented = augmentation(image=image)
        return augmented['image']
    except Exception as e:
        print(f"Inference augmentation failed: {e}")
        return image

def create_mosaic_augmentation(images: List[np.ndarray], 
                             masks: List[np.ndarray],
                             output_size: int = 640) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create mosaic augmentation by combining 4 images.
    
    Args:
        images: List of 4 images
        masks: List of 4 masks
        output_size: Size of output mosaic
        
    Returns:
        Mosaic image and mask
    """
    if len(images) != 4 or len(masks) != 4:
        raise ValueError("Mosaic augmentation requires exactly 4 images and masks")
    
    half_size = output_size // 2
    mosaic_image = np.zeros((output_size, output_size, 3), dtype=np.uint8)
    mosaic_mask = np.zeros((output_size, output_size), dtype=np.uint8)
    
    positions = [
        (0, 0, half_size, half_size),           # Top-left
        (half_size, 0, output_size, half_size), # Top-right
        (0, half_size, half_size, output_size), # Bottom-left
        (half_size, half_size, output_size, output_size) # Bottom-right
    ]
    
    for i, (img, mask) in enumerate(zip(images, masks)):
        # Resize image and mask to half size
        resized_img = cv2.resize(img, (half_size, half_size))
        resized_mask = cv2.resize(mask, (half_size, half_size), interpolation=cv2.INTER_NEAREST)
        
        x1, y1, x2, y2 = positions[i]
        mosaic_image[y1:y2, x1:x2] = resized_img
        mosaic_mask[y1:y2, x1:x2] = resized_mask
    
    return mosaic_image, mosaic_mask

def create_mixup_augmentation(image1: np.ndarray, mask1: np.ndarray,
                            image2: np.ndarray, mask2: np.ndarray,
                            alpha: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create MixUp augmentation by blending two images.
    
    Args:
        image1: First image
        mask1: First mask
        image2: Second image  
        mask2: Second mask
        alpha: Blending factor
        
    Returns:
        Blended image and mask
    """
    # Ensure images are same size
    h1, w1 = image1.shape[:2]
    image2 = cv2.resize(image2, (w1, h1))
    mask2 = cv2.resize(mask2, (w1, h1), interpolation=cv2.INTER_NEAREST)
    
    # Blend images
    blended_image = (alpha * image1 + (1 - alpha) * image2).astype(np.uint8)
    
    # For masks, use the mask from the dominant image
    blended_mask = mask1 if alpha > 0.5 else mask2
    
    return blended_image, blended_mask

def visualize_augmentation(image: np.ndarray, 
                         mask: np.ndarray,
                         augmentation: A.Compose,
                         num_samples: int = 4,
                         save_path: str = None) -> None:
    """
    Visualize augmentation effects.
    
    Args:
        image: Original image
        mask: Original mask
        augmentation: Augmentation pipeline
        num_samples: Number of augmented samples to generate
        save_path: Path to save visualization
    """
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, num_samples + 1, figsize=(15, 6))
        
        # Original
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image, cmap='gray' if len(image.shape) == 2 else None)
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis('off')
        
        axes[1, 0].imshow(mask, cmap='viridis', vmin=0, vmax=np.max(mask))
        axes[1, 0].set_title("Original Mask")
        axes[1, 0].axis('off')
        
        # Augmented samples
        for i in range(num_samples):
            aug_img, aug_mask = apply_augmentation(image.copy(), mask.copy(), augmentation)
            
            # Handle normalized images
            if aug_img.max() <= 1.1:  # Likely normalized
                # Denormalize for display
                aug_img = aug_img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                aug_img = np.clip(aug_img, 0, 1)
                
            if len(aug_img.shape) == 3 and aug_img.shape[0] == 3:  # CHW format
                aug_img = aug_img.transpose(1, 2, 0)
            
            axes[0, i+1].imshow(aug_img)
            axes[0, i+1].set_title(f"Augmented {i+1}")
            axes[0, i+1].axis('off')
            
            axes[1, i+1].imshow(aug_mask, cmap='viridis', vmin=0, vmax=np.max(aug_mask))
            axes[1, i+1].set_title(f"Augmented Mask {i+1}")
            axes[1, i+1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()
            
        plt.close()
        
    except ImportError:
        print("Matplotlib not available for visualization")
    except Exception as e:
        print(f"Error in visualization: {e}")

def test_augmentations():
    """Test augmentation pipeline with synthetic data."""
    print("🧪 Testing augmentation pipeline...")
    
    # Create synthetic test data
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(mask, (200, 150), (450, 350), 1, -1)  # Glass
    cv2.rectangle(mask, (220, 200), (430, 330), 2, -1)  # Water
    
    # Test configuration
    config = {
        'input_size': 640,
        'use_augmentation': True,
        'horizontal_flip': 0.5,
        'brightness': 0.2,
        'contrast': 0.2,
        'rotation': 10
    }
    
    # Test training augmentation
    train_aug = get_training_augmentation(config)
    aug_img, aug_mask = apply_augmentation(image, mask, train_aug)
    print(f"✅ Training augmentation: {image.shape} -> {aug_img.shape}")
    
    # Test validation augmentation
    val_aug = get_validation_augmentation(config)
    val_img, val_mask = apply_augmentation(image, mask, val_aug)
    print(f"✅ Validation augmentation: {image.shape} -> {val_img.shape}")
    
    # Test inference augmentation
    inf_aug = get_inference_augmentation(640)
    inf_img = apply_inference_augmentation(image, inf_aug)
    print(f"✅ Inference augmentation: {image.shape} -> {inf_img.shape}")
    
    return True

if __name__ == "__main__":
    print("🔧 Testing augmentation utilities...")
    
    try:
        test_augmentations()
        print("🎉 All augmentation tests passed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
