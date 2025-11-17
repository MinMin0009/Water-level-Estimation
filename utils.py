"""
Utility functions for water level estimation using YOLOv9e segmentation.
"""
import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import Tuple, List, Dict, Optional, Union
import logging
import random
from pathlib import Path

# Supported image formats
SUPPORTED_IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.jfif', '.ppm', '.pgm'}

def set_seed(seed: int = 42) -> None:
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def setup_device() -> torch.device:
    """Setup and return the appropriate device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🔥 Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   Available Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        device = torch.device("cpu")
        print("💻 Using CPU")
    return device

def create_dirs(paths: List[str]) -> None:
    """Create directories if they don't exist."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)

def get_image_files(directory: str) -> List[Path]:
    """
    Get all supported image files from directory.
    
    Args:
        directory: Directory to search for images
        
    Returns:
        List of image file paths
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        return []
    
    image_files = []
    for fmt in SUPPORTED_IMAGE_FORMATS:
        image_files.extend(list(dir_path.glob(f"*{fmt}")))
        image_files.extend(list(dir_path.glob(f"*{fmt.upper()}")))
    
    return sorted(image_files)

def is_supported_image(file_path: Union[str, Path]) -> bool:
    """
    Check if file is a supported image format.
    
    Args:
        file_path: Path to file
        
    Returns:
        True if supported image format
    """
    return Path(file_path).suffix.lower() in SUPPORTED_IMAGE_FORMATS

def load_image_safe(image_path: Union[str, Path]) -> Optional[np.ndarray]:
    """
    Safely load an image file with error handling.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Loaded image array or None if failed
    """
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            logging.warning(f"OpenCV could not load image: {image_path}")
            return None
        return image
    except Exception as e:
        logging.error(f"Error loading image {image_path}: {e}")
        return None
'''
def calculate_water_level(glass_mask: np.ndarray, water_mask: np.ndarray) -> float:
    """
    Calculate water level percentage from glass and water masks.
    
    Args:
        glass_mask: Binary mask of glass container
        water_mask: Binary mask of water inside container
        
    Returns:
        Water level percentage (0-100)
    """
    # Ensure masks are binary
    glass_mask = (glass_mask > 0).astype(np.uint8)
    water_mask = (water_mask > 0).astype(np.uint8)
    
    glass_area = np.sum(glass_mask)
    if glass_area == 0:
        return 0.0
    
    # Find intersection of water and glass
    water_in_glass = np.logical_and(glass_mask, water_mask)
    water_area = np.sum(water_in_glass)
    
    water_level_percent = (water_area / glass_area) * 100
    return min(100.0, max(0.0, water_level_percent))
'''

def calculate_water_level(glass_mask: np.ndarray, water_mask: np.ndarray) -> float:
    """
    Calculate water level - now treating glass_mask as empty space and water_mask as actual container
    """
    # If glass_mask is actually the empty space, we need to invert the logic
    total_container_area = np.sum(water_mask > 0)  # water_mask is actually the full container
    if total_container_area == 0:
        return 0.0
    
    empty_area = np.sum(glass_mask > 0)  # glass_mask is actually the empty space
    water_area = total_container_area - empty_area
    
    water_level_percent = (water_area / total_container_area) * 100
    return min(100.0, max(0.0, water_level_percent))

def calculate_water_level_advanced(glass_mask: np.ndarray, water_mask: np.ndarray) -> Dict[str, float]:
    """
    Calculate advanced water level metrics.
    
    Args:
        glass_mask: Binary mask of glass container  
        water_mask: Binary mask of water inside container
        
    Returns:
        Dictionary with various water level metrics
    """
    glass_mask = (glass_mask > 0).astype(np.uint8)
    water_mask = (water_mask > 0).astype(np.uint8)
    
    glass_area = np.sum(glass_mask)
    total_water_area = np.sum(water_mask)
    
    if glass_area == 0:
        return {
            'water_level_percent': 0.0,
            'water_coverage_percent': 0.0,
            'fill_ratio': 0.0,
            'glass_area': 0,
            'water_area': 0,
            'water_in_glass_area': 0
        }
    
    # Water inside glass
    water_in_glass = np.logical_and(glass_mask, water_mask)
    water_in_glass_area = np.sum(water_in_glass)
    
    # Calculate metrics
    water_level_percent = (water_in_glass_area / glass_area) * 100
    water_coverage_percent = (water_in_glass_area / total_water_area * 100) if total_water_area > 0 else 0
    fill_ratio = water_in_glass_area / glass_area
    
    return {
        'water_level_percent': min(100.0, max(0.0, water_level_percent)),
        'water_coverage_percent': min(100.0, max(0.0, water_coverage_percent)),
        'fill_ratio': min(1.0, max(0.0, fill_ratio)),
        'glass_area': int(glass_area),
        'water_area': int(total_water_area),
        'water_in_glass_area': int(water_in_glass_area)
    }

def draw_water_level_visualization(image: np.ndarray, 
                                 glass_mask: np.ndarray,
                                 water_mask: np.ndarray,
                                 water_level: float,
                                 alpha: float = 0.6,
                                 show_metrics: bool = True) -> np.ndarray:
    """
    Draw water level visualization on image.
    
    Args:
        image: Original image (H, W, 3)
        glass_mask: Glass container mask
        water_mask: Water mask
        water_level: Water level percentage
        alpha: Transparency for overlay
        show_metrics: Whether to show detailed metrics
        
    Returns:
        Visualized image
    """
    if image is None or len(image.shape) != 3:
        logging.error("Invalid input image for visualization")
        return image if image is not None else np.zeros((480, 640, 3), dtype=np.uint8)
    
    vis_image = image.copy()
    h, w = vis_image.shape[:2]
    
    # Ensure masks are binary and same size as image
    glass_mask = cv2.resize((glass_mask > 0).astype(np.uint8), (w, h))
    water_mask = cv2.resize((water_mask > 0).astype(np.uint8), (w, h))
    
    # Create colored overlays
    glass_overlay = np.zeros_like(vis_image)
    water_overlay = np.zeros_like(vis_image)
    
    # Glass in green (low opacity)
    glass_overlay[glass_mask > 0] = [0, 255, 0]  # Green for glass
    
    # Water in blue
    water_in_glass = np.logical_and(glass_mask > 0, water_mask > 0)
    water_overlay[water_in_glass] = [255, 100, 0]  # Blue for water (BGR format)
    
    # Apply overlays
    vis_image = cv2.addWeighted(vis_image, 1-alpha*0.3, glass_overlay, alpha*0.3, 0)
    vis_image = cv2.addWeighted(vis_image, 1-alpha, water_overlay, alpha, 0)
    
    # Draw bounding box around glass
    if np.sum(glass_mask) > 0:
        contours, _ = cv2.findContours(glass_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # Find largest contour (main glass)
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w_box, h_box = cv2.boundingRect(largest_contour)
            
            # Draw bounding box
            cv2.rectangle(vis_image, (x, y), (x+w_box, y+h_box), (0, 255, 0), 2)
            
            # Add main water level text
            main_text = f"Water Level: {water_level:.1f}%"
            text_size = cv2.getTextSize(main_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            text_x = max(0, x)
            text_y = max(text_size[1] + 5, y - 10)
            
            # Background rectangle for text
            cv2.rectangle(vis_image, 
                         (text_x - 2, text_y - text_size[1] - 2), 
                         (text_x + text_size[0] + 2, text_y + 2), 
                         (0, 0, 0), -1)
            
            cv2.putText(vis_image, main_text, (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Add detailed metrics if requested
            if show_metrics:
                metrics = calculate_water_level_advanced(glass_mask, water_mask)
                detail_text = f"Glass: {metrics['glass_area']}px | Water: {metrics['water_in_glass_area']}px"
                
                detail_y = text_y + 25
                cv2.putText(vis_image, detail_text, (text_x, detail_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return vis_image

def preprocess_image(image: np.ndarray, size: int = 640) -> Tuple[torch.Tensor, float, Tuple[int, int]]:
    """
    Preprocess image for model input.
    
    Args:
        image: Input image (H, W, 3)
        size: Target size
        
    Returns:
        Preprocessed tensor (1, 3, H, W), scale factor, original size
    """
    if image is None:
        raise ValueError("Input image is None")
    
    # Store original size
    h, w = image.shape[:2]
    original_size = (h, w)
    
    # Calculate scale to fit in target size while maintaining aspect ratio
    scale = size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_w, new_h))
    
    # Create padded square image
    padded = np.zeros((size, size, 3), dtype=np.uint8)
    y_offset = (size - new_h) // 2
    x_offset = (size - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    # Convert to tensor and normalize
    tensor = torch.from_numpy(padded).permute(2, 0, 1).float() / 255.0
    
    return tensor.unsqueeze(0), scale, original_size

def postprocess_predictions(outputs: np.ndarray, scale: float, original_size: Tuple[int, int], 
                          target_size: int = 640) -> np.ndarray:
    """
    Postprocess model predictions back to original image size.
    
    Args:
        outputs: Model output predictions
        scale: Scale factor used in preprocessing
        original_size: Original image size (H, W)
        target_size: Model input size
        
    Returns:
        Predictions resized to original image size
    """
    h_orig, w_orig = original_size
    
    # Calculate padding that was added during preprocessing
    y_offset = (target_size - int(h_orig * scale)) // 2
    x_offset = (target_size - int(w_orig * scale)) // 2
    
    # Remove padding
    scaled_h, scaled_w = int(h_orig * scale), int(w_orig * scale)
    unpadded = outputs[y_offset:y_offset+scaled_h, x_offset:x_offset+scaled_w]
    
    # Resize back to original size
    if len(unpadded.shape) == 2:
        resized = cv2.resize(unpadded, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    else:
        resized = cv2.resize(unpadded, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
    
    return resized

def setup_logging(log_file: str = "water_level.log", level: int = logging.INFO) -> logging.Logger:
    """Setup logging configuration."""
    # Create logs directory if it doesn't exist
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def validate_image_path(image_path: Union[str, Path]) -> bool:
    """
    Validate that image path exists and is a supported format.
    
    Args:
        image_path: Path to image file
        
    Returns:
        True if valid image path
    """
    path = Path(image_path)
    return path.exists() and path.is_file() and is_supported_image(path)

def get_video_info(video_path: str) -> Dict[str, Union[int, float]]:
    """
    Get video file information.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with video properties
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return {}
    
    info = {
        'fps': int(cap.get(cv2.CAP_PROP_FPS)),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / max(1, cap.get(cv2.CAP_PROP_FPS))
    }
    
    cap.release()
    return info

class EarlyStopping:
    """Early stopping utility for training."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
        
    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.early_stop = False
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            self.early_stop = True
            
        return self.early_stop

class PerformanceMonitor:
    """Monitor inference performance."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all counters."""
        self.frame_times = []
        self.inference_times = []
        self.total_frames = 0
        
    def add_frame_time(self, time_seconds: float):
        """Add frame processing time."""
        self.frame_times.append(time_seconds)
        self.total_frames += 1
        
    def add_inference_time(self, time_seconds: float):
        """Add inference time."""
        self.inference_times.append(time_seconds)
    
    def get_stats(self) -> Dict[str, float]:
        """Get performance statistics."""
        if not self.frame_times:
            return {}
            
        return {
            'avg_fps': self.total_frames / sum(self.frame_times) if self.frame_times else 0,
            'avg_frame_time': np.mean(self.frame_times) if self.frame_times else 0,
            'avg_inference_time': np.mean(self.inference_times) if self.inference_times else 0,
            'total_frames': self.total_frames,
            'max_frame_time': max(self.frame_times) if self.frame_times else 0,
            'min_frame_time': min(self.frame_times) if self.frame_times else 0
        }

def create_synthetic_test_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create synthetic test data for testing purposes.
    
    Returns:
        Test image, glass mask, water mask
    """
    # Create test image
    height, width = 480, 640
    test_img = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    
    # Add some structure to make it more realistic
    cv2.rectangle(test_img, (200, 100), (450, 400), (200, 200, 255), -1)  # Glass-like object
    cv2.rectangle(test_img, (220, 200), (430, 380), (100, 150, 255), -1)  # Water-like object
    
    # Create glass mask
    glass_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(glass_mask, (200, 100), (450, 400), 1, -1)
    
    # Create water mask (smaller, inside glass)
    water_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(water_mask, (220, 200), (430, 380), 1, -1)
    
    return test_img, glass_mask, water_mask

# Test utilities
def test_water_level_calculation():
    """Test water level calculation with synthetic data."""
    print("🧪 Testing water level calculation...")
    
    test_img, glass_mask, water_mask = create_synthetic_test_data()
    
    # Test basic calculation
    water_level = calculate_water_level(glass_mask, water_mask)
    print(f"   Basic water level: {water_level:.1f}%")
    
    # Test advanced calculation
    metrics = calculate_water_level_advanced(glass_mask, water_mask)
    print(f"   Advanced metrics: {metrics}")
    
    # Test visualization
    vis_img = draw_water_level_visualization(test_img, glass_mask, water_mask, water_level)
    print(f"   Visualization created: {vis_img.shape}")
    
    return True

def test_image_loading():
    """Test image loading functions with various formats."""
    print("🧪 Testing image loading...")
    
    # Test synthetic image
    test_img, _, _ = create_synthetic_test_data()
    
    # Test preprocessing
    tensor, scale, orig_size = preprocess_image(test_img, 640)
    print(f"   Preprocessing: {test_img.shape} -> {tensor.shape}, scale={scale:.3f}")
    
    # Test supported formats check
    test_paths = ['test.jpg', 'test.png', 'test.bmp', 'test.tiff', 'test.webp']
    for path in test_paths:
        is_supported = is_supported_image(path)
        print(f"   {path}: {'✅' if is_supported else '❌'}")
    
    return True

if __name__ == "__main__":
    print("🔧 Testing utility functions...")
    
    try:
        # Test device setup
        device = setup_device()
        print(f"✅ Device setup successful: {device}")
        
        # Test water level calculation
        test_water_level_calculation()
        print("✅ Water level calculation test passed")
        
        # Test image loading
        test_image_loading()
        print("✅ Image loading test passed")
        
        print("🎉 All utility tests passed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
