"""
Convert COCO JSON annotations to YOLO segmentation format (TXT files).
"""
import json
import numpy as np
import cv2
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Union
import pandas as pd
import logging
import os

# Class mapping for YOLO format
CLASS_MAPPING = {
    "glass": 0,
    "c": 0, 
    "bottle": 0,
    "container": 0,
    "w": 1,
    "liquid": 1,
    "fluid": 1
}

# Supported image formats
SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.jfif', '.ppm', '.pgm'}

def setup_logging():
    """Setup logging for the conversion script."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def load_coco_json(json_path: str) -> Dict:
    """Load COCO format JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)

def get_image_files(images_dir: str) -> List[Path]:
    """
    Get all supported image files from directory.
    
    Args:
        images_dir: Directory containing images
        
    Returns:
        List of image file paths
    """
    images_path = Path(images_dir)
    image_files = []
    
    for fmt in SUPPORTED_FORMATS:
        image_files.extend(list(images_path.glob(f"*{fmt}")))
        image_files.extend(list(images_path.glob(f"*{fmt.upper()}")))
    
    return sorted(image_files)

def normalize_polygon(polygon: List[float], width: int, height: int) -> List[float]:
    """
    Normalize polygon coordinates to 0-1 range for YOLO format.
    
    Args:
        polygon: List of [x1, y1, x2, y2, ...] coordinates
        width: Image width
        height: Image height
        
    Returns:
        Normalized polygon coordinates
    """
    normalized = []
    for i in range(0, len(polygon), 2):
        if i + 1 < len(polygon):
            x = polygon[i] / width
            y = polygon[i + 1] / height
            # Clamp to [0, 1] range
            x = max(0.0, min(1.0, x))
            y = max(0.0, min(1.0, y))
            normalized.extend([x, y])
    
    return normalized

def polygon_to_yolo_segmentation(polygon: List[float], width: int, height: int) -> str:
    """
    Convert polygon to YOLO segmentation format.
    
    Args:
        polygon: List of [x1, y1, x2, y2, ...] coordinates
        width: Image width
        height: Image height
        
    Returns:
        YOLO format string
    """
    if len(polygon) < 6:  # Need at least 3 points
        return ""
    
    normalized = normalize_polygon(polygon, width, height)
    
    # Format as space-separated string
    coords_str = " ".join([f"{coord:.6f}" for coord in normalized])
    return coords_str

def map_category_to_class(category_name: str) -> int:
    """
    Map COCO category name to YOLO class ID.
    
    Args:
        category_name: Category name from COCO annotations
        
    Returns:
        YOLO class ID (0 for glass, 1 for water)
    """
    name_lower = category_name.lower().strip()
    
    for key, class_id in CLASS_MAPPING.items():
        if key in name_lower:
            return class_id
    
    return -1  # Invalid class

def process_single_image(image_path: str, 
                        annotation_path: str, 
                        output_dir: str,
                        logger: logging.Logger) -> bool:
    """
    Process a single image and its corresponding COCO annotation.
    
    Args:
        image_path: Path to the image file
        annotation_path: Path to the COCO JSON file
        output_dir: Output directory for YOLO TXT files
        logger: Logger instance
        
    Returns:
        Success status
    """
    try:
        # Load image to get dimensions
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Could not load image: {image_path}")
            return False
            
        height, width = image.shape[:2]
        
        # Load COCO annotations
        coco_data = load_coco_json(annotation_path)
        
        # Find image in COCO data
        image_name = Path(image_path).name
        image_info = None
        for img in coco_data['images']:
            if img['file_name'] == image_name:
                image_info = img
                break
                
        if image_info is None:
            logger.warning(f"Image {image_name} not found in JSON annotations")
            # Create empty label file
            output_path = Path(output_dir) / f"{Path(image_path).stem}.txt"
            with open(output_path, 'w') as f:
                pass  # Empty file
            return True
            
        # Find annotations for this image
        annotations = [ann for ann in coco_data['annotations'] 
                      if ann['image_id'] == image_info['id']]
        
        # Convert annotations to YOLO format
        yolo_lines = []
        
        for ann in annotations:
            category_id = ann['category_id']
            
            # Find category name
            category_name = None
            for cat in coco_data['categories']:
                if cat['id'] == category_id:
                    category_name = cat['name']
                    break
            
            if category_name is None:
                continue
                
            # Map to YOLO class
            yolo_class = map_category_to_class(category_name)
            if yolo_class == -1:
                logger.warning(f"Unknown category: {category_name}")
                continue
            
            # Process segmentation
            if 'segmentation' in ann and ann['segmentation']:
                for segmentation in ann['segmentation']:
                    if isinstance(segmentation, list) and len(segmentation) >= 6:
                        # Convert polygon to YOLO format
                        coords_str = polygon_to_yolo_segmentation(segmentation, width, height)
                        if coords_str:
                            yolo_line = f"{yolo_class} {coords_str}"
                            yolo_lines.append(yolo_line)
        
        # Save YOLO format file
        output_path = Path(output_dir) / f"{Path(image_path).stem}.txt"
        with open(output_path, 'w') as f:
            f.write('\n'.join(yolo_lines))
        
        logger.info(f"Processed: {image_name} -> {output_path.name} ({len(yolo_lines)} annotations)")
        return True
        
    except Exception as e:
        logger.error(f"Error processing {image_path}: {str(e)}")
        return False

def create_yolo_data_yaml(config: Dict, output_dir: str) -> str:
    """
    Create YOLO data.yaml configuration file.
    
    Args:
        config: Configuration dictionary
        output_dir: Output directory
        
    Returns:
        Path to created data.yaml file
    """
    data_yaml_content = {
        'path': str(Path(config['dataset']['images_dir']).parent.absolute()),
        'train': 'images',
        'val': 'images',
        'nc': len(config['yolo']['names']),
        'names': config['yolo']['names']
    }
    
    data_yaml_path = Path(output_dir) / 'data.yaml'
    
    import yaml
    with open(data_yaml_path, 'w') as f:
        yaml.dump(data_yaml_content, f, default_flow_style=False)
    
    return str(data_yaml_path)

def save_conversion_info(output_dir: str, total_images: int, success_count: int) -> None:
    """Save conversion information to files."""
    
    # Class mapping info
    class_info = []
    for name, class_id in CLASS_MAPPING.items():
        class_info.append({
            'category_name': name,
            'yolo_class_id': class_id,
            'yolo_class_name': 'glass' if class_id == 0 else 'water'
        })
    
    df = pd.DataFrame(class_info)
    
    # Save to CSV
    csv_path = Path(output_dir) / "class_mapping.csv"
    df.to_csv(csv_path, index=False)
    
    # Save to Excel
    excel_path = Path(output_dir) / "class_mapping.xlsx"
    df.to_excel(excel_path, index=False)
    
    # Create conversion summary
    summary = {
        'total_images': total_images,
        'successfully_processed': success_count,
        'success_rate': f"{success_count/total_images*100:.1f}%" if total_images > 0 else "0%",
        'output_format': 'YOLO TXT segmentation',
        'classes': {
            0: 'glass (cups, bottles, containers)',
            1: 'water (liquid inside containers)'
        }
    }
    
    summary_path = Path(output_dir) / "conversion_summary.json"
    import json
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Conversion info saved to {csv_path}, {excel_path}, and {summary_path}")

def validate_dataset_structure(images_dir: str, annotations_dir: str) -> bool:
    """
    Validate dataset structure before conversion.
    
    Args:
        images_dir: Directory containing images
        annotations_dir: Directory containing COCO JSON files
        
    Returns:
        True if structure is valid
    """
    images_path = Path(images_dir)
    annotations_path = Path(annotations_dir)
    
    if not images_path.exists():
        print(f"❌ Images directory not found: {images_dir}")
        return False
    
    if not annotations_path.exists():
        print(f"❌ Annotations directory not found: {annotations_dir}")
        return False
    
    # Check for images
    image_files = get_image_files(images_dir)
    if not image_files:
        print(f"❌ No supported image files found in {images_dir}")
        print(f"Supported formats: {', '.join(SUPPORTED_FORMATS)}")
        return False
    
    # Check for JSON files
    json_files = list(annotations_path.glob("*.json"))
    if not json_files:
        print(f"❌ No JSON annotation files found in {annotations_dir}")
        return False
    
    print(f"✅ Found {len(image_files)} images and {len(json_files)} annotation files")
    return True

def main():
    parser = argparse.ArgumentParser(description="Convert COCO JSON annotations to YOLO segmentation format")
    parser.add_argument("--images_dir", default="F:/Yolov9Seg/water-level-estimation/dataset_root/images", help="Directory containing images")
    parser.add_argument("--annotations_dir", default="F:/Yolov9Seg/water-level-estimation/dataset_root/annotations", help="Directory containing COCO JSON files")
    parser.add_argument("--output_dir", default="F:/Yolov9Seg/water-level-estimation/dataset_root/labels", help="Output directory for YOLO TXT files")
    parser.add_argument("--config", default="F:/Yolov9Seg/water-level-estimation/config.yaml", help="Configuration file path")
    
    args = parser.parse_args()
    
    logger = setup_logging()
    
    print("=" * 60)
    print("🔄 COCO JSON → YOLO TXT SEGMENTATION CONVERTER")
    print("=" * 60)
    
    # Validate input structure
    if not validate_dataset_structure(args.images_dir, args.annotations_dir):
        return 1
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load configuration if provided
    config = None
    if Path(args.config).exists():
        import yaml
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    
    # Get all image files
    image_files = get_image_files(args.images_dir)
    
    success_count = 0
    total_count = len(image_files)
    
    logger.info(f"Processing {total_count} images...")
    
    for image_path in image_files:
        # Find corresponding JSON file
        json_name = image_path.stem + ".json"
        json_path = Path(args.annotations_dir) / json_name
        
        if not json_path.exists():
            logger.warning(f"JSON file not found for {image_path.name}: {json_path}")
            # Create empty label file for images without annotations
            output_path = Path(args.output_dir) / f"{image_path.stem}.txt"
            with open(output_path, 'w') as f:
                pass  # Empty file
            continue
            
        if process_single_image(str(image_path), str(json_path), args.output_dir, logger):
            success_count += 1
    
    # Create YOLO data.yaml if config is available
    if config:
        data_yaml_path = create_yolo_data_yaml(config, args.output_dir)
        logger.info(f"Created YOLO data.yaml: {data_yaml_path}")
    
    # Save conversion information
    save_conversion_info(args.output_dir, total_count, success_count)
    
    print("\n" + "=" * 60)
    print(f"✅ CONVERSION COMPLETED")
    print(f"📊 Results: {success_count}/{total_count} images processed successfully")
    print(f"📁 Output directory: {args.output_dir}")
    print(f"📄 Format: YOLO TXT segmentation")
    if total_count > 0:
        print(f"📈 Success rate: {success_count/total_count*100:.1f}%")
    print("=" * 60)
    
    return 0 if success_count > 0 else 1

if __name__ == "__main__":
    exit(main())
