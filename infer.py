"""
Inference script for water level estimation using trained YOLOv9e segmentation model.
Supports all image formats and YOLO trained models with improved visualization.
"""
import torch
import cv2
import numpy as np
import argparse
from pathlib import Path
import yaml
from typing import Dict, List, Tuple, Optional, Union
from ultralytics import YOLO
import logging
import time
from utils import (
    setup_device, calculate_water_level, calculate_water_level_advanced,
    get_image_files, load_image_safe, get_video_info, PerformanceMonitor
)
from tqdm import tqdm

def draw_enhanced_water_level_visualization(image: np.ndarray, 
                                          glass_detections: List[Dict],
                                          water_detections: List[Dict],
                                          water_levels: List[float],
                                          alpha: float = 0.6) -> np.ndarray:
    """
    Enhanced visualization with clear container boxes and transparent water overlay.
    
    Args:
        image: Original image (H, W, 3)
        glass_detections: List of glass detection dictionaries
        water_detections: List of water detection dictionaries  
        water_levels: List of water level percentages
        alpha: Transparency for overlays
        
    Returns:
        Visualized image with enhanced annotations
    """
    vis_image = image.copy()
    
    # Draw all glass containers with bounding boxes
    for i, glass_det in enumerate(glass_detections):
        glass_mask = glass_det['mask']
        bbox = glass_det['bbox']
        confidence = glass_det['confidence']
        
        # Draw bounding box for container
        x1, y1, x2, y2 = map(int, bbox[:4])
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        
        # Draw container outline
        contours, _ = cv2.findContours(glass_mask.astype(np.uint8), 
                                      cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        
        # Get water level for this container
        water_level = water_levels[i] if i < len(water_levels) else 0.0
        
        # Draw container label
        label = f"Container {i+1}: {water_level:.1f}%"
        conf_label = f"Conf: {confidence:.2f}"
        
        # Background for text
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        conf_size = cv2.getTextSize(conf_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        
        # Draw label background
        cv2.rectangle(vis_image, 
                     (x1, y1 - label_size[1] - conf_size[1] - 15), 
                     (x1 + max(label_size[0], conf_size[0]) + 10, y1), 
                     (0, 0, 0), -1)
        
        # Draw text
        cv2.putText(vis_image, label, (x1 + 5, y1 - conf_size[1] - 8), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(vis_image, conf_label, (x1 + 5, y1 - 3), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Draw water with transparent overlay
    for i, water_det in enumerate(water_detections):
        if i < len(glass_detections):  # Only if we have corresponding container
            water_mask = water_det['mask']
            glass_mask = glass_detections[i]['mask']
            
            # Create water overlay (blue with transparency)
            water_overlay = np.zeros_like(vis_image)
            
            # Find water inside the container
            water_in_glass = np.logical_and(glass_mask > 0, water_mask > 0)
            water_overlay[water_in_glass] = [255, 100, 0]  # Blue in BGR
            
            # Apply transparent overlay for water
            vis_image = cv2.addWeighted(vis_image, 1-alpha, water_overlay, alpha, 0)
            
            # Draw water contour
            water_contours, _ = cv2.findContours(water_in_glass.astype(np.uint8), 
                                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_image, water_contours, -1, (255, 0, 0), 2)
    
    return vis_image

class WaterLevelInference:
    """
    Inference class for water level estimation using YOLO segmentation.
    """
    
    def __init__(self, weights_path: str, config_path: str):
        """
        Initialize inference model.
        
        Args:
            weights_path: Path to trained YOLO model weights
            config_path: Path to configuration file
        """
        self.device = setup_device()
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load YOLO model
        self.model = self._load_model(weights_path)
        
        # Configuration
        self.input_size = self.config['model']['input_size']
        self.conf_threshold = self.config['inference']['confidence_threshold']
        self.iou_threshold = self.config['inference']['iou_threshold']
        self.alpha = self.config['inference']['visualization_alpha']
        
        # Performance monitoring
        self.performance_monitor = PerformanceMonitor()
        
        # Class mapping (YOLO uses 0-indexed classes)
        self.class_names = self.config['yolo']['names']  # ['glass', 'water']
        
        logging.info(f"Inference model initialized successfully")
        logging.info(f"Model classes: {self.class_names}")
        logging.info(f"Device: {self.device}")
    
    def _load_model(self, weights_path: str) -> YOLO:
        """Load the trained YOLO model."""
        try:
            if not Path(weights_path).exists():
                raise FileNotFoundError(f"Model weights not found: {weights_path}")
            
            model = YOLO(weights_path)
            model.to(self.device)
            
            logging.info(f"Model loaded successfully: {weights_path}")
            return model
            
        except Exception as e:
            logging.error(f"Failed to load model: {e}")
            # Fallback to base model for testing
            logging.warning("Loading base YOLOv8 segmentation model for testing")
            model = YOLO('yolov8n-seg.pt')
            model.to(self.device)
            return model
    
    def predict_single_image(self, image: np.ndarray, return_details: bool = False) -> Dict:
        """
        Predict water level for a single image.
        
        Args:
            image: Input image (H, W, 3)
            return_details: Whether to return detailed metrics
            
        Returns:
            Dictionary with predictions
        """
        if image is None:
            return self._empty_prediction()
        
        start_time = time.time()
        
        try:
            # Run YOLO inference
            results = self.model(
                image, 
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
                device=self.device
            )
            
            inference_time = time.time() - start_time
            self.performance_monitor.add_inference_time(inference_time)
            
            # Process results
            predictions = self._process_yolo_results(image, results[0], return_details)
            
            # Add timing info
            predictions['inference_time'] = inference_time
            
            return predictions
            
        except Exception as e:
            logging.error(f"Inference failed: {e}")
            return self._empty_prediction()
    
    def _process_yolo_results(self, image: np.ndarray, result, return_details: bool = False) -> Dict:
        """
        Process YOLO inference results to extract water levels with enhanced debugging.
        
        Args:
            image: Original image
            result: YOLO result object
            return_details: Whether to return detailed metrics
            
        Returns:
            Processed predictions dictionary
        """
        predictions = {
            'glass_detections': [],
            'water_detections': [],
            'water_levels': [],
            'visualizations': [],
            'detailed_metrics': [] if return_details else None
        }
        
        # Check if masks are available
        if not hasattr(result, 'masks') or result.masks is None:
            logging.warning("No segmentation masks found in results")
            return predictions
        
        try:
            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes.data.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            
            h, w = image.shape[:2]
            
            # Debug: Print detection info
            print(f"\n🔍 DEBUG: Found {len(masks)} detections:")
            for i, (cls, box) in enumerate(zip(classes, boxes)):
                class_name = self.class_names[cls] if cls < len(self.class_names) else f'class_{cls}'
                conf = box[4] if len(box) > 4 else 1.0
                print(f"  Detection {i}: Class {cls} ({class_name}) - Confidence: {conf:.3f}")
            
            # Separate glass and water detections
            glass_detections = []
            water_detections = []
            
            for i, (mask, box, cls) in enumerate(zip(masks, boxes, classes)):
                # Resize mask to image size
                mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                
                detection = {
                    'mask': mask_binary,
                    'bbox': box[:4],  # x1, y1, x2, y2
                    'confidence': box[4] if len(box) > 4 else 1.0,
                    'class_id': cls,
                    'class_name': self.class_names[cls] if cls < len(self.class_names) else f'class_{cls}'
                }
                
                # Assign to appropriate detection list based on class
                if cls == 0:  # Assuming 0 is glass/container
                    glass_detections.append(detection)
                    print(f"  → Added to glass_detections: {detection['class_name']}")
                elif cls == 1:  # Assuming 1 is water
                    water_detections.append(detection)
                    print(f"  → Added to water_detections: {detection['class_name']}")
                else:
                    print(f"  → Unknown class {cls}, skipping")
            
            print(f"📊 Summary: {len(glass_detections)} containers, {len(water_detections)} water regions")
            
            # Calculate water levels for each glass container
            for i, glass_det in enumerate(glass_detections):
                glass_mask = glass_det['mask']
                
                # Find water that intersects with this glass
                water_mask = np.zeros_like(glass_mask)
                water_confidence = 0.0
                best_water_idx = -1
                
                for j, water_det in enumerate(water_detections):
                    water_candidate = water_det['mask']
                    
                    # Check intersection with glass
                    intersection = np.logical_and(glass_mask, water_candidate)
                    intersection_area = np.sum(intersection)
                    
                    if intersection_area > 0:
                        # Use the water with highest intersection ratio
                        water_area = np.sum(water_candidate)
                        if water_area > 0:
                            intersection_ratio = intersection_area / water_area
                            print(f"  Container {i} ↔ Water {j}: {intersection_area} pixels overlap ({intersection_ratio:.2f} ratio)")
                            
                            if intersection_ratio > 0.1:  # At least 10% overlap
                                water_mask = np.logical_or(water_mask, water_candidate).astype(np.uint8)
                                water_confidence = max(water_confidence, water_det['confidence'])
                                best_water_idx = j
                
                print(f"  Container {i} paired with Water {best_water_idx}")
                
                # Calculate water level
                glass_area = np.sum(glass_mask)
                water_area = np.sum(water_mask)
                print(f"  Container {i}: Glass area = {glass_area}, Water area = {water_area}")
                
                if return_details:
                    metrics = calculate_water_level_advanced(glass_mask, water_mask)
                    water_level = metrics['water_level_percent']
                    predictions['detailed_metrics'].append(metrics)
                else:
                    water_level = calculate_water_level(glass_mask, water_mask)
                
                print(f"  Container {i}: Water Level = {water_level:.1f}%")
                
                # Store results
                predictions['glass_detections'].append(glass_det)
                predictions['water_detections'].append({
                    'mask': water_mask,
                    'confidence': water_confidence
                })
                predictions['water_levels'].append(water_level)
            
            # Create enhanced visualization
            if glass_detections:
                visualization = draw_enhanced_water_level_visualization(
                    image, 
                    predictions['glass_detections'],
                    predictions['water_detections'], 
                    predictions['water_levels'],
                    self.alpha
                )
                predictions['visualizations'].append(visualization)
            
            # If no glass detected but water found, still visualize for debugging
            if not glass_detections and water_detections:
                logging.warning("Water detected but no glass containers found")
                vis_image = image.copy()
                for j, water_det in enumerate(water_detections):
                    water_mask = water_det['mask']
                    # Draw water in red for debugging
                    contours, _ = cv2.findContours(water_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis_image, contours, -1, (0, 0, 255), 3)
                    cv2.putText(vis_image, f"Water {j} (No container)", (50, 50 + j*30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                predictions['visualizations'].append(vis_image)
            
        except Exception as e:
            logging.error(f"Error processing YOLO results: {e}")
            import traceback
            traceback.print_exc()
        
        return predictions
    
    def _empty_prediction(self) -> Dict:
        """Return empty prediction structure."""
        return {
            'glass_detections': [],
            'water_detections': [],
            'water_levels': [],
            'visualizations': [],
            'detailed_metrics': None,
            'inference_time': 0.0
        }
    
    def process_image(self, image_path: Union[str, Path], 
                     output_dir: Optional[str] = None,
                     return_details: bool = False) -> Dict:
        """
        Process a single image file.
        
        Args:
            image_path: Path to input image
            output_dir: Output directory for results
            return_details: Whether to return detailed metrics
            
        Returns:
            Dictionary with predictions
        """
        # Load image
        image = load_image_safe(image_path)
        if image is None:
            logging.error(f"Could not load image: {image_path}")
            return self._empty_prediction()
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Predict
        predictions = self.predict_single_image(image_rgb, return_details)
        
        # Save results
        if output_dir and predictions['visualizations']:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            image_name = Path(image_path).stem
            
            # Save visualization
            vis_image = predictions['visualizations'][0]
            vis_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            output_file = output_path / f"{image_name}_result.jpg"
            cv2.imwrite(str(output_file), vis_bgr)
            
            logging.info(f"Saved visualization: {output_file}")
        
        # Print results
        if predictions['water_levels']:
            for i, water_level in enumerate(predictions['water_levels']):
                conf_info = ""
                if i < len(predictions['glass_detections']):
                    glass_conf = predictions['glass_detections'][i]['confidence']
                    conf_info = f" (confidence: {glass_conf:.2f})"
                
                print(f"Container {i+1}: Water Level = {water_level:.1f}%{conf_info}")
                
                if return_details and predictions['detailed_metrics']:
                    metrics = predictions['detailed_metrics'][i]
                    print(f"  Glass area: {metrics['glass_area']} pixels")
                    print(f"  Water area: {metrics['water_in_glass_area']} pixels")
                    print(f"  Fill ratio: {metrics['fill_ratio']:.3f}")
        else:
            print("No containers with water detected")
        
        return predictions

    def process_images_folder(self, images_dir: str, 
                            output_dir: str,
                            return_details: bool = False) -> List[Dict]:
        """
        Process all supported images in a folder.
        
        Args:
            images_dir: Directory containing images
            output_dir: Output directory for results
            return_details: Whether to return detailed metrics
            
        Returns:
            List of predictions for each image
        """
        image_files = get_image_files(images_dir)
        
        if not image_files:
            print(f"No supported image files found in {images_dir}")
            return []
        
        all_predictions = []
        
        print(f"Processing {len(image_files)} images...")
        
        for img_path in tqdm(image_files, desc="Processing images"):
            try:
                predictions = self.process_image(img_path, output_dir, return_details)
                all_predictions.append({
                    'image_path': str(img_path),
                    'predictions': predictions
                })
            except Exception as e:
                logging.error(f"Error processing {img_path}: {e}")
        
        # Print summary
        total_containers = sum(len(pred['predictions']['water_levels']) for pred in all_predictions)
        avg_water_level = np.mean([level for pred in all_predictions 
                                 for level in pred['predictions']['water_levels']]) if total_containers > 0 else 0
        
        print(f"\nProcessing Summary:")
        print(f"  Images processed: {len(all_predictions)}")
        print(f"  Total containers detected: {total_containers}")
        print(f"  Average water level: {avg_water_level:.1f}%")
        
        return all_predictions
    
    def process_video(self, video_path: str, output_dir: str, 
                     frame_skip: int = 1) -> None:
        """
        Process video file.
        
        Args:
            video_path: Path to video file
            output_dir: Output directory for results
            frame_skip: Process every N frames (for speed)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video info
        video_info = get_video_info(video_path)
        print(f"Video info: {video_info}")
        
        fps = video_info.get('fps', 30)
        width = video_info.get('width', 640)
        height = video_info.get('height', 480)
        total_frames = video_info.get('frame_count', 0)
        
        # Setup output video
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        video_name = Path(video_path).stem
        output_video_path = output_path / f"{video_name}_result.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        
        frame_count = 0
        processed_frames = 0
        
        print(f"Processing video: {total_frames} frames at {fps} FPS")
        print(f"Frame skip: {frame_skip} (processing every {frame_skip} frames)")
        
        self.performance_monitor.reset()
        
        try:
            with tqdm(total=total_frames, desc="Processing video") as pbar:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_start_time = time.time()
                    
                    # Process frame (with frame skipping)
                    if frame_count % frame_skip == 0:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        predictions = self.predict_single_image(frame_rgb)
                        
                        # Use visualization if available
                        output_frame = frame
                        if predictions['visualizations']:
                            output_frame = cv2.cvtColor(predictions['visualizations'][0], cv2.COLOR_RGB2BGR)
                        
                        processed_frames += 1
                        
                        # Print water levels periodically
                        if processed_frames % (fps * 2) == 0:  # Every 2 seconds
                            for i, water_level in enumerate(predictions['water_levels']):
                                print(f"Frame {frame_count}: Container {i+1} = {water_level:.1f}%")
                    else:
                        output_frame = frame
                    
                    # Write frame
                    out.write(output_frame)
                    
                    # Update performance monitoring
                    frame_time = time.time() - frame_start_time
                    self.performance_monitor.add_frame_time(frame_time)
                    
                    frame_count += 1
                    pbar.update(1)
        
        finally:
            cap.release()
            out.release()
        
        # Print performance stats
        stats = self.performance_monitor.get_stats()
        print(f"\nVideo processing completed:")
        print(f"  Output saved to: {output_video_path}")
        print(f"  Processed frames: {processed_frames}/{frame_count}")
        print(f"  Average FPS: {stats.get('avg_fps', 0):.1f}")
        print(f"  Average inference time: {stats.get('avg_inference_time', 0)*1:.1f}ms")
    
    def process_webcam(self, camera_index: int = 0, 
                      display_fps: bool = True) -> None:
        """
        Process real-time webcam feed.
        
        Args:
            camera_index: Camera device index
            display_fps: Whether to display FPS counter
        """
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open camera {camera_index}")
        
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("🎥 Starting webcam inference...")
        print("   Press 'q' to quit")
        print("   Press 's' to save current frame")
        print("   Press 'r' to reset performance stats")
        
        self.performance_monitor.reset()
        save_counter = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break
                
                frame_start_time = time.time()
                
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Predict
                predictions = self.predict_single_image(frame_rgb)
                
                # Use visualization if available
                display_frame = frame
                if predictions['visualizations']:
                    display_frame = cv2.cvtColor(predictions['visualizations'][0], cv2.COLOR_RGB2BGR)
                
                # Add performance info
                if display_fps:
                    frame_time = time.time() - frame_start_time
                    fps = 1.0 / frame_time if frame_time > 0 else 0
                    cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Add water level text overlay
                y_offset = 60 if display_fps else 30
                for i, water_level in enumerate(predictions['water_levels']):
                    text = f"Container {i+1}: {water_level:.1f}%"
                    cv2.putText(display_frame, text, (10, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    y_offset += 30
                
                # Display
                cv2.imshow('Water Level Detection - Press Q to quit', display_frame)
                
                # Update performance monitoring
                self.performance_monitor.add_frame_time(time.time() - frame_start_time)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    save_path = f"webcam_capture_{save_counter:04d}.jpg"
                    cv2.imwrite(save_path, display_frame)
                    print(f"Saved frame: {save_path}")
                    save_counter += 1
                elif key == ord('r'):
                    self.performance_monitor.reset()
                    print("Performance stats reset")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        # Print final performance stats
        stats = self.performance_monitor.get_stats()
        print(f"\nWebcam session completed:")
        print(f"  Total frames: {stats.get('total_frames', 0)}")
        print(f"  Average FPS: {stats.get('avg_fps', 0):.1f}")
        print(f"  Average inference time: {stats.get('avg_inference_time', 0)*1000:.1f}ms")
    # ... (rest of the methods remain the same: process_images_folder, process_video, process_webcam)

def main():
    parser = argparse.ArgumentParser(description="Water level estimation inference with enhanced visualization")
    parser.add_argument("--weights", default="F:\\Yolov9Seg\\water-level-estimation\\weights\\best.pt", help="Path to model weights")
    parser.add_argument("--config", default="F:\\Yolov9Seg\\water-level-estimation\\config.yaml", help="Path to config file")
    
    # Input options
    parser.add_argument("--image", help="Path to single image") #default="F:\\Yolov9Seg\\water-level-estimation\\dataset_root\\images\\2.jpeg",
    parser.add_argument("--images_dir", help="Directory containing images")
    parser.add_argument("--video", help="Path to video file")
    parser.add_argument("--webcam",default=0, type=int, help="Webcam device index")
    
    # Output options
    parser.add_argument("--output_dir", default="F:\\Yolov9Seg\\water-level-estimation\\outputs", help="Output directory")
    
    # Processing options
    parser.add_argument("--details", action="store_true", help="Return detailed metrics")
    parser.add_argument("--frame_skip", type=int, default=1, help="Process every N frames in video")
    parser.add_argument("--no_display_fps", action="store_true", help="Hide FPS counter in webcam mode")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🌊 WATER LEVEL ESTIMATION - ENHANCED INFERENCE")
    print("=" * 60)
    
    # Check if config and weights exist
    if not Path(args.config).exists():
        print(f"❌ Config file not found: {args.config}")
        return 1
    
    if not Path(args.weights).exists():
        print(f"❌ Weights file not found: {args.weights}")
        print("   Make sure you have trained a model first or provide correct path")
        return 1
    
    # Initialize inference
    try:
        inference = WaterLevelInference(args.weights, args.config)
        print("✅ Inference model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to initialize inference: {e}")
        return 1
    
    # Process based on input type
    try:
        if args.image:
            print(f"🖼️  Processing single image: {args.image}")
            predictions = inference.process_image(args.image, args.output_dir, args.details)
            print(f"✅ Processing completed")
        
        elif args.images_dir:
            print(f"📁 Processing image folder: {args.images_dir}")
            all_predictions = inference.process_images_folder(args.images_dir, args.output_dir, args.details)
            print(f"✅ Processed {len(all_predictions)} images")
        
        elif args.video:
            print(f"🎥 Processing video: {args.video}")
            inference.process_video(args.video, args.output_dir, args.frame_skip)
            print(f"✅ Video processing completed")
        
        elif args.webcam is not None:
            print(f"📹 Starting webcam inference (camera {args.webcam})")
            inference.process_webcam(args.webcam, not args.no_display_fps)
        
        else:
            print("❌ No input specified. Use --help for options")
            return 1
            
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
        return 0
    except Exception as e:
        print(f"❌ Processing failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    print("🎉 Inference completed successfully!")
    return 0

if __name__ == "__main__":
    exit(main())
