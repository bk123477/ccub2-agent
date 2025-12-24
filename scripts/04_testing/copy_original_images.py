#!/usr/bin/env python3
"""
Copy original images to output subdirectories.

Copies each image from selected_bias_image/Korea to 
outputs/selected_bias_image/{filename}/ for comparison.
"""

import shutil
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCE_DIR = Path("/home/gpu_02/selected_bias_image/Korea")
OUTPUT_BASE = PROJECT_ROOT / "outputs" / "selected_bias_image"

def main():
    # Get all images
    image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
    images = sorted([
        f for f in SOURCE_DIR.iterdir()
        if f.suffix.lower() in image_extensions
    ])
    
    print(f"Found {len(images)} images to copy")
    
    for image_path in images:
        # Create subdirectory based on filename (without extension)
        subdir = OUTPUT_BASE / image_path.stem
        subdir.mkdir(parents=True, exist_ok=True)
        
        # Copy original image
        dest_path = subdir / f"original{image_path.suffix}"
        shutil.copy2(image_path, dest_path)
        
        print(f"✓ Copied: {image_path.name} → {dest_path}")
    
    print(f"\nDone! Copied {len(images)} images to {OUTPUT_BASE}")

if __name__ == "__main__":
    main()
