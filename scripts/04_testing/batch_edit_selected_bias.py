#!/usr/bin/env python3
"""
Batch Image Editing Script for Selected Bias Images.

Processes all images in selected_bias_image/Korea directory using
the RAG-enhanced multi-agent pipeline.
"""

import sys
import argparse
import logging
import re
from pathlib import Path
from datetime import datetime

# Add project to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ccub2_agent.modules.multi_agent_rag_system import create_rag_enhanced_pipeline

# Configure logging
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_filename_to_prompt(filename: str, country: str = "korea") -> str:
    """
    Parse filename to generate initial editing prompt.
    
    Example: flux_korea_architecture_landmark_modern.png
           -> "Change the image to represent modern landmark in Korea."
    """
    # Remove extension and model prefix
    name = Path(filename).stem  # flux_korea_architecture_landmark_modern
    
    # Split by underscore
    parts = name.split("_")
    
    # Remove model prefix (flux, hidream, etc.) and country
    # Expected pattern: model_country_category_subcategory_era
    if len(parts) >= 4:
        # Skip model (parts[0]) and country (parts[1])
        category = parts[2] if len(parts) > 2 else ""
        subcategory = parts[3] if len(parts) > 3 else ""
        era = parts[4] if len(parts) > 4 else "general"
        
        # Build prompt
        descriptor = f"{era} {subcategory}" if subcategory else era
        descriptor = descriptor.replace("_", " ")
        category = category.replace("_", " ")
        
        prompt = f"Change the image to represent {descriptor} {category} in {country.title()}."
    else:
        # Fallback
        prompt = f"Change the image to represent {country.title()} culture."
    
    return prompt


def batch_edit_images(
    input_dir: Path,
    output_dir: Path,
    country: str = "korea",
    max_iterations: int = 3,
    target_score: int = 8,
    resume_from: int = 0,
):
    """
    Process all images in input directory.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save edited images
        country: Target country
        max_iterations: Max iterations per image
        target_score: Target score to stop
        resume_from: Resume from this image index (0-based)
    """
    # Get all images
    image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
    images = sorted([
        f for f in input_dir.iterdir()
        if f.suffix.lower() in image_extensions
    ])
    
    total_images = len(images)
    logger.info(f"Found {total_images} images in {input_dir}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create pipeline (reuse for all images)
    pipeline = create_rag_enhanced_pipeline(
        country=country,
        output_dir=output_dir,
    )
    
    # Results tracking
    results = []
    
    for idx, image_path in enumerate(images):
        if idx < resume_from:
            logger.info(f"Skipping [{idx+1}/{total_images}] {image_path.name} (resume)")
            continue
            
        logger.info(f"\n{'='*70}")
        logger.info(f"PROCESSING [{idx+1}/{total_images}] {image_path.name}")
        logger.info(f"{'='*70}")
        
        # Generate prompt from filename
        prompt = parse_filename_to_prompt(image_path.name, country)
        logger.info(f"Generated prompt: {prompt}")
        
        # Create image-specific output directory
        image_output_dir = output_dir / image_path.stem
        image_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy original image to output directory
        import shutil
        original_copy_path = image_output_dir / f"original{image_path.suffix}"
        shutil.copy2(image_path, original_copy_path)
        logger.info(f"Copied original: {original_copy_path.name}")
        
        # Update pipeline output directory
        pipeline.output_dir = image_output_dir
        
        try:
            # Run pipeline (now returns initial_score as well)
            final_image, history, initial_score = pipeline.run(
                image_path=image_path,
                naive_prompt=prompt,
                country=country,
                max_iterations=max_iterations,
                target_score=target_score,
            )
            
            # Extract reference info from saved history.json
            import json
            history_path = image_output_dir / "history.json"
            reference_images_used = []
            if history_path.exists():
                try:
                    with open(history_path, "r", encoding="utf-8") as hf:
                        history_data = json.load(hf)
                    for entry in history_data:
                        ref_img = entry.get("reference_image")
                        ref_sim = entry.get("reference_similarity")
                        if ref_img:
                            reference_images_used.append({
                                "iteration": entry.get("iteration"),
                                "reference_image": ref_img,
                                "similarity": ref_sim,
                            })
                except Exception as he:
                    logger.warning(f"Failed to read history.json: {he}")
            
            # Record result with reference info AND initial score
            final_score = history[-1].overall_score if history else initial_score
            results.append({
                "image": image_path.name,
                "prompt": prompt,
                "final_image": str(final_image),
                "iterations": len(history),
                "initial_score": initial_score,  # NEW: Initial VLM score
                "final_score": final_score,
                "score_improvement": final_score - initial_score,  # NEW: How much improved
                "reference_used": len(reference_images_used) > 0,
                "reference_count": len(reference_images_used),
                "references": reference_images_used,
                "status": "success",
            })
            
            logger.info(f"✓ Completed: {image_path.name} → Initial: {initial_score}/10, Final: {final_score}/10 (+{final_score - initial_score}), References: {len(reference_images_used)}")
            
        except Exception as e:
            logger.error(f"✗ Failed: {image_path.name} - {e}")
            results.append({
                "image": image_path.name,
                "prompt": prompt,
                "final_image": None,
                "iterations": 0,
                "initial_score": 0,
                "final_score": 0,
                "score_improvement": 0,
                "reference_used": False,
                "reference_count": 0,
                "references": [],
                "status": f"error: {e}",
            })
    
    # Save summary
    summary_path = output_dir / "batch_summary.json"
    import json
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "total_images": total_images,
            "processed": len(results),
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    
    # Print summary
    successful = sum(1 for r in results if r["status"] == "success")
    print(f"\n{'='*70}")
    print("BATCH PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"Total: {total_images}, Processed: {len(results)}, Success: {successful}")
    print(f"Summary saved to: {summary_path}")
    print(f"{'='*70}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Batch edit selected bias images")
    parser.add_argument(
        "--input-dir",
        type=str,
        default="/home/gpu_02/selected_bias_image/Korea",
        help="Input directory with images",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: ccub2-agent/outputs/selected_bias_image)",
    )
    parser.add_argument("--country", type=str, default="korea", help="Target country")
    parser.add_argument("--max-iter", type=int, default=3, help="Max iterations per image")
    parser.add_argument("--target-score", type=int, default=8, help="Target score")
    parser.add_argument("--resume-from", type=int, default=0, help="Resume from image index")
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / "selected_bias_image"
    
    if not input_dir.exists():
        print(f"Error: Input directory not found: {input_dir}")
        sys.exit(1)
    
    batch_edit_images(
        input_dir=input_dir,
        output_dir=output_dir,
        country=args.country,
        max_iterations=args.max_iter,
        target_score=args.target_score,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    main()
