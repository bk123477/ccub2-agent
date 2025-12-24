#!/usr/bin/env python
"""
Test script for Dynamic Multi-Agent Image Editing System.

Usage:
    conda activate ccub2agent
    python scripts/04_testing/test_multi_agent_system.py \
        --image /path/to/image.png \
        --prompt "Make it more Korean" \
        --country korea
"""

import sys
import argparse
import logging
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ccub2_agent.modules.multi_agent_system import create_multi_agent_pipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Dynamic Multi-Agent Image Editing System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/04_testing/test_multi_agent_system.py \\
        --image /home/gpu_02/selected_bias_image/Korea/flux_korea_fashion_clothing_traditional.png \\
        --prompt "Change the clothing to represent Korea's traditional clothing." \\
        --country korea
        """
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Absolute path to the image to edit",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Naive editing prompt (what you want to change)",
    )
    parser.add_argument(
        "--country",
        type=str,
        default="korea",
        help="Target country for cultural accuracy (default: korea)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="Maximum editing iterations (default: 3)",
    )
    parser.add_argument(
        "--target-score",
        type=int,
        default=8,
        help="Target score to stop (default: 8)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: outputs/multi_agent)",
    )
    parser.add_argument(
        "--vlm-model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="VLM model name",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="openai/gpt-oss-20b",
        help="LLM model name for expert agents",
    )

    args = parser.parse_args()

    # Validate image path
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        sys.exit(1)

    # Determine output directory
    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / "multi_agent"

    print("=" * 70)
    print("DYNAMIC MULTI-AGENT IMAGE EDITING SYSTEM")
    print("(Sequential Model Loading - Only 1 model on GPU at a time)")
    print("=" * 70)
    print(f"Image: {image_path}")
    print(f"Prompt: {args.prompt}")
    print(f"Country: {args.country}")
    print(f"Max Iterations: {args.max_iterations}")
    print(f"Target Score: {args.target_score}")
    print(f"Output: {output_dir}")
    print("=" * 70)
    print()

    # Create pipeline (models are NOT loaded yet - lazy loading)
    logger.info("Creating Multi-Agent Pipeline...")
    pipeline = create_multi_agent_pipeline(
        country=args.country,
        output_dir=output_dir,
        vlm_model=args.vlm_model,
        llm_model=args.llm_model,
    )

    # Run pipeline
    logger.info("Starting Multi-Agent Workflow...")
    final_image, history = pipeline.run(
        image_path=image_path,
        naive_prompt=args.prompt,
        country=args.country,
        max_iterations=args.max_iterations,
        target_score=args.target_score,
    )

    # Print summary
    print()
    print("=" * 70)
    print("WORKFLOW COMPLETE")
    print("=" * 70)
    print(f"Final Image: {final_image}")
    print(f"Total Iterations: {len(history)}")
    print()

    for h in history:
        print(f"[Iteration {h.iteration}]")
        print(f"  Overall Score: {h.overall_score}/10")
        print(f"  Issues: {len(h.issues)}")
        for issue in h.issues:
            print(f"    - [{issue['category']}] {issue['description'][:60]}...")
        if h.synthesized_prompt:
            print(f"  Synthesized: {h.synthesized_prompt[:80]}...")
        print()

    print(f"History saved to: {output_dir / 'history.json'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
