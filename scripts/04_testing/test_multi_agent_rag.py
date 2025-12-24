#!/usr/bin/env python3
"""
Test script for RAG-Enhanced Multi-Agent Pipeline.

This pipeline uses CLIP to retrieve similar cultural reference images
and passes them to the image editor for better cultural accuracy.
"""

import sys
import argparse
import logging
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser(description="Test RAG-Enhanced Multi-Agent Pipeline")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--prompt", type=str, required=True, help="Editing prompt")
    parser.add_argument("--country", type=str, default="korea", help="Target country")
    parser.add_argument("--max-iter", type=int, default=3, help="Max iterations")
    parser.add_argument("--target-score", type=int, default=8, help="Target score to stop")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("RAG-ENHANCED MULTI-AGENT PIPELINE TEST")
    print("=" * 70)
    print(f"Image: {args.image}")
    print(f"Prompt: {args.prompt}")
    print(f"Country: {args.country}")
    print(f"Max Iterations: {args.max_iter}")
    print(f"CLIP Index: data/clip_index/{args.country}")
    print("=" * 70 + "\n")

    # Create pipeline
    pipeline = create_rag_enhanced_pipeline(
        country=args.country,
        output_dir=PROJECT_ROOT / "outputs" / "multi_agent_rag",
    )

    # Run pipeline
    final_image, history = pipeline.run(
        image_path=Path(args.image),
        naive_prompt=args.prompt,
        country=args.country,
        max_iterations=args.max_iter,
        target_score=args.target_score,
    )

    # Print summary
    print("\n" + "=" * 70)
    print("WORKFLOW COMPLETE (RAG-Enhanced)")
    print("=" * 70)
    print(f"Final Image: {final_image}")
    print(f"Total Iterations: {len(history)}")

    for h in history:
        print(f"\n[Iteration {h.iteration}]")
        print(f"  Overall Score: {h.overall_score}/10")
        print(f"  Issues: {len(h.issues)}")
        for issue in h.issues[:3]:
            desc = issue.get("description", "")[:60]
            print(f"    - [{issue.get('category', 'unknown')}] {desc}...")
        if h.synthesized_prompt:
            print(f"  Synthesized: {h.synthesized_prompt[:80]}...")

    print(f"\nHistory saved to: {pipeline.output_dir / 'history.json'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
