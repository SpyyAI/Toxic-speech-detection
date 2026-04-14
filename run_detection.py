"""
Main entry point for Arabic Toxic Speech Detection
Run this script to process a video file
"""

import argparse
import json
from app.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Arabic Toxic Speech Detection from Video"
    )
    parser.add_argument(
        "video_path",
        type=str,
        help="Path to input video file (.mp4)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="medium",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: medium)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for offensive detection (default: 0.5)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for results (default: outputs)"
    )
    parser.add_argument(
        "--all-segments",
        action="store_true",
        help="Include all segments in output (not just offensive)"
    )
    
    args = parser.parse_args()
    
    # Run pipeline
    results = run_pipeline(
        video_path=args.video_path,
        whisper_model=args.model,
        confidence_threshold=args.threshold,
        output_dir=args.output_dir,
        include_all=args.all_segments
    )
    
    # Print summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"Video: {results['video']}")
    print(f"Total Segments: {results['total_segments']}")
    print(f"Offensive Segments: {results['offensive_count']}")
    print("\nOffensive Content Found:")
    print("-"*60)
    
    for r in results['results']:
        if r['label'] == 'OFFENSIVE':
            print(f"\n[{r['start']} - {r['end']}]")
            print(f"Text: {r['text']}")
            print(f"Confidence: {r['confidence']:.2%}")
            print(f"Severity: {r['severity']}")
            if r['toxic_words']:
                print(f"Toxic Words: {', '.join(r['toxic_words'])}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()








