#!/usr/bin/env python3
"""
Auto-dispatcher for moments extraction.
- Short videos (<30 min): uses moments.py (single-pass, faster)
- Long videos (≥30 min): uses moments_resumable.py (chunked, resumable, lower memory)
"""
import os
import sys
import subprocess
import argparse

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

def get_video_duration(video_path: str) -> float:
    """Get video duration in seconds using ffprobe."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            capture_output=True, text=True, timeout=30
        )
        return float(result.stdout.strip())
    except Exception:
        return 0.0

def main():
    parser = argparse.ArgumentParser(description="Auto moments extractor")
    parser.add_argument("video", help="Input video file")
    parser.add_argument("--threshold", type=int, default=1800, 
                       help="Duration threshold in seconds (default: 1800 = 30 min)")
    parser.add_argument("--chunk", type=int, default=180,
                       help="Chunk size for resumable mode in seconds (default: 180)")
    parser.add_argument(*sys.argv[1:], help=argparse.SUPPRESS)  # pass through
    
    args, unknown = parser.parse_known_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video not found: {args.video}", file=sys.stderr)
        sys.exit(1)
    
    duration = get_video_duration(args.video)
    if duration <= 0:
        print("Warning: Could not detect duration, defaulting to resumable mode", file=sys.stderr)
        use_resumable = True
    else:
        use_resumable = duration >= args.threshold
        print(f"Video duration: {duration:.0f}s ({duration/60:.1f} min) → "
              f"{'moments_resumable.py' if use_resumable else 'moments.py'}")
    
    script = "moments_resumable.py" if use_resumable else "moments.py"
    script_path = os.path.join(SCRIPTS_DIR, script)
    
    if not os.path.exists(script_path):
        print(f"Error: {script} not found at {script_path}", file=sys.stderr)
        sys.exit(1)
    
    # Pass all remaining args to the chosen script
    cmd = [sys.executable, script_path, args.video] + unknown
    if use_resumable:
        cmd += ["--chunk", str(args.chunk)]
    
    os.execv(sys.executable, cmd)

if __name__ == "__main__":
    main()
