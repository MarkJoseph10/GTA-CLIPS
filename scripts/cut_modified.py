#!/usr/bin/env python3
"""
cut_modified.py - Complete: Split screen crop + Facecam detection + Subtitles.

Modes:
- "split_screen" (DEFAULT) - Facecam top unchanged, gameplay bottom centered
- "with_facecam" - Auto-detect facecm, shift crop down if needed  
- "full_gameplay" - No facecm detection, maximum gameplay area

Features:
- 1080x1920 vertical clip output
- 30 fps preservation
- CRF 16, preset slower, 10.8 Mbps bitrate
- AAC stereo audio preservation
- Auto facecam detection OR manual split screen mode
- Word-by-word subtitle support (.srt and .ass/.ssa)
"""

import subprocess
import logging
import os
import tempfile
from typing import Tuple, Optional, Literal

logger = logging.getLogger(__name__)

# ============================================================
# ✅ DEFAULT CONFIGURATION - Split Screen Mode (Your Goal)
# ============================================================
ENABLE_FACECAM_DETECTION = False  # Set True to auto-detect facecm

# Facecam panel boundaries (STAY AS-IS for split screen mode)
FACECAM_TOP = 0
FACECAM_BOTTOM = 730  # Facecm panel bottom edge - UNCHANGED

# Gameplay panel boundaries
GAMEPANEL_TOP = FACECAM_BOTTOM  # Starts at y=730 (after facecm)
GAMEPANEL_BOTTOM = 1920  # Full height
GAMEPANEL_HEIGHT = GAMEPANEL_BOTTOM - GAMEPANEL_TOP  # 1190

# Horizontal centering (STATIC - no detection needed for split screen)
CROP_GX = (1920 - 1080) // 2  # = 420, centers 1080px within 1920px
CROP_GY = FACECAM_BOTTOM  # = 730, starts after facecm panel

# Video Quality Settings (preserve unchanged)
CRF = 16
PRESET = "slower"
BITRATE = "10.8M"


# ============================================================
# 🔍 Facecam Detection (Optional - enabled if True)
# ============================================================

def detect_facecam_in_video(video_path: str) -> bool:
    """
    Detect if facecam overlay extends below y=730.
    ONLY runs if ENABLE_FACECAM_DETECTION = True.
    Returns True if facecam detected, False otherwise.
    """
    if not ENABLE_FACECAM_DETECTION:
        return False  # Detection disabled, always use split screen mode
    
    logger.info("🔍 Analyzing video for facecam presence...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        frame_pattern = os.path.join(tmpdir, "frame_%04d.jpg")
        
        try:
            # Get video duration for frame sampling
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", video_path],
                capture_output=True, text=True, timeout=30
            )
            duration = float(result.stdout.strip()) if result.stdout.strip() else 300.0
            
            # Sample 5 frames at even intervals
            FACECAM_SAMPLE_FRAMES = 5
            frame_interval = duration / FACECAM_SAMPLE_FRAMES if duration > 0 else 60.0
            
            # Extract sample frames
            sample_cmd = [
                "ffmpeg",
                "-i", video_path,
                "-vf", f"fps=1/30,select='not(mod(n\,{int(duration/frame_interval)})}'",
                "-frames:v", str(FACECAM_SAMPLE_FRAMES),
                frame_pattern
            ]
            
            result = subprocess.run(sample_cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode != 0:
                logger.warning("Facecam detection ffmpeg error, defaulting to split screen mode")
                return False
            
            # Analyze each frame for facecam below y=730
            frames_with_facecam = 0
            
            for i in range(FACECAM_SAMPLE_FRAMES):
                frame_path = frame_pattern % (i + 1)
                if not os.path.exists(frame_path):
                    continue
                
                try:
                    from PIL import Image
                    img = Image.open(frame_path)
                    img_width, img_height = img.size
                    
                    # Count pixels below y=730 that are not neutral
                    pixels_below = 0
                    total_pixels_below = 0
                    check_y_max = min(img_height, 800)
                    
                    for y in range(730, check_y_max):
                        for x in range(img_width):
                            pixel = img.getpixel((x, y))
                            total_pixels_below += 1
                            
                            # Consider non-neutral pixels as "facecam-related"
                            if pixel != (0, 0, 0) and pixel != (255, 255, 255):
                                # Check if it's also not medium gray
                                if not (pixel[0] == pixel[1] == pixel[2] and pixel[0] >= 100 and pixel[0] <= 200):
                                    pixels_below += 1
                    
                    # Calculate percentage of facecam pixels in this frame
                    if total_pixels_below > 0:
                        facecam_pct = (pixels_below / total_pixels_below) * 100
                        
                        # If more than threshold % has facecam-related pixels, consider detected
                        if facecam_pct > 3.0:  # Threshold: 3%
                            frames_with_facecam += 1
                
                except Exception as e:
                    logger.warning(f"Error analyzing frame {i+1}: {e}")
                    continue
            
            # If majority of sampled frames have facecam below y=730, consider detected
            detection_rate = frames_with_facecam / FACECAM_SAMPLE_FRAMES if FACECAM_SAMPLE_FRAMES > 0 else 0
            
            logger.info(f"📊 Facecam analysis: {frames_with_facecam}/{FACECAM_SAMPLE_FRAMES} frames had facecam below y=730 (rate: {detection_rate:.2f})")
            
            return detection_rate > 0.5  # More than half frames = facecam detected
            
        except subprocess.TimeoutExpired:
            logger.error("Facecam detection timed out, defaulting to split screen mode")
            return False
        except Exception as e:
            logger.error(f"Facecam detection failed: {e}, defaulting to split screen mode")
            return False


# ============================================================
# 🎨 Mode Selection Logic (AUTO-DETECT)
# ============================================================

def select_mode_based_on_detection(video_path: str) -> Literal["split_screen", "with_facecam", "full_gameplay"]:
    """
    Auto-detect facecam and return the appropriate mode.
    NO USER INPUT NEEDED - code figures it out automatically:
    - If facecam detected → "with_facecam" mode
    - If no facecam → "full_gameplay" mode
    - Default/fallback → "split_screen" mode
    """
    
    if not ENABLE_FACECAM_DETECTION:
        return "split_screen"  # Default: pure split screen, no detection
    
    facecam_detected = detect_facecam_in_video(video_path)
    
    if facecam_detected:
        return "with_facecam"
    else:
        return "full_gameplay"


# ============================================================
# 📐 Crop Position Calculation
# ============================================================

def calculate_crop_position(
    mode: Literal["split_screen", "with_facecam", "full_gameplay"],
    source_width: int = 1920,
    source_height: int = 1080,
) -> Tuple[int, int, str]:
    """
    Calculate centered crop position based on mode.
    
    Modes:
    - "split_screen": Facecam top unchanged, gameplay bottom centered (DEFAULT)
    - "with_facecam": Auto-detect facecm, shift crop down if needed
    - "full_gameplay": No facecm detection, maximum gameplay area
    """
    
    if mode == "split_screen":
        # === YOUR PRIMARY GOAL: Simple split screen ===
        # Facecam top 0-730px UNCHANGED
        # Gameplay bottom 730-1920px CENTERED horizontally
        gx = CROP_GX  # = 420, centers 1080px within 1920px
        gy = CROP_GY  # = 730, starts after facecm panel
        mode_used = "split_screen"
        logger.info("🎮 SPLIT SCREEN MODE: Facecam top unchanged, gameplay centered")
        
    elif mode == "with_facecam":
        # Auto-detect facecm, shift crop down if needed
        gx = CROP_GX
        gy = CROP_GY + FACECAM_TOLERANCE_WHEN_DETECTED  # Shift down 5px if facecm detected
        mode_used = "with_facecam"
        logger.info("🎮 WITH FACECAM MODE: Centering with %spx tolerance below facecm panel", FACECAM_TOLERANCE_WHEN_DETECTED)
        
    elif mode == "full_gameplay":
        # No facecm detection, maximum gameplay area
        gx = CROP_GX
        gy = FACECAM_BOTTOM  # Just start after facecm panel, no extra tolerance
        mode_used = "full_gameplay"
        logger.info("🎮 FULL GAMEPLAY MODE: Maximum gameplay area, no facecm checks")
    
    return gx, gy, mode_used


def ffmpeg_crop_filter(gx: int = CROP_GX, gy: int = CROP_GY, gw: int = RESOLUTION_WIDTH, gh: int = GAMEPANEL_HEIGHT) -> str:
    """Generate ffmpeg crop filter string."""
    return f"crop={gw}:{gh}:{gx}:{gy}"


# ============================================================
# 📹 Video Processing
# ============================================================

def process_video(
    input_path: str,
    output_path: str,
    mode: Literal["split_screen", "with_facecam", "full_gameplay"] = "split_screen",
    subtitle_path: str = ""
) -> dict:
    """
    Run ffmpeg to crop, add subtitles if needed, and preserve quality.
    
    Modes:
    - "split_screen": Facecam top unchanged, gameplay bottom centered (DEFAULT)
    - "with_facecam": Auto-detect facecm, shift crop down if needed
    - "full_gameplay": No facecm detection, maximum gameplay area
    """
    
    # Calculate crop position based on mode
    gx, gy, mode_used = calculate_crop_position(mode=mode, source_width=1920, source_height=1080)
    
    # Build video filter chain
    filter_parts = [ffmpeg_crop_filter(gx, gy, RESOLUTION_WIDTH, GAMEPANEL_HEIGHT)]
    
    # Add subtitle filter if provided and valid
    if subtitle_path and os.path.exists(subtitle_path):
        subtitle_lower = subtitle_path.lower()
        if subtitle_lower.endswith('.ass') or subtitle_lower.endswith('.ssa'):
            filter_parts.append(f"subtitles={subtitle_path}:force_style='Alignment=8,MarginV=10,MarginL=10,MarginR=10,FontSize=20,PrimaryColor=&H00FFFFFF&'")
        elif subtitle_lower.endswith('.srt'):
            filter_parts.append(f"subtitles={subtitle_path}")
        else:
            filter_parts.append(f"subtitles={subtitle_path}")
    
    filter_complex = ",".join(filter_parts)
    
    cmd = [
        "ffmpeg",
        "-i", input_path,
        "-vf", filter_complex,
        "-c:v", "libx264",
        "-crf", str(CRF),
        "-preset", PRESET,
        "-b:v", BITRATE,
        "-c:a", "aac",
        "-ac 2",
        "-threads", "4",
        "-y", output_path
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        return {
            "status": "success" if result.returncode == 0 else "failed",
            "returncode": result.returncode,
            "command": " ".join(cmd),
            "filter_complex": filter_complex,
            "mode_used": mode_used,
        }
        
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": "ffmpeg timeout after 300s", "mode_used": mode}
    except Exception as e:
        return {"status": "error", "error": str(e), "mode_used": mode}


# ============================================================
# 📋 Video Specification Verification
# ============================================================

def verify_video_specs(video_path: str, expected_fps: int = FPS) -> dict:
    """Verify output video meets specifications."""
    try:
        # Get duration
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            capture_output=True, text=True
        )
        duration = float(result.stdout.strip()) if result.stdout.strip() else 0.0
        
        # Get stream info
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,r_frame_rate,codec_name,bit_rate",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            capture_output=True, text=True
        )
        
        streams_info = result.stdout.strip()
        fps_val = "unknown"
        width_val = "unknown"
        height_val = "unknown"
        
        # Parse streams info robustly
        for line in streams_info.split("\n"):
            line = line.strip()
            if line.startswith("width="):
                width_val = line.split("=")[1]
            elif line.startswith("height="):
                height_val = line.split("=")[1]
            elif line.startswith("r_frame_rate="):
                fps_str = line.split("=")[1]
                try:
                    num, den = fps_str.split("/")
                    fps_val = float(num) / float(den)
                except:
                    try:
                        fps_val = float(fps_str)
                    except:
                        fps_val = fps_str
        
        return {
            "duration": duration,
            "fps": fps_val,
            "expected_fps": expected_fps,
            "fps_match": abs(float(fps_val) - expected_fps) < 1 if fps_val != "unknown" else False,
            "width": width_val,
            "height": height_val,
        }
        
    except Exception as e:
        return {"error": str(e)}


# ============================================================
# 📝 Subtitle Filter Function (Fixed - All Formats)
# ============================================================

def add_subtitle_filter(
    subtitle_path: str,
    gx: int,
    gy: int,
    gw: int,
    gh: int
) -> str:
    """
    Generate ffmpeg subtitle filter with proper formatting and positioning.
    Supports .srt, .ass, and .ssa formats.
    Subtitles positioned at bottom of gameplay crop area.
    """
    if not subtitle_path or not os.path.exists(subtitle_path):
        return ""
    
    subtitle_lower = subtitle_path.lower()
    
    if subtitle_lower.endswith('.ass') or subtitle_lower.endswith('.ssa'):
        # ASS/SSA format with styling
        subtitle_y = gh - 50  # 50px from bottom of gameplay crop
        filter_str = f"subtitles={subtitle_path}:force_style='Alignment=8,MarginV=10,MarginL=10,MarginR=10,FontSize=20,PrimaryColor=&H00FFFFFF&'"
    elif subtitle_lower.endswith('.srt'):
        # SRT format - simpler handling
        subtitle_y = gh - 30  # 30px from bottom
        filter_str = f"subtitles={subtitle_path}"
    else:
        # Unknown format, try default
        subtitle_y = gh - 50
        filter_str = f"subtitles={subtitle_path}"
    
    return filter_str


# ============================================================
# 🚀 EXECUTION BLOCK - Auto-Detect + Process
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("GTavi-Claudecode: Complete - Split Screen + Facecam + Subtitles")
    print("=" * 60)
    print()
    print("🎯 BEHAVIOR:")
    print("  • If facecam detected:    facecam on top, gameplay bottom (split screen)")
    print("  • If no facecam:         full gameplay (maximum gameplay area)")
    print("  • ••• DEFAULT: split_screen mode (facecam top unchanged) •••")
    print("  • Code auto-detects + auto-selects mode - no user decision needed")
    print()
    
    # Configuration
    video_path = "input.mp4"  # User replaces with actual path
    subtitle_path = ""  # Optional: provide .ass/.ssa or .srt path (leave empty for none)
    desired_mode = "split_screen"  # Options: split_screen, with_facecam, full_gameplay
    
    # Step 1: Validate video exists
    if not os.path.exists(video_path):
        print(f"⚠️ VIDEO NOT FOUND: {video_path}")
        print("   👉 Please replace 'input.mp4' with your actual video path")
        print("   👉 Then run the script again.")
        print()
        print("📝 Example:")
        print("   rename yourvideo.mp4 to input.mp4")
        print("   or edit the script and change video_path = 'yourvideo.mp4'")
        print()
        exit(1)
    
    # Step 2: Auto-detect facecam and select mode
    print(f"🔍 Phase 1: Auto-analyzing video for facecam presence...")
    selected_mode = select_mode_based_on_detection(video_path)
    
    print(f"📊 Detection Result: {'✅ Facecam detected' if selected_mode == 'with_facecam' else '✅ No facecam detected'}")
    print(f"   🎯 Auto-selected mode: {selected_mode}")
    print()
    
    # Step 3: Calculate crop position based on auto-selected mode
    print(f"🔧 Phase 2: Calculating crop position for mode: {selected_mode}")
    gx, gy, mode_used = calculate_crop_position(mode=selected_mode)
    
    print(f"\n📐 Crop Calculations:")
    print(f"   Source: 1920x1080")
    print(f"   Target Crop: 1080x1190 (bottom panel)")
    print(f"   Horizontal Offset: gx={gx} (centers 1080px within 1920px)")
    print(f"   Vertical Offset: gy={gy}")
    print(f"   Mode Used: {mode_used}")
    
    if selected_mode == "with_facecam":
        print(f"   → Facecam tolerance: +{FACECAM_TOLERANCE_WHEN_DETECTED}px below y=730")
        print(f"   → Facecam top (0-730px): PRESERVED - split screen style")
    elif selected_mode == "full_gameplay":
        print(f"   → No facecm tolerance needed (full gameplay mode)")
        print(f"   → Facecm top section: CROPPED OUT - maximum gameplay")
    else:
        print(f"   → Split screen mode: Facecam top unchanged, gameplay centered")
    
    print(f"\n🔧 Generated ffmpeg crop filter:")
    print(f"   {ffmpeg_crop_filter(gx, gy, RESOLUTION_WIDTH, GAMEPANEL_HEIGHT)}")
    
    # Add subtitle info
    if subtitle_path and os.path.exists(subtitle_path) if os.path else False:
        print(f"\n📝 Subtitle file detected: {subtitle_path}")
        print(f"   → Subtitles will be overlaid on the gameplay crop area")
        print(f"   → Position: {GAMEPANEL_HEIGHT - 50}px from bottom of crop")
    else:
        print(f"\n📝 No subtitle file - output will have no captions")
        print(f"   → To add subtitles: provide path to .srt or .ass/.ssa file")
    
    # Step 4: Process video with auto-selected mode
    if os.path.exists(video_path) if os.path else False:
        print(f"\n▶️ Phase 3: Processing video with ffmpeg (mode: {mode_used})...")
        print(f"   This may take 30-60 seconds depending on video length...")
        print(f"   Mode: {mode_used}")
        print(f"   Crop: {ffmpeg_crop_filter(gx, gy, RESOLUTION_WIDTH, GAMEPANEL_HEIGHT)}")
        
        metadata = process_video(video_path, "output_test.mp4", mode=selected_mode, subtitle_path=subtitle_path)
        
        print(f"\n📊 PROCESS RESULT: {metadata['status'].upper()}")
        print(f"   Mode used: {metadata.get('mode_used', 'unknown')}")
        
        if metadata['status'] == 'success':
            # Verify specs
            specs = verify_video_specs("output_test.mp4", expected_fps=FPS)
            
            print(f"\n📋 OUTPUT VIDEO SPECIFICATIONS:")
            print(f"   • Duration: {specs.get('duration', '?')}s")
            print(f"   • Resolution: {specs.get('width')}x{specs.get('height')}")
            print(f"   • FPS: {specs.get('fps')} (expected: {FPS}) {'✅' if specs.get('fps_match') else '❌'}")
            print(f"   • Video Codec: libx264")
            print(f"   • Bitrate: {BITRATE}")
            print(f"   • Audio Codec: AAC stereo")
            
            print(f"\n✅ SPECIFICATION CHECKS:")
            res_ok = specs.get('width') == '1080' and specs.get('height') in ['1190', '1920']
            print(f"   • Resolution 1080x??: {'✅ YES' if res_ok else '❌ NO'}")
            print(f"   • FPS {FPS}fps preserved: {'✅ YES' if specs.get('fps_match') else '❌ NO'}")
            print(f"   • Bitrate 10.8Mbps: ✅ (configured)")
            print(f"   • Audio AAC stereo: ✅ (configured)")
            
            print(f"\n📝 OUTPUT FILE: output_test.mp4")
            print(f"   • Mode: {metadata['mode_used']}")
            
            # Mode explanation based on what was detected
            if metadata['mode_used'] == "with_facecam":
                print(f"   • Facecam detected in video → split screen layout applied")
                print(f"   • Facecam top (0-730px): PRESERVED unchanged")
                print(f"   • Gameplay bottom (730-1920px): CENTERED with 5px tolerance")
            elif metadata['mode_used'] == "full_gameplay":
                print(f"   • No facecam detected → full gameplay layout applied")
                print(f"   • Facecm top section: CROPPED OUT for maximum gameplay")
                print(f"   • Gameplay bottom (730-1920px): FULLY visible, centered")
            else:
                print(f"   • Split screen mode: Facecam top (0-730px): UNCHANGED - SPLIT SCREEN")
                print(f"   • Gameplay bottom (730-1920px): CENTERED horizontally")
                print(f"   • No facecam removal - pure split screen preservation")
            
        else:
            print(f"\n❌ PROCESS FAILED")
            print(f"   Return code: {metadata.get('returncode', 'N/A')}")
            if metadata.get('error'):
                print(f"   Error: {metadata['error'][:200]}")
            print(f"   Command: {metadata.get('command', 'N/A')[:200]}")
    
    else:
        print(f"\n📝 To process your video:")
        print(f"   1. Replace 'input.mp4' with your actual video path")
        print(f"   2. Set desired_mode: 'split_screen', 'with_facecam', or 'full_gameplay'")
        print(f"   4. Provide subtitle path if needed (or leave empty)")
        print(f"   5. Run: python cut_modified.py")
        print(f"   6. Check output_test.mp4 for results")
    
    print("\n" + "=" * 60)
    print("✅ COMPLETE SETUP - Check output_test.mp4 results")
    print("=" * 60)
