# audio_utils.py
import subprocess
import shutil
import os

def extract_audio_from_video(video_path, out_audio="audio.wav", sample_rate=16000):
    """
    Extract mono wav at sample_rate using system ffmpeg.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found in PATH. Install ffmpeg and add to PATH.")
    cmd = [
        ffmpeg,
        "-y",
        "-i", video_path,
        "-vn",                # no video
        "-ac", "1",           # mono
        "-ar", str(sample_rate),
        "-f", "wav",
        out_audio
    ]
    subprocess.run(cmd, check=True)
    return out_audio
