# downloader.py
import os
import yt_dlp

def download_video(url, out_basename="video"):
    """
    Downloads bestvideo+bestaudio, merges to mp4 (requires ffmpeg).
    Returns the actual downloaded file path.
    """
    out_template = out_basename + ".%(ext)s"
    ydl_opts = {
        "format": "bestvideo+bestaudio/best",
        "outtmpl": out_template,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        # Ensure we don't reuse stale file
        "overwrites": True,
        "nopart": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        # prepare_filename gives a value like "video.mp4"
        path = ydl.prepare_filename(info)
    # If merged to mp4, ensure final path ends with .mp4
    if not os.path.exists(path):
        # try with .mp4
        alt = out_basename + ".mp4"
        if os.path.exists(alt):
            return alt
    return path
