# app.py
import os
import shutil
import uuid
import warnings
import streamlit as st
from downloader import download_video
from audio_utils import extract_audio_from_video
from transcribe_whisper import transcribe_local_whisper
from summarize_openai import summarize_text_long
from extract_diagrams import extract_diagrams_from_video
from rag_qa import TranscriptQA

st.set_page_config(page_title="YouTube Summarizer + Diagrams", layout="wide")
st.title("AI-Powered YouTube Content Summarization with Diagram Recognition and Interactive Querying")

for key, default in {"result": None, "qa_engine": None, "chat_history": []}.items():
    if key not in st.session_state:
        st.session_state[key] = default

url = st.text_input("Paste YouTube URL here (e.g. https://youtu.be/...)")

if st.button("Run pipeline"):
    if not url:
        st.error("Please enter a YouTube URL.")
    else:
        st.session_state.result = None
        st.session_state.qa_engine = None
        st.session_state.chat_history = []
        try:
            # Clean per-run artifacts to avoid stale results across different URLs
            for path in ["video.mp4", "audio.wav", "transcript.txt", "summary.txt"]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except Exception:
                        pass
            for dir_path in ["frames_raw", "frames", "frames_cropped"]:
                if os.path.isdir(dir_path):
                    try:
                        shutil.rmtree(dir_path)
                    except Exception:
                        pass
            with st.spinner("Downloading video (this may take time depending on video size)..."):
                video_path = download_video(url, out_basename="video")
            st.success(f"Downloaded video: {video_path}")

            with st.spinner("Extracting audio for transcription..."):
                audio_path = extract_audio_from_video(video_path, out_audio="audio.wav", sample_rate=16000)
            st.success(f"Audio extracted: {audio_path}")

            with st.spinner("Transcribing audio with local Whisper (this is CPU-heavy)..."):
                transcript = transcribe_local_whisper(audio_path, model_name="base")
            if not transcript or not transcript.strip():
                raise ValueError("No speech was transcribed. Try a video with audible narration.")
            st.success("Transcription complete (saved to transcript.txt)")

            with st.spinner("Summarizing transcript with OpenAI..."):
                summary = summarize_text_long(transcript)
            st.success("Summary complete (saved to summary.txt)")

            with st.spinner("Extracting diagram regions from the video..."):
                # Use unique dirs per run to avoid caching
                run_id = uuid.uuid4().hex[:12]
                tmp_dir = f"frames_raw_{run_id}"
                out_dir = f"frames_{run_id}"
                diagrams = extract_diagrams_from_video(video_path,
                                                      tmp_frames_dir=tmp_dir,
                                                      out_dir=out_dir,
                                                      interval_seconds=3)
            st.success(f"Extracted {len(diagrams)} diagram images (in ./{out_dir})")

            st.session_state.result = {
                "url": url, "summary": summary, "transcript": transcript,
                "diagrams": diagrams,
            }

        except Exception as e:
            st.error(f"Pipeline error: {e}")

# Results are outside the run button so they survive Streamlit reruns.
result = st.session_state.result
if result is not None:
    if url.strip() != result["url"].strip():
        st.info("Showing the previous processed video. Run the pipeline to switch videos.")
    st.subheader("📝 Summary")
    st.write(result["summary"])

    st.subheader("💬 Ask questions about this video")
    st.caption("Answers use retrieved transcript excerpts, not external knowledge. "
               "Follow-up questions are supported.")
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("evidence"):
                with st.expander("Retrieved transcript excerpts"):
                    for e in message["evidence"]:
                        st.markdown(f"**Excerpt [{e['id']}]**")
                        st.write(e["text"])

    with st.form("video_question", clear_on_submit=True):
        question = st.text_input("Your question", placeholder="Ask anything about the processed video...")
        submitted = st.form_submit_button("Ask")
    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Retrieving transcript context and generating an answer..."):
                    if st.session_state.qa_engine is None:
                        st.session_state.qa_engine = TranscriptQA(result["transcript"])
                    answer, evidence = st.session_state.qa_engine.answer(
                        question, st.session_state.chat_history
                    )
                st.session_state.chat_history.extend([
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer, "evidence": evidence},
                ])
                st.rerun()
            except Exception as e:
                st.error(f"Q&A error: {e}")
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()

    st.subheader("🖼 Cropped Diagrams / Slides")
    st.caption(f"{len(result['diagrams'])} filtered diagram candidates. "
               "Semantic and local filtering may still miss duplicates.")
    if not result["diagrams"]:
        st.info("No sufficiently clear diagram candidates were detected.")
    cols = st.columns(3)
    for i, img_path in enumerate(result["diagrams"]):
        if os.path.isfile(img_path):
            cols[i % 3].image(img_path, use_container_width=True,
                              caption=os.path.basename(img_path))
