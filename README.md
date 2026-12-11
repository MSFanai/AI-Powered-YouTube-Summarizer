# AI-Powered YouTube Content Summarization with Diagram Recognition and Interactive Querying

A Python-based multimodal AI application that transforms educational YouTube videos into structured summaries, key takeaways, transcript-grounded conversations, and relevant visual diagrams.

Originally developed as a collaborative undergraduate Computer Engineering project at Vishwakarma Institute of Technology, Pune (2025–2026), this repository contains an enhanced portfolio implementation.

## Overview

Educational videos often contain lengthy explanations and important visual information that can be time-consuming to review. This application combines speech recognition, natural language processing, generative AI, retrieval-augmented generation (RAG), and computer vision to provide an interactive learning experience.

Users can summarize videos, extract relevant educational diagrams, and ask questions grounded in the video transcript through a unified Streamlit interface.

## Features

- YouTube video downloading and audio extraction using yt-dlp and FFmpeg.
- Local speech-to-text transcription using OpenAI Whisper.
- AI-powered abstractive summarization and key takeaway generation using GPT-4o-mini.
- Retrieval-augmented generation (RAG) for video-specific question answering.
- Context-aware follow-up questions and conversational memory.
- Expandable transcript excerpts with source citations.
- Evidence-based answer review and citation validation.
- Content-aware diagram and slide extraction using GPT-4o-mini vision and OpenCV.
- Semantic and local duplicate image filtering.
- Cross-batch visual comparison and best-frame selection.
- Local computer vision fallback.
- Interactive Streamlit interface with persistent results during follow-up questions.

## System Architecture

```mermaid
flowchart TD
    A[YouTube URL] --> B[yt-dlp]
    B --> C[FFmpeg audio extraction]
    B --> D[OpenCV frame sampling]
    C --> E[Whisper transcription]
    E --> F[GPT-4o-mini summarization]
    E --> G[LangChain chunking]
    G --> H[Sentence Transformer embeddings]
    H --> I[FAISS index]
    Q[User question and recent conversation] --> I
    I --> J[GPT-4o-mini grounded answer]
    J --> K[Evidence review and citation validation]
    D --> L[Vision-based educational panel selection]
    L --> M[Cross-batch duplicate comparison and cropping]
    D -. Local fallback .-> N[OpenCV structural filtering]
    F --> U[Streamlit dashboard]
    K --> U
    M --> U
    N --> U
```

## Technology Stack

| Component | Technology |
| --- | --- |
| Programming Language | Python |
| User Interface | Streamlit |
| Video Downloading | yt-dlp |
| Audio Processing | FFmpeg |
| Speech Recognition | OpenAI Whisper |
| Generative AI | GPT-4o-mini |
| Natural Language Processing | LangChain Text Splitters |
| Text Embeddings | Sentence Transformers |
| Vector Search | FAISS CPU |
| Computer Vision | OpenCV |
| Image Processing | NumPy, Pillow, scikit-image |
| Testing | unittest |
| Version Control | Git and GitHub |

## Application Demonstration

### 1. Video Processing Pipeline

The application downloads the video, extracts its audio, generates a transcript and summary, and identifies relevant educational visual content.

![Video processing](screenshots/01_processing_01.png)

![Completed processing pipeline](screenshots/01_processing_02.png)

### 2. AI-Generated Summary and Key Takeaways

The transcript is processed using GPT-4o-mini to generate a concise summary and structured key takeaways.

![Summary and key takeaways](screenshots/02_summary.png)

### 3. Interactive Question Answering

The RAG-based question-answering system retrieves relevant transcript excerpts and generates contextual responses with source citations. Users can ask multiple questions and inspect the retrieved evidence.

![Interactive question answering](screenshots/03_qa_01.png)

![Additional question and answer](screenshots/03_qa_02.png)

![Retrieved transcript excerpts](screenshots/03_qa_03.png)

### 4. Diagram Recognition and Extraction

The visual processing pipeline identifies educational diagrams and slides while reducing redundant and irrelevant frames through semantic and local filtering.

![Extracted diagrams](screenshots/04_diagrams_01.png)

![Additional extracted diagrams](screenshots/04_diagrams_02.png)

## Installation and Setup

### Prerequisites

- Python 3.10 or 3.11 (recommended)
- FFmpeg installed and available on PATH
- Git
- Internet connection
- OpenAI API key with available credits

### Clone the repository

```powershell
git clone https://github.com/MSFanai/AI-Powered-YouTube-Summarizer.git
cd AI-Powered-YouTube-Summarizer
```

### Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Verify FFmpeg installation

```powershell
ffmpeg -version
```

### Configure the OpenAI API key

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
```

The API key is stored in an environment variable rather than hardcoded into the source code. Never commit or publicly share API credentials.

### Run the application

```powershell
python -m streamlit run app.py
```

Open the following URL if the browser does not launch automatically:

http://localhost:8501

Press `Ctrl+C` in the terminal to stop the application.

The first execution may download the Whisper and Sentence Transformer model weights.

For subsequent executions, activate the existing virtual environment, configure the API key, and launch the application.

## Usage

1. Enter a YouTube URL for content you are authorized to process.
2. Select **Run pipeline**.
3. Review the generated summary and key takeaways.
4. Ask questions about the processed video.
5. Expand **Retrieved transcript excerpts** to inspect the supporting evidence.
6. Review the extracted diagrams and educational slides.
7. Use **Clear conversation** to reset the question-answering history without deleting the summary.
8. Enter another URL to process a different video.

## Retrieval-Augmented Generation

The transcript is divided into overlapping text chunks and converted into embeddings using the following Sentence Transformer model:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

FAISS inner-product search retrieves relevant normalized embeddings. Recent conversation history is used to rewrite follow-up questions and improve contextual retrieval.

Literal-query retrieval and neighboring transcript chunks provide additional context. GPT-4o-mini generates and reviews answers against the retrieved evidence, while citation validation rejects references outside the retrieved excerpt IDs.

This approach helps reduce unsupported responses and improves the transparency of generated answers.

## Diagram Recognition and Duplicate Filtering

The visual pipeline samples video frames at intervals of up to 1.5 seconds when semantic screening is enabled.

GPT-4o-mini vision identifies relevant educational panels and compares candidates with previously retained frames across the video.

The system attempts to:

- Identify meaningful educational diagrams and slides.
- Reject irrelevant visual content.
- Remove exact and near-duplicate frames.
- Preserve meaningful changes in diagrams and annotations.
- Select higher-quality representative frames.

The local computer vision fallback uses structural image quality, contours, perceptual hashing, Structural Similarity Index (SSIM), and ORB/RANSAC feature matching.

## Configuration, Cost and Privacy

| Configuration | Description |
| --- | --- |
| `OPENAI_API_KEY` | Required for AI summarization and interactive Q&A |
| `DIAGRAM_VISION=1` | Enables cloud-based semantic visual screening |
| `DIAGRAM_VISION=0` | Uses local visual filtering instead |

To disable cloud-based visual screening:

```powershell
$env:DIAGRAM_VISION="0"
```

To enable it again:

```powershell
$env:DIAGRAM_VISION="1"
```

Whisper transcription and embedding generation run locally. Transcript content, user questions and sampled video images are sent to the OpenAI API when required.

Only process content that you are authorized to download, process and share.

OpenAI API usage is billed separately from ChatGPT subscriptions. Long videos, dense frame sampling, visual comparisons and answer review may increase processing time and API costs.

## Project Structure

```text
AI-Powered-YouTube-Summarizer/
├── app.py
├── downloader.py
├── audio_utils.py
├── extract_audio.py
├── transcribe_whisper.py
├── summarize_openai.py
├── rag_qa.py
├── extract_diagrams.py
├── visual_selector.py
├── filter_frames.py
├── requirements.txt
├── test_upgrade.py
├── test_diagram_vision.py
├── test_final.py
├── TEST_RESULTS.txt
├── screenshots/
│   ├── 01_processing_01.png
│   ├── 01_processing_02.png
│   ├── 02_summary.png
│   ├── 03_qa_01.png
│   ├── 03_qa_02.png
│   ├── 03_qa_03.png
│   ├── 04_diagrams_01.png
│   └── 04_diagrams_02.png
├── .gitignore
└── README.md
```

## Testing and Validation

Run the automated regression tests using:

```powershell
python -m unittest discover -v
```

The regression tests cover Python syntax, synthetic frame filtering, synthetic video extraction, mocked visual selection, local fallback, retrieval, follow-up questions, answer revision and invalid citation handling.

Refer to `TEST_RESULTS.txt` for the recorded offline verification results.

### Manual Functional Testing

The application was manually tested using educational videos covering concave mirrors, flowchart creation and graph theory.

| Functionality | Observed Result |
| --- | --- |
| Video downloading | Successful |
| Audio extraction | Successful |
| Whisper transcription | Successful |
| Summary generation | Successful |
| Key takeaway generation | Successful |
| Interactive Q&A | Working on tested questions |
| Transcript retrieval and citations | Working |
| Diagram extraction | Successful |
| Duplicate and irrelevant frame filtering | Significantly improved |

### Visual Filtering Comparison

| Test Video | Earlier Implementation | Enhanced Implementation | Image Count Reduction |
| --- | ---: | ---: | ---: |
| Concave Mirrors | 41 | 2 | 95.12% |
| Flowchart Creation | 68 | 3 | 95.59% |

The graph theory demonstration produced seven filtered visual candidates.

These results represent observations from individual test runs. Image count reduction is not a formal measure of diagram recognition accuracy, precision or recall.

## Known Limitations

- The application is intended for local, single-user execution rather than concurrent production deployment.
- Transcription errors and imperfect retrieval can affect summarization and question-answering quality.
- Evidence review reduces unsupported responses but does not guarantee factual correctness.
- Briefly displayed or partially obscured diagrams may be missed.
- Animated videos may occasionally produce incomplete or nearly blank transition frames.
- Semantic filtering may retain duplicate images or incorrectly merge distinct visual content.
- The local computer vision fallback is heuristic and may retain irrelevant frames.
- Dedicated OCR and person segmentation models are not implemented.
- Questions requiring exclusively visual information may not be answerable through transcript-based retrieval.
- API costs and processing time increase with video length and visual complexity.
- Generated videos, audio and frame directories consume local disk space.
- The portfolio implementation uses Streamlit, whereas the academic paper describes a Flask-based architecture.

## Future Improvements

- Timestamp-based answers and video navigation.
- OCR-assisted diagram understanding.
- Improved animation-transition and frame-quality detection.
- Presenter-aware diagram cropping.
- Multimodal retrieval combining transcript and visual information.
- Quantitative evaluation of summarization, retrieval and diagram extraction performance.
- Performance optimization for longer videos.

## Academic Background

This application builds on the academic work *AI-Driven Multimodal Summarizer: Integrating Transcript Processing and Visual Diagram Extraction from YouTube Videos*.

Originally developed as a collaborative undergraduate engineering project, the enhanced implementation extends the existing pipeline through transcript-grounded interactive querying, evidence review and refined visual content selection.

## Demonstration Video Attribution

The application screenshots use educational content from the following video:

- **Title:** Network Theory: 3 Graph Theory
- **Creator:** Complexity Academy
- **Original video:** https://www.youtube.com/watch?v=82zlRaRUsaY
- **License:** Creative Commons Attribution 3.0 Unported (CC BY 3.0)
- **License terms:** https://creativecommons.org/licenses/by/3.0/
- **Source and license information:** https://commons.wikimedia.org/wiki/File:Network_Theory-_3_Graph_Theory.webm

The screenshots contain selected video frames, generated summaries, transcribed excerpts and AI-generated responses for demonstrating the application's functionality. Video frames have been extracted and may have been cropped or resized during processing.

The original educational content remains attributed to its creator under the applicable Creative Commons license.

## Disclaimer

This project is intended for educational, research and portfolio demonstration purposes. Users are responsible for complying with applicable copyright requirements, platform terms and API usage policies. AI-generated outputs may contain inaccuracies and should be reviewed before use.