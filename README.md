# Complaint Auto-Routing System (Offline ML)

## Architecture Decisions
- **Multilingual Support**: Uses `paraphrase-multilingual-MiniLM-L12-v2` for dense vector embeddings, allowing the system to understand English, Hindi, and Spanish complaints.
- **Audio Processing**: Implements local transcription via `OpenAI Whisper`.
- [cite_start]**Vector Search**: Uses `FAISS` for high-speed similarity search of past complaints[cite: 20].

## Evaluation Metrics
Based on the trained model:
- **Priority Classifier F1-Score**: 0.3422
- **ETA Regressor MAE**: 0.8516 days
- **ETA Regressor R²**: 0.7563