# ACE 2.4 backend (historical)

FastAPI service for the original ACE 2.4 Xception classifier, kept for comparison. **For current work, use [ACE Edge](../README.md).**

> On the external SDFVD set, ACE 2.4 scored 50% balanced accuracy and 0% fake recall. Its earlier near-99% development results do not carry over to new data.

## Run

The 256 MB model is stored in Git LFS. Use Python 3.11:

```bash
git lfs pull --include "ace-backend/model/*"
cd ace-backend
pip install -r requirements.txt
python main.py        # http://localhost:8000
```

## API

| Endpoint | Input | Response |
| --- | --- | --- |
| `GET /health` | none | `{"status": "ok", "model": "ACE 2.4"}` |
| `POST /predict/image` | multipart `file` | `{"label": "REAL", "confidence": 0.98}` |
| `POST /predict/video` | multipart `file` | as above, plus `frames_used` (up to 12) |

A file that cannot be decoded returns `400`.

The raw model score is high for **real** and low for **fake**. The API converts it, so `confidence` always refers to the returned `label`.
