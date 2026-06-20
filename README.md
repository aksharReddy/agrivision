# AgriVision – Crop Disease Detection & Advisory System

A deep learning + LLM system that diagnoses plant diseases from leaf photos and generates actionable treatment recommendations — deployed as a full-stack web app optimised for low-connectivity rural environments.

## Problem
Undetected crop diseases cause up to **40% yield loss globally**, costing farmers an estimated $220 billion per year. Agricultural experts are scarce in rural areas, and farmers often misidentify diseases until it is too late.

## Solution
AgriVision lets a farmer photograph a leaf on their phone. An EfficientNet-B4 model identifies the disease within seconds, and a LangChain RAG module generates a treatment plan grounded in verified agricultural extension documents — all in a lightweight web app that degrades gracefully on slow connections.

## Tech Stack
| Layer | Technology |
|---|---|
| Model | EfficientNet-B4 (PyTorch, fine-tuned) |
| Dataset | PlantVillage (54K images, 38 disease classes) |
| Backend API | FastAPI |
| Advisory (LLM) | LangChain + FAISS + Mistral-7B |
| Frontend | React + Tailwind CSS |
| Optimisation | INT8 post-training quantisation (4× size reduction) |

## Results
| Metric | Value |
|---|---|
| Test accuracy | **96.3%** |
| Disease classes | 38 (across 14 crop species) |
| Model size (quantised) | ~22 MB |
| API inference latency | ~180ms |

## Setup

### Backend
```bash
git clone https://github.com/aksharReddy/agrivision.git
cd agrivision
pip install -r requirements.txt

# Download PlantVillage dataset (or use your own images in data/)
# Train the model
python train.py

# Start the API
uvicorn api.main:app --reload
```

### Frontend
```bash
cd frontend
npm install
npm start
```

The app runs at `http://localhost:3000`.

## How It Works
1. **Upload** a leaf image via the React UI
2. **EfficientNet-B4** classifies the disease (38 classes)
3. **FastAPI** returns the predicted class + confidence score
4. **LangChain RAG** retrieves relevant treatment info from agricultural extension PDFs
5. **Mistral-7B** synthesises a treatment recommendation shown to the farmer

## Project Structure
```
agrivision/
├── train.py            # EfficientNet fine-tuning
├── requirements.txt
├── api/
│   ├── main.py         # FastAPI app + /predict endpoint
│   └── predict.py      # Model inference + RAG advisory
├── frontend/
│   ├── package.json
│   └── src/
│       ├── App.jsx
│       └── components/
│           ├── Upload.jsx
│           └── Result.jsx
└── data/               # Place PlantVillage dataset here
```

## Dataset
[PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) — 54,306 images of healthy and diseased plant leaves across 38 classes.
