# Fake News Detection

A Flask + React fake news detection project with text analysis, image OCR support, model persistence, and a frontend dashboard.

## Current Project Score

This project is now much closer to an `8/10` development baseline because it has:

- a working Flask API with safer JSON error handling
- frontend-to-backend integration through `/api` with Vite proxy support
- compatibility with both the legacy saved model and the improved detector format
- health reporting for model load status
- backend and frontend tests for the prediction request flow
- clearer setup documentation and dependency tracking

## Project Structure

- [app.py](/D:/fakenews/app.py) Flask API
- [fake_news_model.py](/D:/fakenews/fake_news_model.py) training/inference utilities
- [train_model.py](/D:/fakenews/train_model.py) model training script
- [requirements.txt](/D:/fakenews/requirements.txt) Python dependencies
- [veritas-beacon-ui](/D:/fakenews/veritas-beacon-ui) React frontend

## Backend Setup

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Start the backend:

```powershell
.\.venv\Scripts\python.exe app.py
```

The API runs at `http://localhost:5000`.

## Frontend Setup

From [veritas-beacon-ui](/D:/fakenews/veritas-beacon-ui):

```powershell
npm install
npm run dev
```

The frontend runs at `http://localhost:8080`.

By default the frontend uses `/api`, which works with the Vite proxy already configured in [vite.config.ts](/D:/fakenews/veritas-beacon-ui/vite.config.ts).

If you want to call Flask directly instead of using the proxy, create a `.env` file in `veritas-beacon-ui` with:

```env
VITE_API_BASE_URL=http://localhost:5000
```

## Training the Improved Model

Run:

```powershell
.\.venv\Scripts\python.exe train_model.py
```

This will:

- compare multiple classifiers
- choose the best model by F1-score
- build an ensemble
- save the detector to `model.pkl`
- write metrics to `results/model_metrics.json`

## API Endpoints

### `GET /api/health`

Returns API status plus model load information.

### `POST /api/predict`

Request:

```json
{
  "text": "news article content"
}
```

Response:

```json
{
  "prediction": "REAL",
  "confidence": 87.4,
  "explanation": "The ensemble found stronger evidence of factual reporting patterns than deceptive or sensational patterns.",
  "source": "text"
}
```

### `POST /api/predict-image`

Form-data with an `image` file.

## Tests

Backend:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Frontend:

```powershell
cd veritas-beacon-ui
npm test
```

## Notes

- If you see `Cannot reach the backend server`, make sure Flask is running on port `5000`.
- If the backend says the model is unavailable, run `train_model.py` first.
- The app can still use your older `model.pkl` and `vectorizer.pkl` while you transition to the improved detector format.
