# Example API requests

The FastAPI server is started with:

```bash
python app.py
```

Then the Swagger UI is available at http://127.0.0.1:8000/docs

## Health check

```bash
curl http://127.0.0.1:8000/health
```

## Single prediction

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/predict_request.json
```

## Batch prediction

```bash
curl -X POST http://127.0.0.1:8000/predict-batch \
  -H "Content-Type: application/json" \
  -d @examples/batch_request.json
```
