# PetCard AI service

Makes a "face print" (384 numbers) from a pet photo with DINOv2-small (Apache-2.0) on ONNX Runtime. No training and no GPU needed.

## Run locally
    pip install -r requirements.txt
    python download_model.py
    AI_SERVICE_KEY=change-me python app.py        # listens on :8000

## Deploy (Render / any Docker host)
Deploy this folder as a Docker web service. Set `AI_SERVICE_KEY` to a long random string. Needs about 512 MB RAM.
In the backend set `AI_SERVICE_URL=https://<this-service>` and the same `AI_SERVICE_KEY`.

## Check
    curl localhost:8000/health
    curl -X POST localhost:8000/embed -H "X-API-Key: change-me" -H "Content-Type: image/jpeg" --data-binary @dog.jpg
