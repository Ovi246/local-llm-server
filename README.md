# FLUX Image Generation Server

This project exposes the Hugging Face FLUX.1 model as a REST API server that can be accessed locally or publicly via ngrok.

## Features

- Runs the FLUX.1-schnell model for fast image generation
- Exposes REST API endpoints for image generation
- Can be exposed publicly using ngrok
- Lightweight Flask server

## Requirements

- Python 3.8+
- GPU recommended (but not required)
- At least 16GB RAM recommended

## Installation

```bash
pip install torch diffusers transformers accelerate flask pillow pyngrok requests
```

## Usage

### Run Locally

```bash
python flux_server.py
```

### Run with Public Access via Ngrok

```bash
python flux_server.py --ngrok
```

### Custom Port

```bash
python flux_server.py --port 8080 --ngrok
```

## API Endpoints

- `GET /health` - Health check endpoint
- `POST /generate` - Generate images from prompts

### Generate Endpoint

Send a POST request to `/generate` with JSON payload:

```json
{
  "prompt": "a beautiful sunset over the mountains",
  "steps": 4
}
```

Returns: PNG image data

## Example Client Usage

```python
import requests

response = requests.post(
    "http://localhost:5000/generate",
    json={"prompt": "a cyberpunk cityscape", "steps": 4}
)

if response.status_code == 200:
    with open("image.png", "wb") as f:
        f.write(response.content)
```

## Notes

- The first run will download the FLUX.1 model (~24GB)
- FLUX.1-schnell is designed to work in as little as 4 steps
- Model will be automatically offloaded to CPU to save GPU memory
- For public access, ngrok free tier provides a randomly generated URL each time