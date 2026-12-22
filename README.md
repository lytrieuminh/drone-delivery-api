# Drone Delivery API

A **FastAPI REST API** for optimizing drone charging station locations using **K-Means clustering** implemented in **pure Python** (no heavy ML dependencies required).

## Features
- Calculates optimal charging station coordinates based on delivery drop-off points.
- Pure Python implementation of the K-Means clustering algorithm.
- Interactive API documentation powered by FastAPI (Swagger UI / ReDoc).

## Project Structure
```text
drone-delivery-api/
├── app/                # FastAPI application and K-Means clustering logic
├── .gitignore
├── README.md
└── requirements.txt
```

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/lytrieuminh/drone-delivery-api.git
cd drone-delivery-api
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the API server
```bash
uvicorn app.main:app --reload
```

### 4. View API Documentation
Open your browser and navigate to:
- **Swagger UI:** `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`
- **ReDoc:** `[http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)`

## Author
**Minh Ly** - [GitHub](https://github.com/lytrieuminh)