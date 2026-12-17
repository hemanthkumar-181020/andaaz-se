# andaaz-se

Full-stack web application skeleton with a FastAPI backend and a React + TypeScript + Tailwind CSS frontend.

## Repository Structure

```text
andaaz-se/
├── backend/                # FastAPI service
│   ├── app/
│   │   ├── api/            # Versioned API routes
│   │   ├── core/           # Settings and configuration
│   │   └── main.py         # FastAPI application entrypoint
│   ├── tests/              # Pytest test suite
│   ├── .env.example
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/               # Vite + React + TypeScript + Tailwind CSS
│   ├── src/
│   │   ├── App.tsx
│   │   ├── index.css
│   │   └── main.tsx
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts
├── .gitignore
└── README.md
```

## Getting Started

### 1. Backend (FastAPI)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

- API root: http://localhost:8000/
- Health check: http://localhost:8000/health
- Interactive docs: http://localhost:8000/docs

Run backend tests:

```bash
cd backend
pytest
```

### 2. Frontend (React + TypeScript + Tailwind)

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

- Dev server: http://localhost:5173/

Build for production:

```bash
cd frontend
npm run build
```

## Environment Variables

`.env` files are git-ignored. Copy `.env.example` to `.env` in `backend/` and `frontend/` before running locally.
