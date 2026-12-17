from fastapi import FastAPI

app = FastAPI(title="PulseGuard AI", version="0.1.0")

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "analysis": "not_implemented"}
