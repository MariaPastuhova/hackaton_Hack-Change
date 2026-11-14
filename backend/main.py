from presentations.app import create_app, rag_lifespan
from fastapi import FastAPI
import uvicorn

app: FastAPI = create_app(lifespan=rag_lifespan)


def main() -> None:
    uvicorn.run(app)


if __name__ == "__main__":
    main()
