from presentations.app import create_app
from fastapi import FastAPI
import uvicorn

app: FastAPI = create_app()


def main() -> None:
    uvicorn.run(app)


if __name__ == "__main__":
    main()
