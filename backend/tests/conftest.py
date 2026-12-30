
from pathlib import Path

from dotenv import load_dotenv


BACKEND_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"

load_dotenv(
    dotenv_path=BACKEND_ENV_FILE,
    override=False,
)
