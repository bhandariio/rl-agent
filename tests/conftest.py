import os
import shutil
import subprocess

import pytest

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic_ai import models  # noqa: E402

models.ALLOW_MODEL_REQUESTS = False


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


requires_docker = pytest.mark.skipif(not docker_available(), reason="Docker daemon not available")
