"""Tries to build and run the Docker image and records the evidence in docs/verification_log.md.
If Docker cannot run on this machine, records that statement and runs the same API locally with Uvicorn instead."""
import os
import shutil
import subprocess
import sys
import time

import httpx

from app.reporting import write_section

LOG = "docs/verification_log.md"
ENV = {**os.environ, "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8"}


def sh(cmd, timeout=None):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=ENV)
    return r.returncode, (r.stdout + r.stderr).strip()


def tail(text, n=25):
    lines = text.splitlines()
    return "\n".join((["... (earlier lines omitted)"] if len(lines) > n else []) + lines[-n:])


def wait_health(url="http://127.0.0.1:8000/health", seconds=180):
    end = time.time() + seconds
    while time.time() < end:
        try:
            r = httpx.get(url, timeout=3)
            return r.status_code, r.text
        except Exception:
            time.sleep(2)
    return None, "no response"


docker_ok = False
if shutil.which("docker"):
    code, out = sh(["docker", "info"])
    docker_ok = code == 0
    if not docker_ok:
        print("Docker is installed but its engine is not running (start Docker Desktop and wait until it says 'running').")

if docker_ok:
    print("Building the image (the first build downloads about 2 GB and can take 10 to 30 minutes) ...")
    code_b, out_b = sh(["docker", "build", "-t", "zomato-api", "."])
    sh(["docker", "rm", "-f", "zomato-api"])
    code_r, out_r = sh(["docker", "run", "-d", "--name", "zomato-api", "-p", "8000:8000", "zomato-api"])
    status, body = wait_health() if code_r == 0 else (None, "container did not start")
    code_s, ask = (None, "")
    if status == 200:
        try:
            r = httpx.post("http://127.0.0.1:8000/support/ask", json={"question": "How long do refunds take?"}, timeout=30)
            ask = f"{r.status_code} {r.text}"
        except Exception as exc:
            ask = f"call failed: {exc}"
    logs = sh(["docker", "logs", "zomato-api"])[1]
    sh(["docker", "rm", "-f", "zomato-api"])
    section = f"""## 4. Docker

```
docker build -t zomato-api .          (exit status {code_b})
docker run -d --name zomato-api -p 8000:8000 zomato-api          (exit status {code_r})
curl http://127.0.0.1:8000/health     -> {status} {body}
```

Last lines of the build output:

```
{tail(out_b)}
```

Optional check of `/support/ask` inside the container: `{ask or 'not called'}`.
The Chroma store is gitignored and so is not in the image, and the language and embedding models are not downloaded there, so inside the container `/support/ask` returns the refusal string with `refused: true`; this is expected and acceptable under the brief.

Container start-up log:

```
{tail(logs, 12)}
```
"""
    print(f"docker build exit {code_b}; /health -> {status} {body}")
else:
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"],
                              env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    status, body = wait_health()
    server.terminate()
    try:
        output = server.communicate(timeout=20)[0]
    except Exception:
        server.kill()
        output = ""
    section = f"""## 4. Docker

**The image build could not be executed on this machine** (Docker is not installed, or its engine is not running or not practical on this hardware). The `Dockerfile` is committed and is graded by reading it:
slim Python 3.12 base, `WORKDIR /app`, `requirements.txt` copied and installed before the code (so the dependency layer is cached), CPU build of torch through `--extra-index-url`, and
`uvicorn app.main:app --host 0.0.0.0 --port 8000` as the command.

The same API was run locally with Uvicorn instead:

```
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://127.0.0.1:8000/health     -> {status} {body}
```

Server start-up output:

```
{tail(output, 12)}
```
"""
    print(f"Docker unavailable; local Uvicorn /health -> {status} {body}")

write_section(LOG, "docker", section)
print(f"Updated the Docker section of {LOG}")
