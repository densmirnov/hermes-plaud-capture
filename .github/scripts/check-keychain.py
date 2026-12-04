"""Integration check for the real macOS Keychain on a disposable hosted runner."""
import hashlib
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SECURITY = "/usr/bin/security"


def run(args, *, input_text=None, label):
    env = os.environ.copy()
    env.pop("OPENROUTER_API_KEY", None)
    result = subprocess.run(args, input=input_text, text=True, capture_output=True,
                            timeout=30, cwd=ROOT, env=env)
    if result.returncode:
        # Keep random credentials and subprocess arguments out of runner logs.
        raise RuntimeError(f"{label} failed (exit {result.returncode})")
    return result.stdout.strip()


def security(action, *args):
    return run([SECURITY, action, *args], label=f"security {action}")


def exercise_keychain(keychain):
    cli = [sys.executable, str(ROOT / "cloud_access.py")]
    if "пока не задан" not in run([*cli, "status"], label="initial status"):
        raise RuntimeError("The disposable keychain is not empty")

    sample = secrets.token_urlsafe(32)
    configure = (
        "import sys, cloud_access; from unittest.mock import patch\n"
        "with patch.object(cloud_access, 'prompt_for_key', return_value=sys.stdin.read()):\n"
        "    cloud_access.manage('configure')\n"
    )
    run([sys.executable, "-c", configure], input_text=sample, label="configure")
    # Explicitly locate the item in this keychain, leaving its data unread by the CLI.
    security("find-generic-password", "-s", "hermes-plaud-capture",
             "-a", "openrouter-transcription", str(keychain))
    if "Отдельный ключ сохранен" not in run([*cli, "status"], label="stored status"):
        raise RuntimeError("Saved key not reported")
    check = ("import hashlib, cloud_access; "
             "print(hashlib.sha256(cloud_access.transcription_key().encode()).hexdigest())")
    digest = run([sys.executable, "-c", check], label="read in a new process")
    if digest != hashlib.sha256(sample.encode()).hexdigest():
        raise RuntimeError("Readback did not match the synthetic value")
    run([*cli, "forget"], label="forget")
    if "пока не задан" not in run([*cli, "status"], label="final status"):
        raise RuntimeError("Deleted key still present")


def main():
    needed = {"HERMES_CAPTURE_CI_KEYCHAIN": "1", "GITHUB_ACTIONS": "true",
              "RUNNER_ENVIRONMENT": "github-hosted", "RUNNER_OS": "macOS"}
    if sys.platform != "darwin" or any(os.environ.get(k) != v for k, v in needed.items()):
        raise SystemExit("This check is restricted to a disposable GitHub-hosted macOS runner.")
    parent = Path(os.environ.get("RUNNER_TEMP", ""))
    if not parent.is_absolute() or not parent.is_dir() or not os.environ.get("GITHUB_RUN_ID", "").isdigit():
        raise SystemExit("A valid Actions run and runner temporary directory are required.")

    paths = shlex.split(security("list-keychains", "-d", "user"))
    default = shlex.split(security("default-keychain", "-d", "user"))
    if len(default) != 1 or not paths:
        raise RuntimeError("Cannot preserve the runner's prior Keychain settings")
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        keychain = Path(directory) / "capture-test.keychain-db"
        password = secrets.token_urlsafe(32)
        try:
            security("create-keychain", "-p", password, str(keychain))
            security("unlock-keychain", "-p", password, str(keychain))
            security("list-keychains", "-d", "user", "-s", str(keychain))
            security("default-keychain", "-d", "user", "-s", str(keychain))
            if shlex.split(security("list-keychains", "-d", "user")) != [str(keychain)]:
                raise RuntimeError("Isolated keychain search list not active")
            if shlex.split(security("default-keychain", "-d", "user")) != [str(keychain)]:
                raise RuntimeError("Temporary keychain is not the default")
            exercise_keychain(keychain)
        finally:
            security("list-keychains", "-d", "user", "-s", *paths)
            security("default-keychain", "-d", "user", "-s", default[0])
            if keychain.exists():
                security("delete-keychain", str(keychain))
    print("Native Keychain configure, cross-process retrieval, status and deletion passed.")


if __name__ == "__main__":
    main()
