"""Install the Plaud capture skill into a local Hermes Agent profile (macOS/Linux)."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile


SKILL_NAME = "plaud-capture"
CHECK_COMMAND = "python3 capture.py --help"
TRAILER = re.compile(rb"\n<!-- plaud-capture-installer sha256:([0-9a-f]{64}) -->\n\Z")


def render(checkout: Path) -> bytes:
    source = checkout / "skills" / SKILL_NAME / "SKILL.md"
    template = source.read_text(encoding="utf-8")
    program = checkout / "capture.py"
    if not program.is_file() or template.count(CHECK_COMMAND) != 1:
        raise ValueError("Запускайте установщик из полной копии комплекта.")
    python = checkout / ".venv" / "bin" / "python"
    if not python.is_file():
        python = Path(sys.executable)
    command = shlex.join([str(python), str(program), "--help"])
    body = template.replace(CHECK_COMMAND, command).encode("utf-8")
    signature = hashlib.sha256(body).hexdigest()
    return body + f"\n<!-- plaud-capture-installer sha256:{signature} -->\n".encode()


def managed_and_unmodified(content: bytes) -> bool:
    marker = TRAILER.search(content)
    if marker is None:
        return False
    return hashlib.sha256(content[:marker.start()]).hexdigest() == marker[1].decode()


def install(profile: Path, content: bytes) -> tuple[Path, str]:
    folder = profile / "skills" / SKILL_NAME
    if folder.is_symlink():
        raise ValueError(f"Найден каталог-ссылка: {folder}. Существующая установка сохранена.")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "SKILL.md"
    # A directory lock serializes installers without keeping an extra lock file.
    directory_fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        if target.is_symlink():
            raise ValueError(f"Найден файл-ссылка: {target}. Существующая установка сохранена.")
        if target.exists():
            previous = target.read_bytes()
            if previous == content:
                return target, "Навык уже установлен"
            if not managed_and_unmodified(previous):
                raise ValueError(f"У навыка есть локальные правки или другое происхождение: {target}. "
                                 "Сравните версии вручную; файл сохранен.")
        # Readers see either the complete previous skill or the complete new skill.
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as pending:
            temporary = Path(pending.name)
            try:
                pending.write(content)
                pending.flush()
                os.fsync(pending.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        os.close(directory_fd)
    return target, "Навык установлен"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hermes-home", type=Path,
                        help="Каталог выбранного профиля. По умолчанию HERMES_HOME или ~/.hermes.")
    args = parser.parse_args()
    profile = args.hermes_home or Path(os.environ.get("HERMES_HOME") or "~/.hermes")
    try:
        content = render(Path(__file__).resolve().parent)
        path, message = install(profile.expanduser().absolute(), content)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{message}: {path}\nКоманда в Hermes: /plaud-capture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
