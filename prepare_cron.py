"""Prepare a script-only Hermes recording poll without scheduling or sending it."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile


SCRIPT_NAME = "plaud-capture-poll.sh"


def wrapper(checkout: Path, data_dir: Path) -> str:
    python = checkout / ".venv" / "bin" / "python"
    if not python.is_file():
        python = Path(sys.executable)
    command = checkout / "capture.py"
    if not command.is_file():
        raise ValueError("Запускайте скрипт из полной копии репозитория.")
    if data_dir.is_relative_to(checkout):
        raise ValueError("Каталог записей должен находиться вне репозитория.")

    directories = []
    for name in ("node", "plaud"):
        executable = shutil.which(name)
        if not executable:
            raise ValueError(f"Не найден {name}. Сначала завершите настройку Plaud CLI по README.")
        directory = str(Path(executable).absolute().parent)
        if directory not in directories:
            directories.append(directory)
    for directory in ("/usr/bin", "/bin"):
        if directory not in directories:
            directories.append(directory)
    search_path = os.pathsep.join(directories)
    arguments = [str(python), str(command), "--data-dir", str(data_dir), "poll", "--notify"]
    return f"#!/bin/sh\nset -eu\numask 077\nexport PATH={shlex.quote(search_path)}\nexec {shlex.join(arguments)}\n"


def write_new(path: Path, text: str) -> None:
    if path.parent.is_symlink():
        raise ValueError(f"Каталог scripts является ссылкой: {path.parent}. Укажите другой профиль.")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as pending:
        temporary = Path(pending.name)
        try:
            os.fchmod(pending.fileno(), 0o700)
            pending.write(text)
            pending.flush()
            os.fsync(pending.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.is_symlink() or not path.is_file() or path.read_bytes() != text.encode():
                    raise ValueError(f"Уже существует другая версия: {path}. Сравните ее вручную.") from None
        finally:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hermes-home", type=Path, help="Каталог профиля, по умолчанию HERMES_HOME или ~/.hermes.")
    parser.add_argument("--data-dir", type=Path, help="Каталог записей, общий с capture.py; принимается также CAPTURE_HOME.")
    args = parser.parse_args()
    profile = (args.hermes_home or Path(os.environ.get("HERMES_HOME") or "~/.hermes")).expanduser().resolve()
    default_data = Path.home() / ".local" / "share" / "hermes-plaud-capture"
    data_dir = Path(args.data_dir or os.environ.get("CAPTURE_HOME") or default_data).expanduser().resolve()
    path = profile / "scripts" / SCRIPT_NAME
    try:
        write_new(path, wrapper(Path(__file__).resolve().parent, data_dir))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Подготовлен {path}. Расписание можно включить отдельно.")
    print("Проверьте, что домашний канал Telegram этого профиля — ваш личный чат,")
    print("и что в hermes cron list еще нет такого задания.")
    print("Для включения уведомлений выполните команду в том же профиле:")
    prefix = "" if profile == (Path.home() / ".hermes").resolve() else "HERMES_HOME=" + shlex.quote(str(profile)) + " "
    print(prefix + "hermes cron create 'every 5m' --no-agent --script plaud-capture-poll.sh "
          "--deliver telegram --name plaud-capture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
