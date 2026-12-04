"""Dedicated OpenRouter credential for the optional paid audio processor."""

import argparse
import os
import subprocess
import sys

from providers import ProviderError


SERVICE = "hermes-plaud-capture"
ACCOUNT = "openrouter-transcription"


def system_store():
    """Use only the user's native credential store, never a fallback file."""
    try:
        if sys.platform == "darwin":
            from keyring.backends.macOS import Keyring
        elif sys.platform.startswith("linux"):
            from keyring.backends.SecretService import Keyring
        else:
            raise ProviderError("Для системного хранилища нужен macOS или Linux.")
        return Keyring()
    except ImportError:
        raise ProviderError("Для облачного режима установите requirements-cloud.txt.") from None


def stored_key(store):
    try:
        return store.get_password(SERVICE, ACCOUNT)
    except Exception:
        raise ProviderError("Откройте системное хранилище ключей в сеансе владельца и повторите запрос.") from None


def transcription_key():
    # A participant's dedicated key takes precedence over a worker's environment.
    worker_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    try:
        key = stored_key(system_store())
    except ProviderError:
        if worker_key:
            return worker_key
        raise
    if key or worker_key:
        return key or worker_key
    raise ProviderError("Попросите Hermes подключить отдельный ключ OpenRouter в системном окне.")


def prompt_for_key():
    title = "Hermes · Расшифровка через OpenRouter"
    message = "Введите отдельный ключ OpenRouter для расшифровки встреч. Ключ будет сохранен в системном хранилище этого пользователя."
    if sys.platform == "darwin":
        script = (f'text returned of (display dialog "{message}" with title "{title}" '
                  'default answer "" with hidden answer buttons {"Отмена", "Сохранить"} '
                  'default button "Сохранить" cancel button "Отмена")')
        command = ["/usr/bin/osascript", "-e", script]
    elif sys.platform.startswith("linux") and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        command = ["zenity", "--entry", "--hide-text", "--title", title, "--text", message]
    else:
        raise ProviderError("Откройте настройку в графическом сеансе участника или выберите локальную расшифровку.")
    try:
        dialog = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, timeout=300, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise ProviderError("Закрытое окно ввода недоступно. В Linux для него нужен Zenity.") from None
    if dialog.returncode:
        raise ProviderError("Настройка отменена или системное окно недоступно.")
    key = dialog.stdout.strip()
    if not key or len(key) > 1024 or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ProviderError("В поле нужен один непустой ключ OpenRouter.")
    return key


def manage(action):
    store = system_store()
    if action == "status":
        return "Отдельный ключ сохранен." if stored_key(store) else "Отдельный ключ пока не задан."
    if action == "configure":
        key = prompt_for_key()
        try:
            store.set_password(SERVICE, ACCOUNT, key)
        except Exception:
            raise ProviderError("Ключ не сохранен. Проверьте доступ к системному хранилищу.") from None
        return "Ключ сохранен. Услуга вызывается только при облачной обработке выбранной записи."
    if stored_key(store):
        try:
            store.delete_password(SERVICE, ACCOUNT)
        except Exception:
            raise ProviderError("Системное хранилище не подтвердило удаление ключа.") from None
    return "Сохраненный для сборщика ключ удален. Отозвать сам ключ можно в аккаунте OpenRouter."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("configure", "status", "forget"))
    try:
        print(manage(parser.parse_args().action))
    except ProviderError as error:
        sys.exit(str(error))
