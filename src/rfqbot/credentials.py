"""Reads and writes the local .env file. The bot never asks for or handles a private key."""

import getpass
import os
import re
from pathlib import Path

from rfqbot.sources.rfq_ws import Credentials

SECRETS = ("CLOB_API_KEY", "CLOB_SECRET", "CLOB_PASSPHRASE")
ADDRESSES = ("SIGNER_ADDRESS", "MAKER_ADDRESS")


def read_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    lines = [x.strip() for x in path.read_text().splitlines()]
    return dict(x.split("=", 1) for x in lines if "=" in x and not x.startswith("#"))


def write_env(path: Path, values: dict[str, str]) -> None:
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(handle, 0o600)
    with os.fdopen(handle, "w") as file:
        file.writelines(f"{k}={v}\n" for k, v in values.items())


def login_options(env: dict[str, str]) -> list[Credentials]:
    """Logins to try. With an unknown wallet type, try Deposit Wallet (3), then Proxy Wallet (1)."""
    for name in SECRETS:
        if not env.get(name):
            raise ValueError(f"{name} is missing")
    for name in ADDRESSES:
        if not re.fullmatch(r"0x[0-9a-fA-F]{40}", env.get(name, "")):
            raise ValueError(f"{name} must be a wallet address: 0x followed by 40 characters")
    secrets = [env[name] for name in SECRETS]
    signer, maker = env["SIGNER_ADDRESS"], env["MAKER_ADDRESS"]
    deposit = Credentials(*secrets, maker, maker, 3)
    known = env.get("SIGNATURE_TYPE", "")
    if known == "3":
        return [deposit]
    if known:
        return [Credentials(*secrets, signer, maker, int(known))]
    return [deposit, Credentials(*secrets, signer, maker, 1)]


def prompt_for_env(path: Path) -> None:
    env = read_env(path)
    print("Paste each value and press Enter. Nothing is shown for the first three.")
    print("Never enter a private key or recovery phrase here. This bot does not need one.\n")
    for name in SECRETS:
        env[name] = getpass.getpass(f"{name}: ").strip() or env.get(name, "")
    for name in ADDRESSES:
        env[name] = input(f"{name} [{env.get(name, '')}]: ").strip() or env.get(name, "")
    env.setdefault("SIGNATURE_TYPE", "")
    login_options(env)
    write_env(path, env)
    print(f"\nSaved to {path.resolve()} (readable only by you, ignored by git).")
