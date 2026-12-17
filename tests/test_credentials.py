import stat

import pytest

from rfqbot.credentials import login_options, read_env, write_env

VALUES = {"CLOB_API_KEY": "k", "CLOB_SECRET": "s=", "CLOB_PASSPHRASE": "p",
          "SIGNER_ADDRESS": "0x" + "1" * 40, "MAKER_ADDRESS": "0x" + "2" * 40, "SIGNATURE_TYPE": ""}


def test_env_file_is_private_and_round_trips(tmp_path):
    path = tmp_path / ".env"
    write_env(path, VALUES)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and read_env(path) == VALUES


def test_login_options_cover_both_wallet_types_when_unknown():
    options = login_options(VALUES)
    assert [(c.signature_type, c.signer_address[2], c.maker_address[2]) for c in options] == [
        (3, "2", "2"), (1, "1", "2")]


def test_known_signature_type_gives_one_option():
    [only] = login_options({**VALUES, "SIGNATURE_TYPE": "1"})
    assert only.signature_type == 1 and only.signer_address == VALUES["SIGNER_ADDRESS"]


def test_missing_value_is_named_without_showing_others():
    with pytest.raises(ValueError, match="CLOB_SECRET") as error:
        login_options({**VALUES, "CLOB_SECRET": ""})
    assert "0x111" not in str(error.value)


def test_private_key_is_refused_as_an_address():
    with pytest.raises(ValueError, match="SIGNER_ADDRESS"):
        login_options({**VALUES, "SIGNER_ADDRESS": "0x" + "a" * 64})
