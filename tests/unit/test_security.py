import os

from src.backend.security import validate_auth_mode


def test_validate_auth_mode_warns_when_api_key_present(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "demo-key")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    warnings = validate_auth_mode(
        {
            "security": {
                "allow_api_key": False,
                "require_credentials_file": False,
            }
        }
    )
    assert any("GEMINI_API_KEY" in w for w in warnings)


def test_validate_auth_mode_no_warning_for_adc_when_exists(tmp_path, monkeypatch) -> None:
    cred_file = tmp_path / "adc.json"
    cred_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(cred_file))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    warnings = validate_auth_mode(
        {
            "security": {
                "allow_api_key": False,
                "require_credentials_file": True,
            }
        }
    )
    assert warnings == []
