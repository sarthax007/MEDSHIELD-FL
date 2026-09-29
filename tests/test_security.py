import pytest
from fastapi.testclient import TestClient
import tenseal as ts

from app.main import app
from shared.medshield.crypto.context import create_ckks_context

client = TestClient(app)


def test_rbac_enforcement_doctor_route():
    # Attempt to access doctor route without doctor token
    response = client.get(
        "/labelling/queue", headers={"Authorization": "Bearer non_doctor_mock_token"}
    )
    # The current auth might just decode role from token
    # We expect this to fail 403 or 401 depending on the exact mock setup
    assert response.status_code in [
        401,
        403,
    ], f"Expected unauthorized, got {response.status_code}"


def test_server_privacy_cannot_decrypt():
    # Context should be public (no secret key) when it's made public
    context = create_ckks_context()
    context.make_context_public()

    assert not context.has_secret_key(), "Server context MUST NOT have secret key"

    # Attempt to decrypt something
    vec = [0.1, 0.2]
    # We can't encrypt with public context in TenSEAL CKKS if it's strictly public in some versions,
    # but we can try decrypting an already encrypted vector.
    # Actually, TenSEAL allows encryption with public key.
    enc_vec = ts.ckks_vector(context, vec)

    with pytest.raises(ValueError) as excinfo:
        # TenSEAL raises ValueError when trying to decrypt without secret key
        enc_vec.decrypt()
    assert "secret" in str(excinfo.value).lower()


def test_client_key_isolation():
    # Assert that when client generates context, secret key can be dropped
    context = create_ckks_context()

    # We can explicitly drop secret key (though it might be done automatically for public context)
    context.make_context_public()
    assert not context.has_secret_key()

    # Serialize context (what goes over wire)
    serialized = context.serialize()

    # Deserialize on server
    server_context = ts.context_from(serialized)
    assert (
        not server_context.has_secret_key()
    ), "Deserialized context on server MUST NOT have secret key"
