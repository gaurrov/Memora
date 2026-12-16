"""
Integration tests for the authentication and profile endpoints, exercised
through the FastAPI TestClient against an in-memory SQLite database.
"""
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from src.core.security import TokenType, create_access_token, decode_token, hash_token_identifier
from src.core.config import settings
from src.models.refresh_token_model import RefreshToken
from src.models.user_model import User

API_PREFIX = settings.API_V1_PREFIX


def _register_payload(**overrides):
    payload = {
        "username": "jane_doe",
        "email": "jane@example.com",
        "password": "StrongP@ss123",
    }
    payload.update(overrides)
    return payload


class TestRegister:
    def test_register_success(self, client):
        response = client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        assert response.status_code == 201
        body = response.json()
        assert body["email"] == "jane@example.com"
        assert body["username"] == "jane_doe"
        assert "hashed_password" not in body  # never leak the hash

    def test_register_duplicate_email_rejected(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        response = client.post(
            f"{API_PREFIX}/auth/register", json=_register_payload(username="another_user")
        )
        assert response.status_code == 409

    def test_register_weak_password_rejected(self, client):
        response = client.post(
            f"{API_PREFIX}/auth/register", json=_register_payload(password="allletters")
        )
        assert response.status_code == 422  # Pydantic validation failure

    def test_register_normalizes_email_and_username(self, client):
        response = client.post(
            f"{API_PREFIX}/auth/register",
            json=_register_payload(username="Jane_Doe", email="Jane@Example.COM"),
        )
        assert response.status_code == 201
        body = response.json()
        assert body["email"] == "jane@example.com"
        assert body["username"] == "jane_doe"
        assert body["role"] == "user"

        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "JANE@EXAMPLE.COM", "password": "StrongP@ss123"},
        )
        assert login_response.status_code == 200

    def test_register_long_password_rejected_without_500(self, client):
        """
        bcrypt has a hard 72-byte input limit. Long passwords must be
        rejected during request validation rather than truncated or allowed
        to raise from the hashing layer as a 500.
        """
        long_password = "Aa1!" + ("x" * 69)  # 73 bytes, satisfies complexity
        response = client.post(
            f"{API_PREFIX}/auth/register", json=_register_payload(password=long_password)
        )
        assert response.status_code == 422

    def test_register_invalid_username_rejected(self, client):
        response = client.post(
            f"{API_PREFIX}/auth/register", json=_register_payload(username="bad name!")
        )
        assert response.status_code == 422

    def test_register_password_cannot_contain_identity(self, client):
        response = client.post(
            f"{API_PREFIX}/auth/register",
            json=_register_payload(password="Jane_doeP@ss123"),
        )
        assert response.status_code == 422


class TestLogin:
    def test_login_success_returns_token_pair(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        assert response.status_code == 200
        body = response.json()
        assert "access_token" in body
        assert "refresh_token" in body
        assert body["token_type"] == "bearer"

    def test_login_wrong_password_rejected(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "WrongPassword1"},
        )
        assert response.status_code == 401

    def test_login_unknown_email_rejected(self, client):
        response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "ghost@example.com", "password": "WhoKnows123"},
        )
        assert response.status_code == 401

    def test_login_failure_tracks_lock_state_without_changing_error(self, client, db_session):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())

        for _ in range(settings.MAX_FAILED_LOGIN_ATTEMPTS):
            response = client.post(
                f"{API_PREFIX}/auth/login",
                json={"email": "jane@example.com", "password": "WrongPassword1!"},
            )
            assert response.status_code == 401
            assert response.json()["detail"] == "Incorrect email or password."

        user = db_session.execute(
            select(User).where(User.email == "jane@example.com")
        ).scalar_one()
        assert user.failed_login_attempts == settings.MAX_FAILED_LOGIN_ATTEMPTS
        assert user.locked_until is not None

        locked_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        assert locked_response.status_code == 401
        assert locked_response.json()["detail"] == "Incorrect email or password."

    def test_successful_login_resets_failed_attempts(self, client, db_session):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "WrongPassword1!"},
        )

        response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        assert response.status_code == 200

        user = db_session.execute(
            select(User).where(User.email == "jane@example.com")
        ).scalar_one()
        assert user.failed_login_attempts == 0
        assert user.locked_until is None
        assert user.last_login_at is not None


class TestProfile:
    def test_profile_requires_authentication(self, client):
        response = client.get(f"{API_PREFIX}/users/profile")
        assert response.status_code == 401

    def test_profile_returns_current_user(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        access_token = login_response.json()["access_token"]

        response = client.get(
            f"{API_PREFIX}/users/profile",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        assert response.status_code == 200
        assert response.json()["email"] == "jane@example.com"

    def test_profile_rejects_garbage_token(self, client):
        response = client.get(
            f"{API_PREFIX}/users/profile",
            headers={"Authorization": "Bearer not-a-real-token"},
        )
        assert response.status_code == 401

    def test_profile_rejects_expired_access_token(self, client, monkeypatch):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        user_id = client.get(
            f"{API_PREFIX}/users/profile",
            headers={
                "Authorization": "Bearer "
                + client.post(
                    f"{API_PREFIX}/auth/login",
                    json={"email": "jane@example.com", "password": "StrongP@ss123"},
                ).json()["access_token"]
            },
        ).json()["id"]

        monkeypatch.setattr(settings, "ACCESS_TOKEN_EXPIRE_MINUTES", -1)
        expired_token = create_access_token(user_id)

        response = client.get(
            f"{API_PREFIX}/users/profile",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        assert response.status_code == 401


class TestRefreshToken:
    def test_refresh_issues_new_token_pair(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        refresh_token = login_response.json()["refresh_token"]

        response = client.post(f"{API_PREFIX}/auth/refresh", json={"refresh_token": refresh_token})
        assert response.status_code == 200
        assert "access_token" in response.json()
        assert response.json()["refresh_token"] != refresh_token

    def test_refresh_rejects_access_token_used_as_refresh(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        access_token = login_response.json()["access_token"]

        # Using an access token where a refresh token is expected must fail.
        response = client.post(f"{API_PREFIX}/auth/refresh", json={"refresh_token": access_token})
        assert response.status_code == 401

    def test_refresh_rotation_rejects_replayed_refresh_token(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        original_refresh_token = login_response.json()["refresh_token"]

        refresh_response = client.post(
            f"{API_PREFIX}/auth/refresh",
            json={"refresh_token": original_refresh_token},
        )
        assert refresh_response.status_code == 200

        replay_response = client.post(
            f"{API_PREFIX}/auth/refresh",
            json={"refresh_token": original_refresh_token},
        )
        assert replay_response.status_code == 401

        rotated_response = client.post(
            f"{API_PREFIX}/auth/refresh",
            json={"refresh_token": refresh_response.json()["refresh_token"]},
        )
        assert rotated_response.status_code == 200

    def test_refresh_token_contains_required_expiration_and_id(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        payload = decode_token(login_response.json()["refresh_token"], TokenType.REFRESH)

        assert payload["jti"]
        assert payload["exp"] > int(datetime.now(timezone.utc).timestamp())


class TestLogout:
    def test_logout_requires_authentication(self, client):
        response = client.post(f"{API_PREFIX}/auth/logout")
        assert response.status_code == 401

    def test_logout_returns_204(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        access_token = login_response.json()["access_token"]

        response = client.post(
            f"{API_PREFIX}/auth/logout",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        assert response.status_code == 204

    def test_logout_revokes_refresh_token(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        refresh_token = login_response.json()["refresh_token"]
        access_token = login_response.json()["access_token"]

        # Logout — revokes all refresh tokens.
        client.post(
            f"{API_PREFIX}/auth/logout",
            headers={"Authorization": f"Bearer {access_token}"},
        )

        # The old refresh token must no longer work.
        response = client.post(f"{API_PREFIX}/auth/refresh", json={"refresh_token": refresh_token})
        assert response.status_code == 401

    def test_logout_does_not_invalidate_access_token_immediately(self, client):
        """
        JWTs are stateless — logout only revokes refresh tokens.
        The access token stays valid until it naturally expires.
        """
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        access_token = login_response.json()["access_token"]

        client.post(
            f"{API_PREFIX}/auth/logout",
            headers={"Authorization": f"Bearer {access_token}"},
        )

        # The access token is still a valid JWT — profile still works.
        response = client.get(
            f"{API_PREFIX}/users/profile",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        assert response.status_code == 200

    def test_logout_twice_is_idempotent(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        login_response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        access_token = login_response.json()["access_token"]
        headers = {"Authorization": f"Bearer {access_token}"}

        assert client.post(f"{API_PREFIX}/auth/logout", headers=headers).status_code == 204
        assert client.post(f"{API_PREFIX}/auth/logout", headers=headers).status_code == 204


def _login(client) -> dict:
    client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
    response = client.post(
        f"{API_PREFIX}/auth/login",
        json={"email": "jane@example.com", "password": "StrongP@ss123"},
    )
    assert response.status_code == 200
    return response.json()


def _refresh(client, token: str):
    return client.post(f"{API_PREFIX}/auth/refresh", json={"refresh_token": token})


def _rows(db_session) -> list[RefreshToken]:
    db_session.expire_all()
    return list(db_session.execute(select(RefreshToken).order_by(RefreshToken.created_at)).scalars())


def _family_of(db_session, token: str):
    jti = decode_token(token, TokenType.REFRESH)["jti"]

    row = db_session.execute(
        select(RefreshToken).where(RefreshToken.token_hash == hash_token_identifier(jti))
    ).scalar_one()
    return row


class TestRefreshTokenFamilies:
    def test_login_starts_a_new_family(self, client, db_session):
        first = _login(client)
        client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        families = {row.family_id for row in _rows(db_session)}
        assert len(families) == 2
        assert _family_of(db_session, first["refresh_token"]).family_id is not None

    def test_rotation_keeps_family_and_links_replacement(self, client, db_session):
        tokens = _login(client)
        old_row = _family_of(db_session, tokens["refresh_token"])
        response = _refresh(client, tokens["refresh_token"])
        assert response.status_code == 200
        new_row = _family_of(db_session, response.json()["refresh_token"])
        assert new_row.family_id == old_row.family_id
        assert old_row.replaced_by_token_id == new_row.id
        assert old_row.revoked_at is not None and new_row.revoked_at is None

    def test_reuse_outside_grace_revokes_whole_family(self, client, db_session):
        tokens = _login(client)
        rotated = _refresh(client, tokens["refresh_token"]).json()["refresh_token"]

        # Age the rotation past the grace window so the replay counts as reuse.
        for row in _rows(db_session):
            if row.revoked_at is not None:
                row.revoked_at = row.revoked_at - timedelta(hours=1)
        db_session.commit()

        assert _refresh(client, tokens["refresh_token"]).status_code == 401
        assert _refresh(client, rotated).status_code == 401
        assert all(row.revoked_at is not None for row in _rows(db_session))

    def test_reuse_within_grace_is_401_without_family_revocation(self, client):
        tokens = _login(client)
        rotated = _refresh(client, tokens["refresh_token"]).json()["refresh_token"]

        assert _refresh(client, tokens["refresh_token"]).status_code == 401
        assert _refresh(client, rotated).status_code == 200

    def test_other_family_unaffected_by_reuse(self, client, db_session):
        first = _login(client)
        second = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        ).json()
        rotated = _refresh(client, first["refresh_token"]).json()["refresh_token"]
        for row in _rows(db_session):
            if row.revoked_at is not None:
                row.revoked_at = row.revoked_at - timedelta(hours=1)
        db_session.commit()

        assert _refresh(client, first["refresh_token"]).status_code == 401
        assert _refresh(client, second["refresh_token"]).status_code == 200
        assert _refresh(client, rotated).status_code == 401


class TestRefreshCookie:
    def test_login_sets_hardened_refresh_cookie(self, client):
        client.post(f"{API_PREFIX}/auth/register", json=_register_payload())
        response = client.post(
            f"{API_PREFIX}/auth/login",
            json={"email": "jane@example.com", "password": "StrongP@ss123"},
        )
        cookie = next(
            value
            for value in response.headers.get_list("set-cookie")
            if value.startswith(f"{settings.AUTH_REFRESH_COOKIE_NAME}=")
        )
        assert "HttpOnly" in cookie
        assert "SameSite=strict" in cookie
        assert "Secure" in cookie
        assert f"Path={API_PREFIX}/auth" in cookie
        assert f"Max-Age={int(timedelta(days=7).total_seconds())}" in cookie

    def test_refresh_works_from_cookie_without_body(self, client, monkeypatch):
        monkeypatch.setattr(settings, "AUTH_COOKIE_SECURE", False)
        _login(client)
        assert settings.AUTH_REFRESH_COOKIE_NAME in client.cookies

        response = client.post(f"{API_PREFIX}/auth/refresh")
        assert response.status_code == 200
        assert response.json()["refresh_token"]

    def test_refresh_without_body_or_cookie_is_401(self, client):
        assert client.post(f"{API_PREFIX}/auth/refresh").status_code == 401

    def test_logout_clears_cookie_and_revokes(self, client, monkeypatch):
        monkeypatch.setattr(settings, "AUTH_COOKIE_SECURE", False)
        tokens = _login(client)
        response = client.post(
            f"{API_PREFIX}/auth/logout",
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
        )
        assert response.status_code == 204
        cleared = [
            value
            for value in response.headers.get_list("set-cookie")
            if value.startswith(f"{settings.AUTH_REFRESH_COOKIE_NAME}=")
        ]
        assert cleared and "Max-Age=0" in cleared[0]
        assert settings.AUTH_REFRESH_COOKIE_NAME not in client.cookies
        assert _refresh(client, tokens["refresh_token"]).status_code == 401
