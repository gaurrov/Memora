"""
Authentication service — the use-case layer for registration, login, and
token refresh. Endpoints call into this; this is where business rules
live (uniqueness checks, credential verification, token issuance). It
knows nothing about HTTP — it raises domain exceptions from
src.core.exceptions, which the API layer translates to HTTP responses.
"""
import logging

from datetime import datetime, timezone
from typing import NoReturn
from uuid import UUID
from uuid import uuid4

from src.api.v1.schemas.auth_schema import TokenResponse, UserLoginRequest, UserRegisterRequest
from src.core.config import settings
from src.core.exceptions import (
    InactiveUserException,
    InvalidCredentialsException,
    InvalidTokenException,
    UserAlreadyExistsException,
)
from src.core.security import (
    TokenType,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    refresh_token_lifetime,
    verify_password,
    verify_password_for_unknown_user,
)
from src.models.refresh_token_model import RefreshToken
from src.models.user_model import User
from src.repositories.refresh_token_repository import RefreshTokenRepository
from src.repositories.user_repository import UserRepository

logger = logging.getLogger("second_brain.auth_service")


def _aware(value: datetime) -> datetime:
    """SQLite returns naive datetimes; treat them as UTC."""
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class AuthService:
    def __init__(
        self,
        user_repository: UserRepository,
        refresh_token_repository: RefreshTokenRepository,
    ) -> None:
        self.user_repository = user_repository
        self.refresh_token_repository = refresh_token_repository

    def register(self, payload: UserRegisterRequest) -> User:
        """Create a new user account. Raises UserAlreadyExistsException on conflict."""
        if self.user_repository.exists_by_email_or_username(
            email=payload.email, username=payload.username
        ):
            raise UserAlreadyExistsException()

        user = User(
            username=payload.username,
            email=payload.email,
            hashed_password=hash_password(payload.password),
        )
        user = self.user_repository.create(user)
        logger.info("User registered: id=%s username=%s", user.id, user.username)
        return user

    def authenticate(self, payload: UserLoginRequest) -> User:
        """
        Validate email/password. Deliberately raises the SAME exception
        for "user not found" and "wrong password" to avoid leaking which
        emails are registered (user enumeration protection).
        """
        user = self.user_repository.get_by_email(payload.email)
        if user is None:
            verify_password_for_unknown_user(payload.password)
            raise InvalidCredentialsException()

        if self._is_locked(user) or not verify_password(payload.password, user.hashed_password):
            self.user_repository.record_failed_login(
                user=user,
                max_attempts=settings.MAX_FAILED_LOGIN_ATTEMPTS,
                lock_minutes=settings.ACCOUNT_LOCK_MINUTES,
            )
            raise InvalidCredentialsException()

        if not user.is_active:
            raise InactiveUserException()

        self.user_repository.reset_login_security_state(user)
        logger.info("User authenticated: id=%s", user.id)
        return user

    def issue_tokens(self, user: User) -> TokenResponse:
        """Start a new refresh-token family (login) and return a fresh token pair."""
        tokens, _ = self._issue_pair(user.id, family_id=uuid4())
        self.refresh_token_repository.db.commit()
        return tokens

    def _issue_pair(self, user_id: UUID, family_id: UUID) -> tuple[TokenResponse, RefreshToken]:
        """Persist a refresh-token row (caller commits) and build the token pair."""
        token_id = uuid4()
        row = self.refresh_token_repository.add_for_user(
            user_id=user_id,
            token_id=token_id,
            family_id=family_id,
            expires_at=datetime.now(timezone.utc) + refresh_token_lifetime(),
        )
        tokens = TokenResponse(
            access_token=create_access_token(user_id),
            refresh_token=create_refresh_token(user_id, token_id=token_id),
        )
        return tokens, row

    def refresh_access_token(self, refresh_token: str) -> TokenResponse:
        """
        Validate a refresh token and issue a new access + refresh pair in the
        same family (rotation). The presented row is locked with SELECT ... FOR
        UPDATE so parallel refreshes serialize; the loser sees it revoked.

        Presenting a revoked token outside REFRESH_REUSE_GRACE_SECONDS revokes
        the whole family (token theft signal). Inside the grace window only the
        401 is returned, so a double-fired client refresh does not log the user out.
        """
        payload = decode_token(refresh_token, expected_type=TokenType.REFRESH)
        persisted = self.refresh_token_repository.get_by_token_id_for_update(payload["jti"])
        if persisted is None:
            raise InvalidTokenException()

        now = datetime.now(timezone.utc)
        if persisted.revoked_at is not None:
            self._reject_reused_token(persisted, now)
        if _aware(persisted.expires_at) <= now:
            raise InvalidTokenException()

        try:
            user_id = UUID(payload["sub"])
        except (ValueError, TypeError):
            raise InvalidTokenException()

        user = self.user_repository.get_by_id(user_id)
        if user is None or user.id != persisted.user_id:
            raise InvalidTokenException()
        if not user.is_active:
            raise InactiveUserException()

        tokens, new_row = self._issue_pair(user.id, family_id=persisted.family_id)
        self.refresh_token_repository.revoke(persisted, replaced_by_token_id=new_row.id)
        self.refresh_token_repository.db.commit()

        logger.info("Tokens refreshed for user: id=%s", user.id)
        return tokens

    def _reject_reused_token(self, token: RefreshToken, now: datetime) -> NoReturn:
        """Raise for a revoked token; revoke its family unless it is a grace-window replay."""
        if token.replaced_by_token_id is not None and token.revoked_at is not None:
            age = (now - _aware(token.revoked_at)).total_seconds()
            if age <= settings.REFRESH_REUSE_GRACE_SECONDS:
                logger.info("Refresh token replayed within grace window: user=%s", token.user_id)
                raise InvalidTokenException()

        revoked = self.refresh_token_repository.revoke_family(token.family_id)
        self.refresh_token_repository.db.commit()
        logger.warning(
            "Refresh token reuse detected; family revoked: user=%s family=%s revoked=%d",
            token.user_id,
            token.family_id,
            revoked,
        )
        raise InvalidTokenException()

    def logout(self, user_id: UUID) -> int:
        """Revoke all active refresh tokens for a user. Returns count revoked."""
        count = self.refresh_token_repository.revoke_all_for_user(user_id)
        self.refresh_token_repository.db.commit()
        logger.info("All tokens revoked for user: id=%s count=%d", user_id, count)
        return count

    def _is_locked(self, user: User) -> bool:
        if user.locked_until is None:
            return False
        locked_until = user.locked_until
        if locked_until.tzinfo is None:
            locked_until = locked_until.replace(tzinfo=timezone.utc)
        return locked_until > datetime.now(timezone.utc)
