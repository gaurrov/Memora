"""
Authentication routes.

Thin controllers only: validate the request via Pydantic (handled
automatically by FastAPI), delegate to AuthService, and shape the
response. No business logic lives in this file.

Refresh tokens are also mirrored into an HttpOnly, SameSite=Strict cookie
scoped to the auth prefix, so browsers never expose them to JavaScript.
"""
from fastapi import APIRouter, Depends, Request, Response, status

from src.api.deps import get_auth_service, get_current_user
from src.api.v1.schemas.auth_schema import (
    RefreshTokenRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
)
from src.api.v1.schemas.user_schema import UserResponse
from src.core.config import settings
from src.core.exceptions import InvalidTokenException
from src.core.security import refresh_token_lifetime
from src.models.user_model import User
from src.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["Authentication"])

_COOKIE_PATH = f"{settings.API_V1_PREFIX}/auth"


def _set_refresh_cookie(response: Response, tokens: TokenResponse) -> TokenResponse:
    response.set_cookie(
        key=settings.AUTH_REFRESH_COOKIE_NAME,
        value=tokens.refresh_token,
        max_age=int(refresh_token_lifetime().total_seconds()),
        path=_COOKIE_PATH,
        httponly=True,
        secure=settings.AUTH_COOKIE_SECURE,
        samesite="strict",
    )
    return tokens


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
def register(
    payload: UserRegisterRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    user = auth_service.register(payload)
    return UserResponse.model_validate(user)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate and receive access + refresh tokens",
)
def login(
    payload: UserLoginRequest,
    response: Response,
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    user = auth_service.authenticate(payload)
    return _set_refresh_cookie(response, auth_service.issue_tokens(user))


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Rotate the refresh token and receive a new token pair",
    description=(
        "The refresh token is read from the JSON body (API clients) or, if the body is "
        "omitted, from the HttpOnly refresh cookie (browsers). Reusing a rotated token "
        "outside REFRESH_REUSE_GRACE_SECONDS revokes the whole token family."
    ),
)
def refresh(
    request: Request,
    response: Response,
    payload: RefreshTokenRequest | None = None,
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    token = (payload.refresh_token if payload else None) or request.cookies.get(
        settings.AUTH_REFRESH_COOKIE_NAME
    )
    if not token:
        raise InvalidTokenException("Missing refresh token.")
    return _set_refresh_cookie(response, auth_service.refresh_access_token(token))


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke all active refresh tokens for the current user and clear the cookie",
)
def logout(
    response: Response,
    current_user: User = Depends(get_current_user),
    auth_service: AuthService = Depends(get_auth_service),
) -> None:
    auth_service.logout(current_user.id)
    response.delete_cookie(
        key=settings.AUTH_REFRESH_COOKIE_NAME,
        path=_COOKIE_PATH,
        httponly=True,
        secure=settings.AUTH_COOKIE_SECURE,
        samesite="strict",
    )
