import hmac

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from backend.auth import (
    UsernameTaken, authenticate, create_user, current_user, make_token, signup_code, throttle,
)
from backend.db import get_db
from backend.models import User
from backend.schemas import LoginRequest, OptionsOut, SignupRequest, TokenOut, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/options", response_model=OptionsOut)
def options() -> OptionsOut:
    return OptionsOut(signup=bool(signup_code()))


@router.post("/login", response_model=TokenOut)
def login(req: LoginRequest, request: Request, db: Session = Depends(get_db)) -> TokenOut:
    throttle(request, "login")
    user = authenticate(db, req.username, req.password)
    if user is None:
        raise HTTPException(401, "wrong username or password")  # same message for both cases
    return TokenOut(access_token=make_token(user), username=user.username)


@router.post("/signup", response_model=TokenOut, status_code=201)
def signup(req: SignupRequest, request: Request, db: Session = Depends(get_db)) -> TokenOut:
    throttle(request, "signup")
    expected = signup_code()
    if not expected:
        raise HTTPException(403, "sign-up is closed")
    if not hmac.compare_digest(req.code.encode(), expected.encode()):  # constant time: the code cannot be guessed by timing
        raise HTTPException(403, "wrong sign-up code")
    try:
        user = create_user(db, req.username, req.password)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except UsernameTaken:
        raise HTTPException(409, "that username is taken") from None
    return TokenOut(access_token=make_token(user), username=user.username)  # logged in straight away


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)) -> User:
    return user
