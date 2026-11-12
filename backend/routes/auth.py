from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.auth import authenticate, current_user, make_token
from backend.db import get_db
from backend.models import User
from backend.schemas import LoginRequest, TokenOut, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenOut)
def login(req: LoginRequest, db: Session = Depends(get_db)) -> TokenOut:
    # ponytail: no attempt limiting here (scrypt makes each guess slow); add per-IP throttling or put a rate limit in the reverse proxy
    user = authenticate(db, req.username, req.password)
    if user is None:
        raise HTTPException(401, "wrong username or password")  # same message for both cases
    return TokenOut(access_token=make_token(user), username=user.username)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)) -> User:
    return user
