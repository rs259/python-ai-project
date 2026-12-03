from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from app.database import get_db
from app.models.chat import ChatHistory
from app.routes.auth import verify_token

router = APIRouter(
    prefix="/history",
    tags=["Chat History"]
)


@router.get("/")
def get_chat_history(
    user_id: int = Depends(verify_token),
    db: Session = Depends(get_db)
):
    try:
        rows = (
            db.query(ChatHistory)
            .filter(ChatHistory.user_id == user_id)
            .order_by(ChatHistory.id.desc())
            .all()
        )

        history = [
            {
                "id": row.id,
                "question": row.query,
                "answer": row.answer,
                "created_at": row.created_at
            }
            for row in rows
        ]

        return {
            "count": len(history),
            "history": history
        }

    except SQLAlchemyError:
        raise HTTPException(
            status_code=500,
            detail="Failed to fetch chat history"
        )


@router.get("/{history_id}")
def get_chat_by_id(
    history_id: int,
    user_id: int = Depends(verify_token),
    db: Session = Depends(get_db)
):
    try:
        row = (
            db.query(ChatHistory)
            .filter(
                ChatHistory.id == history_id,
                ChatHistory.user_id == user_id
            )
            .first()
        )

        if not row:
            raise HTTPException(
                status_code=404,
                detail="Chat history not found"
            )

        return {
            "id": row.id,
            "question": row.query,
            "answer": row.answer,
            "created_at": row.created_at
        }

    except HTTPException:
        raise

    except SQLAlchemyError:
        raise HTTPException(
            status_code=500,
            detail="Failed to fetch chat history"
        )


@router.delete("/{history_id}")
def delete_chat_history(
    history_id: int,
    user_id: int = Depends(verify_token),
    db: Session = Depends(get_db)
):
    try:
        row = (
            db.query(ChatHistory)
            .filter(
                ChatHistory.id == history_id,
                ChatHistory.user_id == user_id
            )
            .first()
        )

        if not row:
            raise HTTPException(
                status_code=404,
                detail="Chat history not found"
            )

        db.delete(row)
        db.commit()

        return {
            "message": "Chat history deleted successfully",
            "id": history_id
        }

    except HTTPException:
        raise

    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to delete chat history"
        )
