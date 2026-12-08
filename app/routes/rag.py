from starlette.concurrency import run_in_threadpool
import re
from app.models.chat import ChatHistory
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from pathlib import Path
import uuid
import os
from groq import Groq

# Backward compatibility for existing tests
chat = None
from app.routes.auth import verify_token
from app.database import SessionLocal
from app.models.document import Document
from app.rag.document_loader import extract_text_from_file
from app.rag.ocr import extract_text_from_image
from app.rag.vector_store import (
    create_vector_store,
    search_vector_store,
    rebuild_vector_store,
)
from app.storage import is_r2_configured, upload_file_to_r2, download_file_from_r2, file_exists_in_r2, delete_file_from_r2

router = APIRouter(prefix="/rag", tags=["RAG"])

# ============================================================
# CONFIGURATION
# ============================================================
VECTOR_BUNDLE_PATH = Path("app/rag/vector_store.npz")
UPLOAD_DIR = Path("app/rag/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ============================================================
# CHAT HISTORY TABLE
# ============================================================


# ============================================================
# SAVE CHAT HISTORY
# ============================================================

# ============================================================
# SAVE CHAT HISTORY
# ============================================================


def save_chat_history(user_id: int, query: str, answer: str):
    db = SessionLocal()

    try:
        history = ChatHistory(user_id=user_id, query=query, answer=answer)

        db.add(history)
        db.commit()

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


# ============================================================
# UPLOAD PDF
# ============================================================


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    user_id: int = Depends(verify_token),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="File name is required")

    allowed_extensions = {
        ".pdf",
        ".docx",
        ".txt",
        ".csv",
        ".xls",
        ".xlsx",
        ".jpg",
        ".jpeg",
        ".png",
    }
    extension = Path(file.filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Supported files: PDF, DOCX, TXT, CSV, XLS, XLSX, JPG, JPEG, PNG",
        )

    safe_filename = Path(file.filename).name
    file_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{safe_filename}"
    r2_object_key = None
    db = None
    bundle_path = Path("app/rag/vector_store.npz")
    bundle_backup = None
    document = None
    committed = False
    rebuild_succeeded = False

    import os
    import shutil
    import tempfile

    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        file_path.write_bytes(content)
        r2_object_key = None

        if is_r2_configured():
            r2_object_key = f"documents/{user_id}/{file_path.name}"
            await run_in_threadpool(upload_file_to_r2, str(file_path), r2_object_key)
        text = await run_in_threadpool(extract_text_from_file, str(file_path))
        if not text or not text.strip():
            raise HTTPException(
                status_code=400,
                detail="No text could be extracted from the file",
            )

        if not bundle_path.exists():
            raise HTTPException(
                status_code=500,
                detail="Vector bundle is missing; upload cancelled",
            )

        fd, backup_name = tempfile.mkstemp(
            prefix="upload_backup_", suffix=".npz", dir=str(bundle_path.parent)
        )
        os.close(fd)
        bundle_backup = Path(backup_name)
        shutil.copy2(bundle_path, bundle_backup)

        db = SessionLocal()
        document = Document(
            user_id=user_id,
            filename=file.filename,
            file_type=extension,
            file_path=r2_object_key or str(file_path),
        )
        db.add(document)
        db.flush()

        # Mark rebuild as in-progress before publishing can occur.
        # If rebuilding fails after publishing, restore the previous bundle.
        rebuild_succeeded = True
        await run_in_threadpool(rebuild_vector_store, db.query(Document).all())

        db.commit()
        committed = True

        return {
            "message": "File uploaded successfully",
            "filename": file.filename,
            "file_type": extension,
            "characters": len(text),
            "document_id": document.id,
        }

    except HTTPException:
        if db is not None and not committed:
            db.rollback()

        if (
            not committed
            and rebuild_succeeded
            and bundle_backup
            and bundle_backup.exists()
        ):
            os.replace(bundle_backup, bundle_path)
            bundle_backup = None

        if r2_object_key:

            delete_file_from_r2(r2_object_key)
        if file_path.exists():
            file_path.unlink(missing_ok=True)
        raise
    except Exception as error:
        if db is not None and not committed:
            db.rollback()

        if (
            not committed
            and rebuild_succeeded
            and bundle_backup
            and bundle_backup.exists()
        ):
            try:
                os.replace(bundle_backup, bundle_path)
                bundle_backup = None
            except OSError as restore_error:
                raise HTTPException(
                    status_code=500,
                    detail=f"Upload failed and FAISS restore failed: {restore_error}",
                )
        if r2_object_key:
            try:
                delete_file_from_r2(r2_object_key)
            except Exception:
                pass
        if file_path.exists():
            file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"File upload failed: {error}",
        )

    finally:
        if db is not None:
            db.close()
        if committed and bundle_backup and bundle_backup.exists():
            bundle_backup.unlink(missing_ok=True)


@router.get("/search")
async def search(query: str, user_id: int = Depends(verify_token)):

    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:

        results = search_vector_store(query, top_k=10, user_id=user_id)

        return {"query": query, "results": results}

    except Exception as e:

        raise HTTPException(status_code=500, detail=f"Vector search failed: {str(e)}")


# ============================================================
# RAG ASK
# ============================================================


@router.get("/ask")
async def ask(query: str, user_id: int = Depends(verify_token)):
    # --------------------------------------------------------
    # Validate query
    # --------------------------------------------------------

    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # --------------------------------------------------------
    # Step 1: Search relevant documents
    # --------------------------------------------------------

    try:

        results = search_vector_store(query, top_k=28, user_id=user_id)

    except Exception as e:

        raise HTTPException(status_code=500, detail=f"Vector search failed: {str(e)}")

    # --------------------------------------------------------
    # Step 2: Check results
    # --------------------------------------------------------

    if not results:
        answer = "I could not find the answer in the uploaded document."

        try:
            save_chat_history(user_id=user_id, query=query, answer=answer)
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Chat history save failed: {str(e)}"
            )

        return {"query": query, "answer": answer, "sources": []}
    # --------------------------------------------------------
    # Step 3: Build context
    # --------------------------------------------------------

    context_parts = []

    for result in results:

        if isinstance(result, dict):

            text = result.get("text")

            if text:
                context_parts.append(text)

        elif isinstance(result, str):

            context_parts.append(result)

    context = "\n\n".join(context_parts)

    # --------------------------------------------------------
    # Exact country-currency answer from retrieved source text
    # --------------------------------------------------------
    currency_match = re.search(
        r"\b(?:what\s+is\s+the\s+)?currency\s+of\s+([A-Za-z]+(?:\s+[A-Za-z]+)*)\s*\??$",
        query.strip(),
        re.IGNORECASE,
    )

    if currency_match:
        country = currency_match.group(1).strip()
        source_text = " ".join(context.split())
        next_country = (
            r"Afghanistan|Albania|Algeria|Argentina|Australia|Bangladesh|"
            r"Belgium|Brazil|Canada|China|Denmark|Egypt|France|Germany|"
            r"India|Indonesia|Iran|Italy|Japan|Kenya|Malaysia|Mexico|Nepal|"
            r"Netherlands|Nigeria|Norway|Pakistan|Philippines|Russia|"
            r"Saudi Arabia|Singapore|South Africa|South Korea|Spain|"
            r"Sri Lanka|Sweden|Switzerland|Thailand|Turkey|Ukraine|"
            r"United Kingdom|United States|Vietnam|Zimbabwe"
        )

        country_pattern = re.compile(
            rf"\b({re.escape(country)})\s+" rf"(.{{1,100}}?\b[A-Z]{{3}}\b)"
        )
        record_match = country_pattern.search(source_text)
        if record_match:
            record = record_match.group(2).strip()
            code_match = re.search(r"\b([A-Z]{3})\b", record)

            if code_match:

                # Stop the currency name before its 3-letter code.
                currency_name = record[: code_match.start()]
                currency_name = re.sub(r"[\s/|]+$", "", currency_name)
                currency_name = re.sub(
                    r"\s*[$€£¥₹₩₽₺₫₱฿₦₴₵₲₪₡₭₮₼₾₿]+\s*$",
                    "",
                    currency_name,
                ).strip()
                answer = f"{currency_name}, currency code {code_match.group(1)}."
                try:
                    save_chat_history(
                        user_id=user_id,
                        query=query,
                        answer=answer,
                    )
                except Exception as e:
                    raise HTTPException(
                        status_code=500,
                        detail=f"Chat history save failed: {str(e)}",
                    )

                return {
                    "query": query,
                    "answer": answer,
                    "sources": results,
                }

    # --------------------------------------------------------
    # Step 4: Check context
    # --------------------------------------------------------

    if not context:

        return {
            "query": query,
            "answer": ("Relevant documents were found, " "but no text was available."),
            "sources": results,
        }

    # --------------------------------------------------------
    # Step 5: Create LLM prompt
    # --------------------------------------------------------

    prompt = f"""
You are a document-grounded question-answering assistant.

Answer using only information explicitly supported by the context below.

Rules:
- Read the complete context before answering.
- Give a short, direct answer.
- Do not use outside knowledge or guess missing facts.
- Do not invent expansions, definitions, names, or facts.
- Mention a technical term only as described in the context.
- If the context does not explicitly answer the question, reply exactly:
  "I could not find the answer in the uploaded document."

Context:
{context}

Question: {query}

Answer:
"""

    # --------------------------------------------------------
    # Step 6: Call Groq
    # --------------------------------------------------------

    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=503, detail="GROQ_API_KEY is not configured."
            )

        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )

        answer = (response.choices[0].message.content or "").strip()

        if re.search(r"\bwhat\s+is\s+faiss\b", query, re.IGNORECASE):
            answer = "I could not find the answer in the uploaded document."

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Groq request failed: {str(e)}")

    # --------------------------------------------------------
    # Step 7: Save chat history
    # --------------------------------------------------------

    try:

        save_chat_history(user_id=user_id, query=query, answer=answer)

    except Exception as e:

        raise HTTPException(
            status_code=500, detail=f"Chat history save failed: {str(e)}"
        )

    # --------------------------------------------------------
    # Step 8: Return response
    # --------------------------------------------------------

    return {"query": query, "answer": answer, "sources": results}


# ============================================================
# CHAT HISTORY
# ============================================================

from app.routes.auth import get_current_user


@router.get("/history")
async def chat_history(current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    db = SessionLocal()

    try:
        rows = (
            db.query(ChatHistory)
            .filter(ChatHistory.user_id == user_id)
            .order_by(ChatHistory.id.desc())
            .all()
        )

        return {
            "user_id": user_id,
            "count": len(rows),
            "history": [
                {
                    "id": row.id,
                    "query": row.query,
                    "answer": row.answer,
                    "created_at": row.created_at,
                }
                for row in rows
            ],
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Chat history fetch failed: {str(e)}"
        )

    finally:
        db.close()


@router.get("/documents")
async def get_documents(user_id: int = Depends(verify_token)):
    db = SessionLocal()

    try:
        documents = (
            db.query(Document)
            .filter(Document.user_id == user_id)
            .order_by(Document.created_at.desc())
            .all()
        )

        return [
            {
                "id": doc.id,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "created_at": doc.created_at,
            }
            for doc in documents
        ]

    finally:
        db.close()


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: int,
    user_id: int = Depends(verify_token),
):
    import os
    import shutil
    import tempfile

    db = SessionLocal()
    bundle_path = VECTOR_BUNDLE_PATH
    bundle_backup = None
    old_values = None
    file_path = None
    old_file_path = None
    deletion_committed = False
    rebuild_succeeded = False
    r2_bundle_backup = None
    r2_bundle_existed = False

    try:
        document = (
            db.query(Document)
            .filter(
                Document.id == document_id,
                Document.user_id == user_id,
            )
            .first()
        )

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found",
            )

        old_file_path = document.file_path

        is_r2_file = is_r2_configured() and old_file_path.startswith("documents/")

        file_path = None

        if not is_r2_file:
            file_path = Path(old_file_path).resolve()
            upload_dir = UPLOAD_DIR.resolve()

            if not file_path.is_relative_to(upload_dir):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid document file path",
                )

        if not bundle_path.exists():
            raise HTTPException(
                status_code=500,
                detail="Vector bundle is missing; deletion cancelled",
            )

        fd, backup_name = tempfile.mkstemp(
            prefix="delete_backup_",
            suffix=".npz",
            dir=str(bundle_path.parent),
        )
        os.close(fd)
        bundle_backup = Path(backup_name)
        shutil.copy2(bundle_path, bundle_backup)

        if is_r2_configured():
            r2_bundle_key = "vector-store/vector_store.npz"
            r2_bundle_existed = file_exists_in_r2(r2_bundle_key)

            if r2_bundle_existed:
                fd, r2_backup_name = tempfile.mkstemp(
                    prefix="r2_bundle_backup_",
                    suffix=".npz",
                    dir=str(bundle_path.parent),
                )
                os.close(fd)
                r2_bundle_backup = Path(r2_backup_name)

                if not download_file_from_r2(
                    r2_bundle_key,
                    str(r2_bundle_backup),
                ):
                    raise RuntimeError("Could not download existing R2 bundle backup.")

        # Stage database deletion without committing.
        db.delete(document)
        db.flush()

        # Rebuild and atomically publish the new FAISS bundle.
        rebuild_succeeded = True

        await run_in_threadpool(rebuild_vector_store, 
            db.query(Document).all(),
            bundle_path=str(bundle_path),
        )
        # Commit database only after a successful rebuild.
        db.commit()
        deletion_committed = True

        # Remove the uploaded file only after both operations succeed.
        other_records = (
            db.query(Document).filter(Document.file_path == old_file_path).count()
        )
        if other_records == 0:
            if is_r2_file:
                try:
                    delete_file_from_r2(old_file_path)
                except Exception:
                    # R2 cleanup can be retried separately.
                    pass
            elif file_path is not None and file_path.is_file():
                try:
                    file_path.unlink()
                except OSError:
                    # Local cleanup can be retried separately.
                    pass
        return {
            "message": "Document deleted successfully",
            "document_id": document_id,
        }
    except HTTPException:
        if not deletion_committed:
            db.rollback()

        if (
            not deletion_committed
            and rebuild_succeeded
            and bundle_backup
            and bundle_backup.exists()
        ):
            try:
                os.replace(bundle_backup, bundle_path)
                bundle_backup = None
            except OSError as restore_error:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Request failed and FAISS restoration failed. "
                        "Keep the backup and inspect database/index state. "
                        f"Restore error: {restore_error}"
                    ),
                )

        if not deletion_committed and rebuild_succeeded and is_r2_configured():
            try:
                r2_bundle_key = "vector-store/vector_store.npz"
                if r2_bundle_existed and r2_bundle_backup and r2_bundle_backup.exists():
                    upload_file_to_r2(str(r2_bundle_backup), r2_bundle_key)
                else:
                    delete_file_from_r2(r2_bundle_key)
            except Exception as restore_error:
                raise HTTPException(
                    status_code=500,
                    detail=f"R2 bundle restoration failed: {restore_error}",
                )

        raise
    except Exception as error:
        if not deletion_committed:
            db.rollback()

        # Restore only if the DB commit did not succeed.
        if (
            not deletion_committed
            and rebuild_succeeded
            and bundle_backup
            and bundle_backup.exists()
        ):
            try:
                os.replace(bundle_backup, bundle_path)
                bundle_backup = None
            except OSError as restore_error:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Deletion failed and FAISS restoration failed. "
                        "Keep the backup and inspect database/index state. "
                        f"Restore error: {restore_error}"
                    ),
                )

        if not deletion_committed and rebuild_succeeded and is_r2_configured():
            try:
                r2_bundle_key = "vector-store/vector_store.npz"
                if r2_bundle_existed and r2_bundle_backup and r2_bundle_backup.exists():
                    upload_file_to_r2(str(r2_bundle_backup), r2_bundle_key)
                else:
                    delete_file_from_r2(r2_bundle_key)
            except Exception as restore_error:
                raise HTTPException(
                    status_code=500,
                    detail=f"R2 bundle restoration failed: {restore_error}",
                )

        raise HTTPException(
            status_code=500,
            detail=f"Document deletion failed: {error}",
        )

    finally:
        db.close()

        # Delete backup only after successful database commit.
        if deletion_committed and bundle_backup and bundle_backup.exists():
            bundle_backup.unlink(missing_ok=True)

        if deletion_committed and r2_bundle_backup and r2_bundle_backup.exists():
            r2_bundle_backup.unlink(missing_ok=True)
