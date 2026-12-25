"""File boundaries shared by all local synchronous inference routes."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
import logging, uuid, cv2
from fastapi import HTTPException
from algorithms.common import TMP

GATE = RLock()
log = logging.getLogger("qc03.api")


@contextmanager
def inputs(**files):
    with TemporaryDirectory(dir=TMP) as work:
        paths = {}
        for key, file in files.items():
            if file is None:
                paths[key] = None
                continue
            limit = (32 if key == "audio" else 16) * 2**20
            if file.size and file.size > limit:
                raise HTTPException(413, "上传文件过大")
            body = file.file.read(limit + 1)
            if len(body) > limit:
                raise HTTPException(413, "上传文件过大")
            if not body:
                raise HTTPException(422, "上传文件为空")
            p = Path(work) / (key + (".wav" if key == "audio" else ".img"))
            p.write_bytes(body)
            paths[key] = p
        yield paths


@contextmanager
def checked(name):
    event = uuid.uuid4().hex[:12]
    try:
        with GATE:
            yield
    except HTTPException:
        raise
    except FileNotFoundError as e:
        log.warning("%s %s missing artifact %s", event, name, Path(e.filename or "resource").name)
        raise HTTPException(
            503,
            {
                "code": "RESOURCE_MISSING",
                "message": "本机缺少必要模型或样本，请核对本地资源清单。",
                "event": event,
            },
        ) from None
    except (ValueError, cv2.error, OSError, TypeError) as e:
        log.warning("%s %s rejected %s", event, name, type(e).__name__)
        msg = (
            str(e).splitlines()[0][:150]
            if isinstance(e, ValueError) and str(e) and "validation error" not in str(e)
            else "文件格式或参数无效，请核对输入及标定信息"
        )
        if "/" in msg or "\\" in msg:
            msg = "文件无法解析或参数无效"
        raise HTTPException(
            422, {"code": "INVALID_INPUT", "message": msg, "event": event}
        ) from None
    except Exception:
        log.exception("%s %s inference error", event, name)
        raise HTTPException(
            503,
            {"code": "INFERENCE_FAILED", "message": "推理未完成，已阻止自动判定。", "event": event},
        ) from None
