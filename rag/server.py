"""OpenAI-compatible endpoint for the Vercel frontend.

Same contract the old rag_server exposed (POST /v1/chat/completions), so nothing
on the frontend changes except VAST_API_URL. `citations` is an extra top-level
field -- clients that ignore it are unaffected.
"""
import asyncio
import json
import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import iterate_in_threadpool

import config as C
from task_answers import ATTACHED, checked_format, ContextLimit, InvalidAnswer, validate_record
from api_keys import KeyAuth, KeyAuthError
from request_shape import (history_and_context, last_question,
                           normalize_messages)
from pipeline import (UpstreamUnavailable, get_rag, history_len,
                      last_usage, stream_answer)

app = FastAPI(title="Tomaris legal RAG")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# Per-customer keys (TOMARIS_API_KEYS env). Empty env = open mode, unchanged
# behavior for the frontend and demo scripts.
_keyauth = KeyAuth.from_env()


@app.middleware("http")
async def tolerate_doubled_base(request: Request, call_next):
    """Accept a base URL that already includes the endpoint path.

    Clients configured with VAST_API_URL=".../v1/chat/completions" append their
    own "/v1/..." and arrive as "/v1/chat/completions/v1/models". Rather than
    404 and look like an outage, strip the duplicated prefix.
    """
    path = request.url.path
    marker = "/v1/chat/completions/v1/"
    if marker in path:
        request.scope["path"] = path[path.index(marker) + len("/v1/chat/completions"):]
    return await call_next(request)


@app.on_event("startup")
def warm():
    idx = get_rag().index
    print(f"[ready] {len(idx.articles)} articles, {len(idx.slugs)} codes")


@app.get("/health")
def health():
    idx = get_rag().index
    return {"ok": True, "articles": len(idx.articles), "codes": len(idx.slugs)}


@app.get("/v1/models")
def models():
    """OpenAI-compatible model list.

    Clients probe this to decide whether a backend is reachable -- without it
    the frontend reports "not connected" and falls back to demo responses even
    though chat completions work.
    """
    return {
        "object": "list",
        "data": [{
            "id": C.VLLM_MODEL,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "tomaris",
        }],
    }


@app.get("/v1/usage")
def usage(req: Request):
    """Today's request/token counters for the caller's own key.

    Identified without the daily-cap check so an over-limit customer can
    still see when their limit resets.
    """
    try:
        key_id = _keyauth.authorize(req, check_cap=False)
    except KeyAuthError as e:
        return JSONResponse(status_code=e.status, content=e.body())
    if not key_id:
        return {"error": "no API keys configured -- open mode"}
    return _keyauth.usage_for(key_id)


@app.post("/retrieve")
async def retrieve(req: Request):
    """Top-k hybrid retrieval without generation.

    What eval_recall.py --url probes, so the recall harness can finally
    measure the live box instead of dying on 404. No model call, but it does
    run embeddings, so it sits behind the same API keys and counters.
    """
    try:
        body = await req.json()
        query = body.get("query") or body.get("question") or ""
        k = int(body.get("k") or C.TOP_K)
    except Exception:
        return JSONResponse(status_code=400,
                            content={"error": "invalid JSON body"})
    if not isinstance(query, str) or not query.strip():
        return JSONResponse(status_code=400, content={"error": "empty query"})
    try:
        _keyauth.admit(req)
    except KeyAuthError as e:
        return JSONResponse(status_code=e.status, content=e.body())
    rag = await run_in_threadpool(get_rag)
    expanded = await run_in_threadpool(rag.expander.expand, query)
    keys, _ = await run_in_threadpool(rag.retriever.search, expanded)
    return {"results": [{"code": slug, "article_id": aid} for slug, aid in keys[:k]]}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    try:
        body = await req.json()
        # Coerced before anything is counted against the caller's daily cap,
        # and inside this guard so a malformed body is a 400, never a 500.
        # See request_shape.py for the "content": null crash this replaces.
        messages = normalize_messages(body.get("messages"))
        question = last_question(messages)
        fmt = checked_format(body.get("response_format"))
        if not question.strip() or messages[-1].get("role") != "user":
            # Rejected BEFORE admit(): an empty body is a client bug, and it
            # used to cost the caller one of their metered daily requests.
            return JSONResponse(status_code=400, content={
                "error": {"type": "invalid_request_error",
                          "message": "messages must contain a non-empty user message."}})
    except Exception:
        return JSONResponse(status_code=400, content={
            "error": {"type": "invalid_request_error",
                      "message": "Check the messages array and response format."}})
    try:
        key_id = _keyauth.admit(req)
    except KeyAuthError as e:
        return JSONResponse(status_code=e.status, content=e.body())
    # earlier turns also let a follow-up like "va 12-moddasi-chi?" inherit its code
    history, context = history_and_context(messages, C.HISTORY_TURNS)
    # bool("false") is True. OpenAI clients that stringify the flag -- and the
    # curl examples in the README -- would silently get SSE while asking for JSON.
    _stream = body.get("stream")
    want_stream = (_stream.strip().lower() not in ("", "false", "0", "no")
                   if isinstance(_stream, str) else bool(_stream))

    t0 = time.time()

    def run():
        result = get_rag()(question=question, context=context, history=history, response_format=fmt)
        if not result.answer.strip():
            raise InvalidAnswer("Empty reply")
        if fmt:
            validate_record(result.answer, fmt)
        try:
            with open(C.CHAT_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "t": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "question": question.partition(ATTACHED)[0],
                    "mode": result.mode,
                    "answer": result.answer,
                    "citations": [c for c in result.citations if "excerpt" not in c],
                    "seconds": round(time.time() - t0, 1),
                }, ensure_ascii=False) + "\n")
        except Exception as e:                  # logging must never break a reply
            print(f"[chat-log failed] {e}")
        return result

    if want_stream:
        # Generation happens INSIDE the generator, and the first chunk goes out
        # before it starts. Building the answer first made time-to-first-byte
        # equal to full generation (~30s on the semantic path), so clients hit
        # their own timeout and showed "couldn't reach the model" while the
        # server was happily producing a correct answer.
        #
        # The sync stream_answer (CPU embeddings + sync OpenAI iteration) runs
        # in the threadpool via iterate_in_threadpool and lands on a queue; the
        # async generator then only touches the event loop between items and
        # can emit a keep-alive comment every HEARTBEAT_SECONDS while the
        # first token is still being computed (retrieval + rewrite can take
        # 10s+). Without that, one stream froze /health for every other client.
        async def sse():
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            base = {"id": cid, "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": C.VLLM_MODEL}

            def frame(delta, finish=None, extra=None):
                d = {**base, "choices": [{"index": 0, "delta": delta,
                                          "finish_reason": finish}]}
                if extra:
                    d.update(extra)
                return f"data: {json.dumps(d, ensure_ascii=False)}\n\n"

            yield frame({"role": "assistant"})      # flushes immediately

            queue: asyncio.Queue = asyncio.Queue()

            async def produce():
                try:
                    rag = await run_in_threadpool(get_rag)
                    async for kind, payload in iterate_in_threadpool(
                            stream_answer(rag, question, context=context,
                                          history=history, response_format=fmt)):
                        await queue.put((kind, payload))
                except Exception as e:               # surfaced by the consumer
                    await queue.put(("__error__", e))
                finally:
                    await queue.put(("__end__", None))

            producer = asyncio.create_task(produce())
            done, usage = None, {}
            try:
                while True:
                    try:
                        kind, payload = await asyncio.wait_for(
                            queue.get(), timeout=C.HEARTBEAT_SECONDS)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"     # SSE comment, clients skip it
                        continue
                    if kind == "__end__":
                        break
                    if kind == "__error__":
                        raise payload
                    if kind == "done":
                        done = payload
                    elif kind == "reasoning":
                        continue
                    elif kind == "usage":
                        usage = payload
                    else:
                        if not fmt:
                            yield frame({"content": payload})
                if not done or not done["answer"].strip():
                    raise InvalidAnswer("Empty reply")
                if fmt:
                    validate_record(done["answer"], fmt)
                    yield frame({"content": done["answer"]})
            except Exception as exc:
                code = "context_length_exceeded" if isinstance(exc, ContextLimit) else "incomplete_response"
                print(f"[stream-failed] {type(exc).__name__}")
                error = {"error": {"type": code, "message": "Could not produce a complete answer"}}
                yield f"data: {json.dumps(error)}\n\n"
                yield "data: [DONE]\n\n"
                return
            finally:
                producer.cancel()

            if usage:
                # real upstream token counts (vLLM trailing usage chunk)
                _keyauth.add_usage(key_id, usage.get("prompt_tokens", 0),
                                   usage.get("completion_tokens", 0))
            try:
                with open(C.CHAT_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "t": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "question": question.partition(ATTACHED)[0], "mode": done["mode"],
                        "answer": done["answer"],
                        "citations": [c for c in done["citations"] if "excerpt" not in c],
                        "seconds": round(time.time() - t0, 1),
                    }, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"[chat-log failed] {e}")

            yield frame({}, "stop", {"citations": done["citations"],
                                     "retrieval_mode": done["mode"],
                                     "usage": usage or None})
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no",
                                          "Connection": "keep-alive"})

    try:
        # run() blocks for the whole generation (up to a minute). Straight on
        # the event loop that freezes every other request -- /health, streams,
        # even the instant deterministic answers -- until it finishes.
        _before = await run_in_threadpool(history_len)
        result = await run_in_threadpool(run)
        nonstream_usage = getattr(result, "usage", None) or await run_in_threadpool(last_usage, _before)
        if nonstream_usage:
            _keyauth.add_usage(key_id, nonstream_usage["prompt_tokens"],
                               nonstream_usage["completion_tokens"])
    except ContextLimit:
        return JSONResponse(status_code=413, content={"error": {
            "type": "context_length_exceeded", "message": "Shorten the document or conversation"}})
    except InvalidAnswer:
        return JSONResponse(status_code=502, content={"error": {
            "type": "incomplete_response", "message": "Could not produce a complete answer"}})
    except UpstreamUnavailable as e:
        print(f"[upstream-unavailable] {e}")
        return JSONResponse(
            status_code=503,
            content={
                "error": {"type": "upstream_unavailable", "message": str(e)},
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Til modeli hozircha ishga tushmoqda. "
                                   "Bir necha daqiqadan soʻng qayta urinib koʻring.",
                    },
                    "finish_reason": "stop",
                }],
            },
        )
    except Exception as e:
        # Anything unexpected must still answer with a parseable body -- a raw
        # 500 with a traceback is what the demo curl showed on bad input.
        print(f"[request-failed] {type(e).__name__}: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "error": {"type": "server_error",
                          "message": "Javob tayyorlashda xatolik yuz berdi. "
                                     "Qayta urinib koʻring."},
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant",
                                "content": "Javob tayyorlashda xatolik yuz berdi. "
                                           "Qayta urinib koʻring."},
                    "finish_reason": "stop",
                }],
            },
        )

    return JSONResponse(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": C.VLLM_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result.answer,
                        "reasoning_content": "",
                    },
                    "finish_reason": "stop",
                }
            ],
            # Real counts when the model was called; the override and
            # deterministic paths legitimately consume none.
            "usage": nonstream_usage or {
                "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "citations": result.citations,
            "retrieval_mode": result.mode,
        }
    )
