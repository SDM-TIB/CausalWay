"""A cached, traced LLM client shared by GES-Prior's KG prompt and the LLM baselines.

Why a cache keyed by the request
--------------------------------
Every answer is stored under ``sha256(LLM settings + request)``. Rerunning a method
on the same instance therefore costs nothing and gives the same graph, and a
method's *algorithm* can be timed offline while its *LLM latency* is measured
separately (``experiments/sota/replay.py``). Two stores, because the two prompt
families were collected with two key layouts and the keys must not change:

    chat    {**settings, **params, "messages": [...]}   ->  <cache>/chat/<k[:2]>/<k>.json
    prior   {**settings, "prompt": "..."}               ->  <cache>/prior/<k>.json

``params`` are per-request overrides (e.g. ``temperature=1.0`` for sampling) and
*replace* the setting of the same name inside the key dict. ``attempt`` > 1 enters
the key only, so a second sample of the same prompt is a separate answer.

Why a trace with rounds
-----------------------
A method's LLM cost has two different wall-clock readings. If its calls must be
made one after another (each prompt contains the previous answer), the waiting
time is the *sum* of the latencies. If a set of calls does not depend on each
other's answers, they can be sent at once and the set costs its *slowest* call.
Each call is recorded with a round id: by default every call opens a new round
(sequential, the conservative reading), and a method opts in to parallelism with
``with chat.parallel("label"):`` around calls that are provably independent. The
experiments then report, per run,

    L_seq = sum of all call latencies                  (one call at a time)
    L_par = sum over rounds of the slowest call        (unbounded concurrency)

and the measured wall time of each round at a fixed concurrency cap. The same
rule is applied to every method; which calls a method may batch is argued in its
module docstring, not decided here.

Offline mode
------------
``offline=True`` never calls an API: a missing answer raises :class:`CacheMiss`
(deliberately *not* a ``RuntimeError``, so a method's "the LLM gave no usable
answer" handler cannot swallow it). The baselines catch it only where the
original run's invalid answers were, by design, never cached; they count it in
``chat.stats["cache_misses"]`` so a run can be checked against its reference.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

__all__ = ["LLMS", "CacheMiss", "LLMFailure", "Chat", "LiveClient", "settings_of", "chat_key", "prior_key"]

Messages = Union[str, List[Dict[str, Any]]]

# LLM settings exactly as they entered the cache keys when the answers were collected.
# ``extra_body`` and ``key_env`` are request details, not part of the key.
LLMS: Dict[str, Dict[str, Any]] = {
    # GLM Coding Plan endpoint. GLM-5.3-Flash always reasons; "low" is the reasoning effort.
    # It returns no log-probabilities, so LLM-greedy uses its sampling variant with it.
    "glm-5.3-flash": dict(
        model="glm-5.3-flash", base_url="https://open.bigmodel.cn/api/coding/paas/v4", api="openai",
        temperature=0.0, top_p=1.0, max_tokens=20000, thinking="low",
        extra_body={"thinking": {"type": "enabled"}, "reasoning_effort": "low"},
        key_env="ZHIPU_API_KEY", logprobs=False,
    ),
    # DeepSeek's API id "deepseek-flash" has served DeepSeek-V4.1-Flash-1017 since 2026-10-19; the
    # request is the same as the earlier model's, so the "snapshot" tag enters the key and keeps the
    # two models' answers apart. Thinking off, logprobs available (LLM-greedy: logprob scoring).
    # The API id names no snapshot, so a live request reaches whatever model DeepSeek serves on that
    # day: every live reply records the ``model`` the server reports (``Reply.served_model``).
    "deepseek-v4.1-flash": dict(
        model="deepseek-flash", base_url="https://api.deepseek.com", api="openai",
        temperature=0.0, top_p=1.0, max_tokens=20000, thinking=False, snapshot="DeepSeek-V4.1-Flash-1017",
        extra_body={"thinking": {"type": "disabled"}},
        key_env="DEEPSEEK_API_KEY", logprobs=True,
    ),
}
_KEY_FIELDS = ("model", "base_url", "api", "temperature", "top_p", "max_tokens", "thinking")


class CacheMiss(Exception):
    """Offline mode and no cached answer for this request."""


class LLMFailure(RuntimeError):
    """The API never returned a usable answer (after the retries)."""


def settings_of(llm: str) -> Dict[str, Any]:
    cfg = LLMS[llm]
    out = {k: cfg[k] for k in _KEY_FIELDS}
    if cfg.get("snapshot"):
        out["snapshot"] = cfg["snapshot"]
    return out


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def chat_key(llm: str, messages: List[dict], params: Optional[dict] = None) -> str:
    return _sha({**settings_of(llm), **(params or {}), "messages": messages})


def prior_key(llm: str, prompt: str) -> str:
    return _sha({**settings_of(llm), "prompt": prompt})


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------
# Live requests
# ---------------------------------------------------------------------------------------------
@dataclass
class Reply:
    text: str
    reasoning: Optional[str]
    usage: Dict[str, int]
    finish_reason: Optional[str]
    latency: float               # seconds of the successful request
    waited: float = 0.0          # seconds spent backing off rate-limit refusals before it
    n_limited: int = 0           # rate-limit refusals before it
    logprobs: Optional[list] = None
    served_model: Optional[str] = None        # the ``model`` field of the response
    fingerprint: Optional[str] = None         # ``system_fingerprint``, where the API sends one
    reasoning_tokens: Optional[int] = None    # part of usage["output"], where the API reports it


class LiveClient:
    """One OpenAI-compatible endpoint. Rate-limit refusals (HTTP 429) are waited out and
    retried without counting as attempts; their waiting time is reported separately from the
    latency of the request that finally succeeded."""

    def __init__(self, llm: str, api_key: Optional[str] = None, timeout: float = 1200.0,
                 max_limited: int = 60):
        from openai import OpenAI
        cfg = LLMS[llm]
        key = api_key or os.environ.get(cfg["key_env"], "").strip()
        if not key:
            raise RuntimeError(f"{cfg['key_env']} is not set: no live client for {llm}")
        self.llm, self.cfg, self.max_limited = llm, cfg, max_limited
        self.client = OpenAI(api_key=key, base_url=cfg["base_url"], timeout=timeout, max_retries=0)

    def request(self, messages: List[dict], params: Optional[dict] = None) -> dict:
        """The request body, built as the answers in the cache were requested."""
        cfg, params = self.cfg, dict(params or {})
        body = {"model": cfg["model"], "max_tokens": params.pop("max_tokens", None) or cfg["max_tokens"]}
        temperature = params.pop("temperature", cfg["temperature"])
        top_p = params.pop("top_p", cfg["top_p"])
        body.update(params)
        body.update({"messages": messages, "temperature": temperature, "top_p": top_p})
        if cfg.get("extra_body"):
            body["extra_body"] = dict(cfg["extra_body"])
        return body

    def send(self, messages: List[dict], params: Optional[dict] = None) -> Reply:
        import openai
        body = self.request(messages, params)
        waited, n_limited, backoff = 0.0, 0, 2.0
        while True:
            t0 = time.time()
            try:
                r = self.client.chat.completions.create(**body)
            except openai.RateLimitError as e:
                if "1113" in str(e):            # Zhipu: no balance / no package left; never retried
                    raise LLMFailure(f"{self.llm}: quota exhausted ({e})") from e
                n_limited += 1
                if n_limited > self.max_limited:
                    raise LLMFailure(f"{self.llm}: {n_limited} rate-limit refusals in a row") from e
                time.sleep(backoff)
                waited += time.time() - t0
                backoff = min(backoff * 1.5, 30.0)
                continue
            latency = time.time() - t0
            m, u = r.choices[0].message, r.usage
            lp = None
            try:
                content = r.choices[0].logprobs.content
                lp = [{"token": t.token, "logprob": t.logprob,
                       "top": [[x.token, x.logprob] for x in (t.top_logprobs or [])]} for t in content[:6]]
            except (AttributeError, TypeError, IndexError):
                pass
            details = getattr(u, "completion_tokens_details", None) if u else None
            return Reply(text=m.content or "", reasoning=getattr(m, "reasoning_content", None),
                         usage={"input": u.prompt_tokens, "output": u.completion_tokens} if u else {},
                         finish_reason=r.choices[0].finish_reason, latency=latency, waited=waited,
                         n_limited=n_limited, logprobs=lp, served_model=getattr(r, "model", None),
                         fingerprint=getattr(r, "system_fingerprint", None),
                         reasoning_tokens=getattr(details, "reasoning_tokens", None))


# ---------------------------------------------------------------------------------------------
# Chat: cache + trace
# ---------------------------------------------------------------------------------------------
@dataclass
class Call:
    round: int
    label: str
    store: str                   # "chat" | "prior"
    key: str
    cached: bool
    input: int = 0
    output: int = 0
    latency: Optional[float] = None      # live calls only


class Chat:
    """Cached, traced access to one registered LLM (module docstring)."""

    def __init__(self, llm: str = "glm-5.3-flash", cache_dir: Union[str, Path] = "experiments/sota/cache",
                 offline: bool = True, max_retries: int = 4, client: Optional[LiveClient] = None):
        if llm not in LLMS:
            raise KeyError(f"unknown LLM {llm!r}; registered: {list(LLMS)}")
        self.llm, self.cache_dir, self.offline = llm, Path(cache_dir), offline
        self.max_retries = max_retries
        self._client = client
        self.trace: List[Call] = []
        # t_chat: seconds spent inside record() / prior() (cache reads, or live requests), so a
        # caller can report its compute time without them
        self.stats = {"calls": 0, "api_calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_misses": 0,
                      "t_chat": 0.0}
        self._lock = threading.Lock()
        self._round = -1
        self._fixed_round: Optional[int] = None
        self._label = "seq"

    # -- rounds -----------------------------------------------------------------------------
    @contextlib.contextmanager
    def parallel(self, label: str) -> Iterator[None]:
        """Calls inside the block share one round: none of them reads another's answer."""
        with self._lock:
            self._round += 1
            prev = (self._fixed_round, self._label)
            self._fixed_round, self._label = self._round, label
        try:
            yield
        finally:
            with self._lock:
                self._fixed_round, self._label = prev

    def _next_round(self) -> tuple:
        with self._lock:
            if self._fixed_round is not None:
                return self._fixed_round, self._label
            self._round += 1
            return self._round, "seq"

    def _log(self, store: str, key: str, rec: Optional[dict], cached: bool, latency=None) -> None:
        rnd, label = self._next_round()
        u = (rec or {}).get("usage") or {}
        c = Call(rnd, label, store, key, cached, int(u.get("input", 0) or 0), int(u.get("output", 0) or 0), latency)
        with self._lock:
            self.trace.append(c)
            self.stats["calls"] += 1
            self.stats["input_tokens"] += c.input
            self.stats["output_tokens"] += c.output

    def trace_rows(self) -> List[dict]:
        return [c.__dict__.copy() for c in self.trace]

    # -- the two stores ---------------------------------------------------------------------
    def _client_or_fail(self) -> LiveClient:
        if self._client is None:
            self._client = LiveClient(self.llm)
        return self._client

    def record(self, prompt: Messages, validate: Optional[Callable[[dict], bool]] = None, attempt: int = 1,
               **params) -> dict:
        t0 = time.perf_counter()
        try:
            return self._record(prompt, validate, attempt, **params)
        finally:
            with self._lock:
                self.stats["t_chat"] += time.perf_counter() - t0

    def _record(self, prompt: Messages, validate: Optional[Callable[[dict], bool]] = None, attempt: int = 1,
               **params) -> dict:
        """Cached chat record {"response", "usage", "logprobs", ...} of `prompt` (a string or messages).

        `validate` receives a fresh record; an invalid answer is re-asked and never cached.
        """
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        key = chat_key(self.llm, messages, params if attempt == 1 else {**params, "attempt": attempt})
        path = self.cache_dir / "chat" / key[:2] / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            self._log("chat", key, rec, cached=True)
            return rec
        if self.offline:
            with self._lock:
                self.stats["cache_misses"] += 1
            raise CacheMiss(f"{self.llm} chat {key[:12]}: {str(messages[-1].get('content'))[:160]!r}")
        client, error = self._client_or_fail(), None
        for _ in range(self.max_retries):
            try:
                reply = client.send(messages, params)
            except LLMFailure:
                raise
            except Exception as e:          # network / server errors: retry
                error = f"{type(e).__name__}: {e}"
                time.sleep(2)
                continue
            self.stats["api_calls"] += 1
            rec = {"key": key, "llm": settings_of(self.llm), "params": params, "messages": messages,
                   "response": reply.text, "usage": reply.usage, "finish_reason": reply.finish_reason,
                   "logprobs": reply.logprobs, "reasoning": reply.reasoning}
            if attempt != 1:
                rec["attempt"] = attempt
            if validate is not None and not validate(rec):
                error = f"invalid answer: {reply.text[:200]!r}"
                continue
            _write_json(path, rec)
            self._log("chat", key, rec, cached=False, latency=reply.latency)
            return rec
        raise LLMFailure(f"{self.llm}: no usable answer after {self.max_retries} attempts: {error}")

    def __call__(self, prompt: Messages, validate: Optional[Callable[[str], bool]] = None, attempt: int = 1) -> str:
        check = None if validate is None else (lambda rec: validate(rec["response"]))
        return self.record(prompt, check, attempt=attempt)["response"]

    def prior(self, prompt: str, parse: Callable[[str], Optional[dict]]) -> dict:
        t0 = time.perf_counter()
        try:
            return self._prior(prompt, parse)
        finally:
            with self._lock:
                self.stats["t_chat"] += time.perf_counter() - t0

    def _prior(self, prompt: str, parse: Callable[[str], Optional[dict]]) -> dict:
        """Cached record {"probabilities", "response", ...} of a GES-Prior pair prompt.

        Raises :class:`LLMFailure` if no answer parses (failures are not cached).
        """
        key = prior_key(self.llm, prompt)
        path = self.cache_dir / "prior" / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            self._log("prior", key, rec, cached=True)
            return rec
        if self.offline:
            with self._lock:
                self.stats["cache_misses"] += 1
            raise CacheMiss(f"{self.llm} prior {key[:12]}")
        client, error = self._client_or_fail(), None
        for _ in range(self.max_retries):
            try:
                reply = client.send([{"role": "user", "content": prompt}])
            except LLMFailure:
                raise
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                time.sleep(2)
                continue
            self.stats["api_calls"] += 1
            probs = parse(reply.text)
            if probs is None:
                error = "could not extract the three probabilities"
                continue
            rec = {"key": key, "llm": settings_of(self.llm), "probabilities": probs, "response": reply.text,
                   "reasoning": reply.reasoning, "usage": reply.usage, "prompt": prompt}
            _write_json(path, rec)
            self._log("prior", key, rec, cached=False, latency=reply.latency)
            return rec
        raise LLMFailure(f"{self.llm}: no parsable prior answer after {self.max_retries} attempts: {error}")
