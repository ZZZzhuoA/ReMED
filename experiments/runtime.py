"""BM25 construction diagnostics and optional OpenAI-compatible transport."""
from collections import Counter
from http.client import IncompleteRead
import json
import math
import os
import re
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def words(question):
    return Counter(re.findall(r"[a-z0-9]+", question.lower()))


class Memory:
    """BM25 over old questions. Each retrieved item contributes its verified SQL."""

    def __init__(self, examples):
        self.documents = [(example, words(example["question"])) for example in examples]
        self.average_length = sum(sum(doc.values()) for _, doc in self.documents) / len(examples)
        self.frequency = Counter(term for _, doc in self.documents for term in doc)

    def search(self, question, k):
        terms = words(question)
        scored = []
        for item, doc in self.documents:
            norm = 1.2 * (0.25 + 0.75 * sum(doc.values()) / self.average_length)
            score = sum(
                math.log1p((len(self.documents) - self.frequency[t] + 0.5) /
                           (self.frequency[t] + 0.5)) * doc[t] * 2.2 / (doc[t] + norm)
                for t in sorted(terms.keys() & doc.keys())
            )
            if score:
                scored.append((score, item))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["question_id"]))
        return [item for _, item in scored[:k]]


def thinking_off(model):
    """Models whose thinking mode the memory experiments switch off."""
    return model == "deepseek-flash" or model.lower().startswith("qwen3")


def request_completion(args, token, messages, max_tokens):
    payload = {"model": args.model, "messages": messages}
    if max_tokens is not None:
        payload.update(temperature=getattr(args, "temperature", 0), max_tokens=max_tokens)
        if getattr(args, "disable_thinking", False):
            if args.model.startswith("deepseek"):
                payload["thinking"] = {"type": "disabled"}
            else:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = Request(args.base_url.rstrip("/") + "/chat/completions", data, headers)
    attempts = getattr(args, "retries", 3)
    for attempt in range(attempts):
        last = attempt == attempts - 1
        try:
            with urlopen(request, timeout=args.request_timeout) as response:
                payload = json.load(response)
            choice = payload["choices"][0]
            return (choice["message"].get("content") or "", payload.get("usage"),
                    choice.get("finish_reason"))
        except HTTPError as exc:
            if exc.code not in {408, 429, 500, 502, 503, 504} or last:
                body = exc.read(8192).decode("utf-8", errors="replace")
                if token:
                    body = body.replace(token, "[redacted]")
                try:
                    payload = json.loads(body)
                except ValueError:
                    payload = {}
                error = payload.get("error", payload) if isinstance(payload, dict) else {}
                if isinstance(error, dict):
                    detail = " ".join(str(error[key]) for key in ("code", "param", "message")
                                      if error.get(key) is not None)
                else:
                    detail = str(error)
                detail = " ".join((detail or body).split())[:800]
                raise RuntimeError(f"Model endpoint returned HTTP {exc.code}"
                                   + (f": {detail}" if detail else "")) from exc
        except (OSError, IncompleteRead) as exc:
            if last:
                raise RuntimeError(f"Model endpoint unavailable: {exc}") from exc
            print(f"Model connection interrupted ({type(exc).__name__}). Retrying.", flush=True)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            if last:
                raise RuntimeError(f"Malformed model response: {exc}") from exc
            print(f"Malformed model response ({type(exc).__name__}). Retrying.", flush=True)
        time.sleep(min(2 ** attempt, 60))


def load_env(path):
    """Read this runner's simple KEY=value settings. Exported variables take precedence."""
    allowed = {"LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "NO_PROXY"}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            raise ValueError(f"Expected KEY=value in {path} at line {number}")
        if key not in allowed:
            continue
        if value[:1] in {"'", '"'} and value[-1:] == value[:1]:
            value = value[1:-1]
        os.environ.setdefault(key, value)
