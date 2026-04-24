from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request

from PIL import Image


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?(</think>\s*|$)", "", text, flags=re.DOTALL).strip()


@dataclass
class LMStudioClient:
    base_url: str = "http://127.0.0.1:8000"
    timeout: int = 30
    api_mode: str = "openai"
    native_reasoning: str | None = "off"
    openai_extra_body: dict[str, Any] | None = None
    proxy_url: str | None = None
    api_key: str | None = None

    def _build_opener(self) -> request.OpenerDirector:
        if self.proxy_url:
            return request.build_opener(
                request.ProxyHandler({"http": self.proxy_url, "https": self.proxy_url})
            )
        return request.build_opener(request.ProxyHandler({}))

    def _request_json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}{path}"
        opener = self._build_opener()
        if payload is None:
            req = request.Request(url, method="GET")
        else:
            body = json.dumps(payload).encode("utf-8")
            req = request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with opener.open(req, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            can_retry_without_reasoning = (
                payload is not None
                and "reasoning" in payload
                and exc.code == 400
            )
            if can_retry_without_reasoning:
                try:
                    details = json.loads(exc.read().decode("utf-8"))
                except json.JSONDecodeError:
                    details = {}
                message = str(details.get("error", {}).get("message", "") or "")
                if "does not expose reasoning configuration" in message:
                    retry_payload = dict(payload)
                    retry_payload.pop("reasoning", None)
                    return self._request_json(path, retry_payload)
            raise

    def list_models(self) -> list[str]:
        if self.api_mode == "native":
            payload = self._request_json("/api/v1/models")
            models: list[str] = []
            for item in payload.get("models", payload.get("data", [])):
                added_instance = False
                loaded_instances = item.get("loaded_instances", [])
                if isinstance(loaded_instances, list):
                    for instance in loaded_instances:
                        instance_id = str(instance.get("id", "") or "").strip()
                        if instance_id:
                            models.append(instance_id)
                            added_instance = True
                if added_instance:
                    continue
                model_id = str(
                    item.get("id", "") or item.get("key", "") or item.get("model_key", "") or ""
                ).strip()
                if model_id:
                    models.append(model_id)
            return models
        payload = self._request_json("/v1/models")
        return [str(item["id"]) for item in payload.get("data", [])]

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # Phase 10 T-A-INFRA: route through the global CallCache when one
        # is active, so record/replay covers both the proposer and this
        # legacy LMStudioClient path. We produce the OpenAI-compatible
        # dict shape downstream callers expect.
        from cn_pixel.lm.call_cache import get_active_cache

        _cache = get_active_cache()
        if _cache is not None and _cache.mode in ("record", "replay"):
            return self._cached_chat(
                cache=_cache,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
            )
        if self.api_mode == "native":
            return self._native_chat(
                model=model,
                messages=messages,
                temperature=temperature,
                max_output_tokens=max_tokens,
                reasoning=self.native_reasoning,
            )
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        merged_extra_body = _merge_optional_dicts(self.openai_extra_body, extra_body)
        if merged_extra_body:
            payload.update(merged_extra_body)
        return self._request_json("/v1/chat/completions", payload)

    def _cached_chat(
        self,
        *,
        cache: Any,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int | None,
        extra_body: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Cache-aware variant of :meth:`chat` that emits the
        OpenAI-chat-completions dict shape the legacy callers consume.

        Uses a lightweight fake ``client`` so we can reuse
        ``CallCache.intercept``. In replay mode the live client is never
        touched. In record mode we perform the real underlying HTTP call
        through :meth:`_request_json` and persist the extracted
        ``content`` / ``total_tokens``.
        """
        from cn_pixel.lm.call_cache import (
            CacheMiss,
            _build_replay_response,
            _extract_captured_response,
            _short_message_digest,
            make_key,
        )
        import time as _time

        key = make_key(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if cache.mode == "replay":
            bucket = cache._replay_buckets.get(key)
            if not bucket:
                cache._n_misses += 1
                if cache.fail_on_miss:
                    raise CacheMiss(
                        f"CallCache replay miss (LMStudioClient.chat): key={key[:16]}... "
                        f"model={model} msg_digest={_short_message_digest(messages)}"
                    )
                # fall through to live call below
            else:
                response_dict = bucket.popleft()
                cache._n_hits += 1
                ns = _build_replay_response(response_dict)
                # Convert back to the dict shape downstream callers expect.
                return {
                    "choices": [
                        {
                            "message": {
                                "content": ns.choices[0].message.content,
                                "role": "assistant",
                            },
                            "finish_reason": ns.choices[0].finish_reason,
                            "index": 0,
                        }
                    ],
                    "usage": {
                        "total_tokens": ns.usage.total_tokens,
                        "prompt_tokens": 0,
                        "completion_tokens": ns.usage.total_tokens,
                    },
                    "model": model,
                }

        # record (or replay-miss-nonfatal): perform the real HTTP call.
        if self.api_mode == "native":
            raw = self._native_chat(
                model=model,
                messages=messages,
                temperature=temperature,
                max_output_tokens=max_tokens,
                reasoning=self.native_reasoning,
            )
        else:
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            merged_extra_body = _merge_optional_dicts(self.openai_extra_body, extra_body)
            if merged_extra_body:
                payload.update(merged_extra_body)
            raw = self._request_json("/v1/chat/completions", payload)

        if cache.mode == "record":
            # Build a minimal namespace that ``_extract_captured_response``
            # understands, so we reuse the shared extraction logic.
            content = ""
            try:
                content = str(raw["choices"][0]["message"].get("content", "") or "")
            except Exception:
                pass
            total_tokens = 0
            try:
                total_tokens = int((raw.get("usage") or {}).get("total_tokens", 0) or 0)
            except Exception:
                total_tokens = 0
            finish_reason = None
            try:
                finish_reason = raw["choices"][0].get("finish_reason")
            except Exception:
                pass
            response_dict = {
                "content": content,
                "total_tokens": total_tokens,
                "finish_reason": finish_reason,
            }
            meta = {
                "model": str(model),
                "temperature": float(temperature),
                "max_tokens": int(max_tokens) if max_tokens is not None else None,
                "message_digest": _short_message_digest(messages),
                "timestamp": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
                "source": "lmstudio_client",
            }
            cache._append_record(key=key, response_dict=response_dict, meta=meta)
        return raw

    def chat_text(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        strip_reasoning: bool = True,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        response = self.chat(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        if self.api_mode == "native":
            content = _extract_native_message_content(response)
        else:
            content = str(response["choices"][0]["message"]["content"] or "")
        return strip_think_tags(content) if strip_reasoning else content

    def complete(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        if self.api_mode == "native":
            response = self._native_chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_output_tokens=max_tokens,
                reasoning=self.native_reasoning,
            )
            return {
                "choices": [
                    {
                        "text": _extract_native_message_content(response),
                        "finish_reason": "stop" if _extract_native_message_content(response).strip() else "length",
                    }
                ],
                "native_response": response,
            }
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stop:
            payload["stop"] = stop
        return self._request_json("/v1/completions", payload)

    def complete_text(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
        strip_reasoning: bool = True,
    ) -> str:
        response = self.complete(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
        )
        text = str(response["choices"][0]["text"] or "")
        return strip_think_tags(text) if strip_reasoning else text

    def chat_with_image(
        self,
        model: str,
        text_prompt: str,
        image: Image.Image | str | Path,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        strip_reasoning: bool = True,
    ) -> str:
        details = self.chat_with_image_details(
            model=model,
            text_prompt=text_prompt,
            image=image,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = str(details.get("content", "") or "")
        return strip_think_tags(content) if strip_reasoning else content

    def chat_with_image_details(
        self,
        model: str,
        text_prompt: str,
        image: Image.Image | str | Path,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.api_mode == "native":
            return self.native_chat_with_image_details(
                model=model,
                text_prompt=text_prompt,
                image=image,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        image_data_url = self.encode_image_data_url(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text_prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ]
        token_schedule = _resolve_retry_token_schedule(max_tokens)
        last_result: dict[str, Any] = {
            "content": "",
            "reasoning_content": "",
            "finish_reason": None,
            "response": None,
            "max_tokens_used": None,
        }
        for scheduled_max_tokens in token_schedule:
            response = self.chat(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=scheduled_max_tokens,
                extra_body=extra_body,
            )
            choice = response["choices"][0]
            message = choice.get("message", {})
            content = str(message.get("content", "") or "")
            reasoning = str(message.get("reasoning_content", "") or "")
            last_result = {
                "content": content,
                "reasoning_content": reasoning,
                "finish_reason": choice.get("finish_reason"),
                "response": response,
                "max_tokens_used": scheduled_max_tokens,
            }
            if content.strip():
                return last_result
            if choice.get("finish_reason") != "length" or not reasoning.strip():
                break
        return last_result

    def native_chat_with_image_details(
        self,
        model: str,
        text_prompt: str,
        image: Image.Image | str | Path,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        image_data_url = self.encode_image_data_url(image)
        payload: dict[str, Any] = {
            "model": model,
            "input": [
                {"type": "text", "content": text_prompt},
                {"type": "image", "data_url": image_data_url},
            ],
            "temperature": temperature,
            "store": False,
        }
        if system_prompt:
            payload["system_prompt"] = system_prompt
        if max_tokens is not None:
            payload["max_output_tokens"] = max_tokens
        if self.native_reasoning is not None:
            payload["reasoning"] = self.native_reasoning
        response = self._request_json("/api/v1/chat", payload)
        return _normalize_native_details(response)

    def encode_image_data_url(self, image: Image.Image | str | Path, format: str = "PNG") -> str:
        if isinstance(image, Image.Image):
            pil_image = image.convert("RGB")
        else:
            with Image.open(image) as handle:
                pil_image = handle.convert("RGB")
        buffer = io.BytesIO()
        pil_image.save(buffer, format=format)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/{format.lower()};base64,{encoded}"

    def _native_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_output_tokens: int | None = None,
        reasoning: str | None = None,
    ) -> dict[str, Any]:
        system_prompt, inputs = _convert_messages_to_native_inputs(messages)
        payload: dict[str, Any] = {
            "model": model,
            "input": inputs,
            "temperature": temperature,
            "store": False,
        }
        if system_prompt:
            payload["system_prompt"] = system_prompt
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max_output_tokens
        if reasoning is not None:
            payload["reasoning"] = reasoning
        return self._request_json("/api/v1/chat", payload)


def _resolve_retry_token_schedule(max_tokens: int | None) -> list[int]:
    base = max_tokens if max_tokens is not None else 200
    schedule = [base]
    while schedule[-1] < 800:
        schedule.append(min(800, schedule[-1] * 2))
        if schedule[-1] == 800:
            break
    return schedule


def _normalize_native_details(response: dict[str, Any]) -> dict[str, Any]:
    message_content = _extract_native_message_content(response)
    reasoning_content = _extract_native_reasoning_content(response)
    stats = response.get("stats", {}) if isinstance(response, dict) else {}
    finish_reason = "message" if message_content.strip() else "reasoning_only"
    return {
        "content": message_content,
        "reasoning_content": reasoning_content,
        "finish_reason": finish_reason,
        "response": response,
        "max_tokens_used": stats.get("total_output_tokens"),
    }


def _extract_native_message_content(response: dict[str, Any]) -> str:
    content = ""
    for item in response.get("output", []):
        if str(item.get("type", "")) == "message":
            content += str(item.get("content", "") or "")
    return content


def _extract_native_reasoning_content(response: dict[str, Any]) -> str:
    content = ""
    for item in response.get("output", []):
        if str(item.get("type", "")) == "reasoning":
            content += str(item.get("content", "") or "")
    return content


def _convert_messages_to_native_inputs(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    system_parts: list[str] = []
    inputs: list[dict[str, Any]] = []

    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if role == "system":
            text = _flatten_message_content(content)
            if text:
                system_parts.append(text)
            continue

        if isinstance(content, list):
            for part in content:
                part_type = str(part.get("type", ""))
                if part_type == "text":
                    text = str(part.get("text", "") or "")
                    if text:
                        prefix = "" if role == "user" else f"{role.upper()}: "
                        inputs.append({"type": "text", "content": f"{prefix}{text}"})
                elif part_type == "image_url":
                    image_url = part.get("image_url", {})
                    url = str(image_url.get("url", "") or "")
                    if url:
                        inputs.append({"type": "image", "data_url": url})
        else:
            text = _flatten_message_content(content)
            if text:
                prefix = "" if role == "user" else f"{role.upper()}: "
                inputs.append({"type": "text", "content": f"{prefix}{text}"})

    if not inputs:
        inputs.append({"type": "text", "content": ""})
    system_prompt = "\n\n".join(part for part in system_parts if part).strip() or None
    return system_prompt, inputs


def _flatten_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and str(item.get("type", "")) == "text":
                text = str(item.get("text", "") or "")
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()
    return str(content) if content is not None else ""


def _merge_optional_dicts(
    base: dict[str, Any] | None,
    override: dict[str, Any] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for source in (base, override):
        if not source:
            continue
        for key, value in source.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
    return merged
