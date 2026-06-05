from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

import httpx
from loguru import logger

from .agent_interface import AgentInterface
from ..input_types import BatchInput, TextSource
from ..output_types import Actions, DisplayText, SentenceOutput


DEFAULT_EXPRESSION_MAP = {
    "neutral": "neutral",
    "soft_smile": "joy",
    "bright_smile": "joy",
    "curious": "surprise",
    "thinking": "neutral",
    "tired": "sadness",
    "annoyed": "anger",
    "guarded": "anger",
    "concerned": "sadness",
    "embarrassed": "surprise",
}


class CognitiveRuntimeAgent(AgentInterface):
    """Thin Open-LLM-VTuber adapter for the external cognitive_runtime sidecar."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8765",
        user_id: str = "default",
        timeout: float = 60.0,
        display_name: str = "Aya",
        avatar: str | None = None,
        expression_map: dict[str, str | int] | None = None,
        error_response_text: str = "…訊號不太好，你剛剛說什麼？",
    ) -> None:
        super().__init__()
        self.endpoint = endpoint.rstrip("/")
        self.user_id = user_id
        self.timeout = timeout
        self.display_name = display_name
        self.avatar = avatar
        self.expression_map = (
            expression_map if expression_map is not None else DEFAULT_EXPRESSION_MAP
        )
        self.error_response_text = error_response_text
        self._client = httpx.AsyncClient(timeout=timeout + 5.0)
        self._interrupt_tasks: set[asyncio.Task] = set()

    async def chat(self, input_data: BatchInput) -> AsyncIterator[SentenceOutput]:
        text = self._to_text_prompt(input_data)
        if not text:
            logger.warning("CognitiveRuntimeAgent received empty input.")
            return

        try:
            turn = await self._post_turn(text, input_data)
        except Exception as exc:
            logger.error(f"CognitiveRuntimeAgent turn failed: {exc}")
            yield self._sentence(self.error_response_text)
            return

        response_text = str(turn.get("text") or "")
        should_speak = bool(turn.get("should_speak", True))
        expression = self._map_expression(turn)

        yield self._sentence(
            response_text,
            tts_text=response_text if should_speak else "",
            expression=expression,
        )

    def handle_interrupt(self, heard_response: str) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("Cannot send interrupt: no running event loop.")
            return

        task = loop.create_task(self._post_interrupt(heard_response))
        self._interrupt_tasks.add(task)
        task.add_done_callback(self._interrupt_tasks.discard)

    def set_memory_from_history(self, conf_uid: str, history_uid: str) -> None:
        logger.debug(
            "CognitiveRuntimeAgent ignores Open-LLM-VTuber history "
            f"(conf_uid={conf_uid}, history_uid={history_uid}); "
            "cognitive_runtime owns memory."
        )

    async def aclose(self) -> None:
        for task in list(self._interrupt_tasks):
            task.cancel()
        if self._interrupt_tasks:
            await asyncio.gather(*self._interrupt_tasks, return_exceptions=True)
            self._interrupt_tasks.clear()
        await self._client.aclose()

    async def close(self) -> None:
        """Open-LLM-VTuber ServiceContext cleanup hook."""
        await self.aclose()

    async def _post_turn(self, text: str, input_data: BatchInput) -> dict[str, Any]:
        response = await self._client.post(
            f"{self.endpoint}/turn",
            json={
                "text": text,
                "source": "open_llm_vtuber",
                "user_id": self.user_id,
                "metadata": {
                    "input_metadata": input_data.metadata or {},
                },
                "timeout": self.timeout,
            },
        )
        response.raise_for_status()
        return response.json()

    async def _post_interrupt(self, heard_response: str) -> None:
        try:
            response = await self._client.post(
                f"{self.endpoint}/interrupt",
                json={
                    "heard_response": heard_response,
                    "reason": "user_interrupt",
                },
            )
            response.raise_for_status()
        except Exception as exc:
            logger.error(f"CognitiveRuntimeAgent interrupt failed: {exc}")

    def _sentence(
        self,
        display_text: str,
        *,
        tts_text: str | None = None,
        expression: str | int | None = None,
    ) -> SentenceOutput:
        return SentenceOutput(
            display_text=DisplayText(
                text=display_text,
                name=self.display_name,
                avatar=self.avatar,
            ),
            tts_text=display_text if tts_text is None else tts_text,
            actions=Actions(expressions=[expression] if expression is not None else None),
        )

    def _to_text_prompt(self, input_data: BatchInput) -> str:
        parts = []
        for text_data in input_data.texts:
            if text_data.source == TextSource.INPUT:
                parts.append(text_data.content)
            elif text_data.source == TextSource.CLIPBOARD:
                parts.append(f"[User shared content from clipboard: {text_data.content}]")
        if input_data.images:
            parts.append("[User provided image(s)]")
        if input_data.files:
            names = ", ".join(file.name for file in input_data.files)
            parts.append(f"[User provided file(s): {names}]")
        return "\n".join(part for part in parts if part).strip()

    def _map_expression(self, turn: dict[str, Any]) -> str | int | None:
        raw = turn.get("expression")
        if not raw:
            avatar_cues = turn.get("avatar_cues") or []
            if avatar_cues:
                raw = avatar_cues[0].get("expression")
        if raw is None:
            return None
        return self.expression_map.get(str(raw), raw)
