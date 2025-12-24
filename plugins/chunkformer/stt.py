"""
ChunkFormer STT Plugin for LiveKit Agent 
Connects to ChunkFormer ASR Service via WebSocket
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import weakref
from dataclasses import dataclass
import aiohttp
import numpy as np

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
    APIStatusError,
    stt,
    utils,
)
from livekit.agents.types import (
    NOT_GIVEN,
    NotGivenOr,
)
from livekit.agents.utils import AudioBuffer, is_given

from .log import logger


@dataclass
class STTOptions:
    """ChunkFormer STT Options"""
    sample_rate: int
    chunk_size: int = 6  # frames (post-subsampling)
    left_context_size: int = 50
    right_context_size: int = 0
    buffer_size_seconds: float = 0.48  # Match chunk duration (480ms)
    language: str = "vi"


class STT(stt.STT):
    """ChunkFormer STT Plugin"""
    
    def __init__(
        self,
        *,
        service_url: NotGivenOr[str] = NOT_GIVEN,
        sample_rate: int = 16000,
        chunk_size: int = 6,
        left_context_size: int = 50,
        right_context_size: int = 0,
        language: str = "vi",
        http_session: aiohttp.ClientSession | None = None,
        buffer_size_seconds: float = 0.48,  # 480ms to match chunk size
    ):
        """
        Initialize ChunkFormer STT
        
        Args:
            service_url: WebSocket URL to ChunkFormer service (ws://host:port/v1/stream)
            sample_rate: Audio sample rate (default: 16000)
            chunk_size: Chunk size in frames post-subsampling (default: 6 = 480ms)
            left_context_size: Left context frames (default: 50)
            right_context_size: Right context frames (default: 0 for streaming)
            language: Language code (default: "vi")
            http_session: Optional aiohttp session
            buffer_size_seconds: Audio buffer size in seconds (default: 0.48 = 480ms)
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,  # ChunkFormer provides interim results
                aligned_transcript=False,
            ),
        )
        
        # Get service URL from env or parameter
        chunkformer_url = (
            service_url if is_given(service_url) 
            else os.environ.get("CHUNKFORMER_SERVICE_URL", "ws://localhost:8000/v1/stream")
        )
        
        self._service_url = chunkformer_url
        self._opts = STTOptions(
            sample_rate=sample_rate,
            chunk_size=chunk_size,
            left_context_size=left_context_size,
            right_context_size=right_context_size,
            buffer_size_seconds=buffer_size_seconds,
            language=language,
        )
        self._session = http_session
        self._streams = weakref.WeakSet[SpeechStream]()
        
        logger.info(
            f"ChunkFormer STT initialized: {chunkformer_url}, "
            f"chunk_size={chunk_size}, buffer={buffer_size_seconds}s"
        )
    
    @property
    def model(self) -> str:
        return "ChunkFormer"
    
    @property
    def provider(self) -> str:
        return "ChunkFormer"
    
    @property
    def session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session
    
    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        """Non-streaming recognition (uses streaming under the hood)"""
        raise NotImplementedError(
            "ChunkFormer STT only supports streaming mode. Use stream() method."
        )
    
    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        """Create a streaming recognition session"""
        config = dataclasses.replace(self._opts)
        
        if is_given(language):
            config.language = language
        
        stream = SpeechStream(
            stt=self,
            conn_options=conn_options,
            opts=config,
            service_url=self._service_url,
            http_session=self.session,
        )
        self._streams.add(stream)
        return stream
    
    def update_options(
        self,
        *,
        buffer_size_seconds: NotGivenOr[float] = NOT_GIVEN,
        chunk_size: NotGivenOr[int] = NOT_GIVEN,
        left_context_size: NotGivenOr[int] = NOT_GIVEN,
    ) -> None:
        """Update options for all active streams"""
        if is_given(buffer_size_seconds):
            self._opts.buffer_size_seconds = buffer_size_seconds
        if is_given(chunk_size):
            self._opts.chunk_size = chunk_size
        if is_given(left_context_size):
            self._opts.left_context_size = left_context_size
        
        for stream in self._streams:
            stream.update_options(
                buffer_size_seconds=buffer_size_seconds,
                chunk_size=chunk_size,
                left_context_size=left_context_size,
            )


class SpeechStream(stt.SpeechStream):
    """ChunkFormer Speech Stream"""
    
    def __init__(
        self,
        *,
        stt: STT,
        opts: STTOptions,
        conn_options: APIConnectOptions,
        service_url: str,
        http_session: aiohttp.ClientSession,
    ) -> None:
        super().__init__(
            stt=stt, 
            conn_options=conn_options, 
            sample_rate=opts.sample_rate
        )
        
        self._opts = opts
        self._service_url = service_url
        self._session = http_session
        self._speech_duration: float = 0
        self._reconnect_event = asyncio.Event()
        
        logger.info(f"SpeechStream created for {service_url}")
    
    def update_options(
        self,
        *,
        buffer_size_seconds: NotGivenOr[float] = NOT_GIVEN,
        chunk_size: NotGivenOr[int] = NOT_GIVEN,
        left_context_size: NotGivenOr[int] = NOT_GIVEN,
    ) -> None:
        """Update stream options and trigger reconnection"""
        if is_given(buffer_size_seconds):
            self._opts.buffer_size_seconds = buffer_size_seconds
        if is_given(chunk_size):
            self._opts.chunk_size = chunk_size
        if is_given(left_context_size):
            self._opts.left_context_size = left_context_size
        
        self._reconnect_event.set()
    
    async def _run(self) -> None:
        """Main streaming loop with reconnection logic"""
        closing_ws = False
        
        async def send_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            """Send audio chunks to service"""
            nonlocal closing_ws
            
            # Calculate samples per buffer to match chunk duration
            samples_per_buffer = int(
                self._opts.sample_rate * self._opts.buffer_size_seconds
            )
            
            logger.info(
                f"Audio buffer config: {samples_per_buffer} samples "
                f"({self._opts.buffer_size_seconds}s)"
            )
            
            audio_bstream = utils.audio.AudioByteStream(
                sample_rate=self._opts.sample_rate,
                num_channels=1,
                samples_per_channel=samples_per_buffer,
            )
            
            chunk_count = 0
            
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    frames = audio_bstream.flush()
                else:
                    frames = audio_bstream.write(data.data.tobytes())
                
                for frame in frames:
                    self._speech_duration += frame.duration
                    
                    # Audio already in int16 format
                    # audio_np = np.frombuffer(frame.data.tobytes(), dtype=np.float32)
                    # # Clip to valid range and convert to int16
                    # audio_clipped = np.clip(audio_np, -1.0, 1.0)
                    # audio_int16 = (audio_clipped * 32767.0).astype(np.int16)
                    audio_int16 = np.frombuffer(frame.data.tobytes(), dtype=np.int16)
                    
                    chunk_count += 1
                    if chunk_count % 10 == 0:
                        logger.debug(
                            f"Sent chunk {chunk_count}: {len(audio_int16)} samples "
                            f"({frame.duration:.3f}s)"
                        )
                    
                    await ws.send_bytes(audio_int16.tobytes())
            
            # Signal end of stream
            closing_ws = True
            logger.info(f"Finalizing session after {chunk_count} chunks")
            await ws.send_json({"type": "finalize"})
        
        async def recv_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            """Receive transcription results from service"""
            nonlocal closing_ws
            
            while True:
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=5)
                except asyncio.TimeoutError:
                    if closing_ws:
                        break
                    continue
                
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                ):
                    if closing_ws:
                        logger.info("WebSocket closed gracefully")
                        return
                    
                    raise APIStatusError("ChunkFormer connection closed unexpectedly")
                
                if msg.type != aiohttp.WSMsgType.TEXT:
                    logger.error("unexpected message type %s", msg.type)
                    continue
                
                try:
                    self._process_stream_event(json.loads(msg.data))
                except Exception as e:
                    logger.exception(f"failed to process ChunkFormer message: {e}")
        
        ws: aiohttp.ClientWebSocketResponse | None = None
        
        while True:
            try:
                ws = await self._connect_ws()
                tasks = [
                    asyncio.create_task(send_task(ws), name="send_task"),
                    asyncio.create_task(recv_task(ws), name="recv_task"),
                ]
                wait_reconnect_task = asyncio.create_task(
                    self._reconnect_event.wait(), 
                    name="reconnect_wait"
                )
                
                try:
                    done, pending = await asyncio.wait(
                        (asyncio.gather(*tasks), wait_reconnect_task),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    
                    for task in done:
                        if task != wait_reconnect_task:
                            try:
                                task.result()
                            except Exception as e:
                                logger.error(f"Task error: {e}")
                                raise
                    
                    if wait_reconnect_task not in done:
                        logger.info("Streaming completed successfully")
                        break
                    
                    logger.info("Reconnecting due to config change...")
                    self._reconnect_event.clear()
                    
                finally:
                    await utils.aio.gracefully_cancel(*tasks, wait_reconnect_task)
                    
            except Exception as e:
                logger.error(f"Error in streaming loop: {e}")
                raise
            finally:
                if ws is not None:
                    await ws.close()
    
    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        """Connect to ChunkFormer service via WebSocket"""
        logger.info(f"Connecting to ChunkFormer service: {self._service_url}")
        
        try:
            ws = await self._session.ws_connect(
                self._service_url,
                timeout=aiohttp.ClientTimeout(total=30),
            )
        except Exception as e:
            logger.error(f"Failed to connect to {self._service_url}: {e}")
            raise APIStatusError(f"Cannot connect to ChunkFormer service: {e}")
        
        # Send configuration
        config_msg = {
            "type": "configure",
            "config": {
                "sample_rate": self._opts.sample_rate,
                "chunk_size": self._opts.chunk_size,
                "left_context_size": self._opts.left_context_size,
                "right_context_size": self._opts.right_context_size,
                "language": self._opts.language,
            },
        }
        
        logger.info(f"Sending config: {config_msg}")
        await ws.send_json(config_msg)
        
        # Wait for session_started confirmation
        try:
            msg = await asyncio.wait_for(ws.receive_json(), timeout=10)
        except asyncio.TimeoutError:
            raise APIStatusError("Timeout waiting for session start confirmation")
        
        if msg.get("type") != "session_started":
            raise APIStatusError(f"Failed to start session: {msg}")
        
        logger.info(
            f"ChunkFormer session started: {msg.get('session_info')}"
        )
        
        return ws
    
    def _process_stream_event(self, data: dict) -> None:
        """Process events from ChunkFormer service"""
        message_type = data.get("type")
        
        if message_type == "transcript":
            # Interim transcript from ChunkFormer
            text = data.get("text", "")
            accumulated_text = data.get("accumulated_text", "")
            
            if accumulated_text.strip():
                logger.debug(f"Interim: {accumulated_text}")
                
                # Send interim transcript
                interim_event = stt.SpeechEvent(
                    type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                    alternatives=[
                        stt.SpeechData(
                            language=self._opts.language,
                            text=accumulated_text,
                            confidence=0.9,
                        )
                    ],
                )
                self._event_ch.send_nowait(interim_event)
        
        elif message_type == "final_transcript":
            # Final transcript when session ends
            text = data.get("text", "")
            
            if text.strip():
                logger.info(f"Final: {text}")
                
                final_event = stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    alternatives=[
                        stt.SpeechData(
                            language=self._opts.language,
                            text=text,
                            confidence=0.9,
                        )
                    ],
                )
                self._event_ch.send_nowait(final_event)
            
            # Send end of speech
            self._event_ch.send_nowait(
                stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH)
            )
            
            # Send usage event
            if self._speech_duration > 0.0:
                usage_event = stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    alternatives=[],
                    recognition_usage=stt.RecognitionUsage(
                        audio_duration=self._speech_duration
                    ),
                )
                self._event_ch.send_nowait(usage_event)
                self._speech_duration = 0
        
        elif message_type == "error":
            error_msg = data.get("error", "Unknown error")
            logger.error(f"ChunkFormer service error: {error_msg}")
            raise APIStatusError(f"ChunkFormer error: {error_msg}")
        
        elif message_type == "session_started":
            # Already handled in _connect_ws
            pass
        
        elif message_type == "reset_confirmed":
            logger.info("Session reset confirmed")
        
        else:
            logger.warning(f"Unknown message type: {message_type}")