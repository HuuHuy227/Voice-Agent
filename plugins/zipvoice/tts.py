"""
ZipVoice TTS Plugin - gRPC Direct (FASTEST)
gRPC nhanh hơn HTTP ~20-30ms do:
- Binary protocol (không JSON serialize)
- HTTP/2 multiplexing
- Connection reuse

Latency: ~200ms TTFB (-60% vs current)

Requirements:
    pip install tritonclient[grpc]
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np
import tritonclient.grpc.aio as grpcclient
from tritonclient.grpc import InferenceServerException

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APITimeoutError,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

import os
from livekit.agents.utils import is_given

@dataclass
class VoiceSettings:
    prompt_name: str = "nam1"
    speed: float = 1.0


class TTS(tts.TTS):
    """
    gRPC Direct TTS 
    """
    def __init__(
        self,
        *,
        triton_url: str = "10.10.10.23:32202",  # gRPC port (default 8001)
        model_name: str = "zipvoice",
        voice_settings: VoiceSettings | None = None,
        sentence_tokenizer: tokenize.SentenceTokenizer | None = None,
        connection_pool_size: int = 4,  # Connection pooling
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True,
                aligned_transcript=False,
            ),
            sample_rate=24000,
            num_channels=1,
        )
        
        self._triton_url = triton_url if is_given(triton_url) else os.environ.get("TRITON_URL", "10.10.10.23:32202")
        self._model_name = model_name
        self._voice_settings = voice_settings or VoiceSettings()
        
        # gRPC client pool
        self._client_pool: list[grpcclient.InferenceServerClient] = []
        self._pool_size = connection_pool_size
        self._pool_lock = asyncio.Lock()
        self._pool_semaphore = asyncio.Semaphore(connection_pool_size)
        
        self.FRAMES_PER_WORD = 29  # Rounded up từ 28.5 để an toàn
        self.MAX_FRAMES_SAFE = 2800  # Buffer 200 frames dưới limit 3000
        
        # Sentence tokenizer
        if sentence_tokenizer is None:
            sentence_tokenizer = tokenize.basic.SentenceTokenizer()
        self._sentence_tokenizer = sentence_tokenizer

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "ZipVoice"

    async def _get_client(self) -> grpcclient.InferenceServerClient:
        """Get gRPC client từ pool hoặc tạo mới"""
        async with self._pool_lock:
            if self._client_pool:
                return self._client_pool.pop()
            
            # Create new client
            client = grpcclient.InferenceServerClient(
                url=self._triton_url,
                verbose=False,
            )
            return client

    async def _return_client(self, client: grpcclient.InferenceServerClient) -> None:
        """Return client to pool"""
        async with self._pool_lock:
            if len(self._client_pool) < self._pool_size:
                self._client_pool.append(client)
            else:
                await client.close()

    async def _infer_grpc(
        self, 
        client: grpcclient.InferenceServerClient,
        target_texts: list[str]
    ) -> np.ndarray:
        """
        gRPC inference call
        
        gRPC API uses InferInput/InferRequestedOutput objects
        instead of JSON dictionaries
        """
        batch_size = len(target_texts)
        prompt_name = self._voice_settings.prompt_name
        speed = self._voice_settings.speed
        
        # Prepare inputs
        inputs = [
            grpcclient.InferInput(
                "target_text", 
                [batch_size, 1], 
                "BYTES"
            ),
            grpcclient.InferInput(
                "prompt_name",
                [batch_size, 1],
                "BYTES"
            ),
            grpcclient.InferInput(
                "speed",
                [batch_size, 1],
                "FP32"
            ),
        ]
        
        # Set data
        inputs[0].set_data_from_numpy(
            np.array([[text.encode()] for text in target_texts], dtype=object)
        )
        inputs[1].set_data_from_numpy(
            np.array([[prompt_name.encode()]] * batch_size, dtype=object)
        )
        inputs[2].set_data_from_numpy(
            np.array([[speed]] * batch_size, dtype=np.float32)
        )
        
        # Prepare outputs
        outputs = [
            grpcclient.InferRequestedOutput("waveform")
        ]
        
        # Inference
        try:
            response = await client.infer(
                model_name=self._model_name,
                inputs=inputs,
                outputs=outputs,
            )
            
            # Get audio data
            audio_array = response.as_numpy("waveform")
            return audio_array
            
        except InferenceServerException as e:
            raise APIError(f"Triton gRPC error: {str(e)}")

    def estimate_frames(self, text: str) -> int:
        """Ước lượng số mel frames cho một đoạn text."""
        word_count = len(text.split())
        return word_count * self.FRAMES_PER_WORD
    
    def is_safe_length(self, text: str) -> bool:
        """Kiểm tra xem text có an toàn cho TensorRT không."""
        estimated_frames = self.estimate_frames(text)    
        if estimated_frames > self.MAX_FRAMES_SAFE:
            return False
        return True

    def _validate_sentence_length(self, text: str) -> bool:
        return self.is_safe_length(text)

    def _filter_padding(self, audio_array: np.ndarray) -> np.ndarray:
        valid_mask = audio_array != -1.0
        if not valid_mask.any():
            return np.array([], dtype=audio_array.dtype)
        last_valid = np.where(valid_mask)[0][-1]
        return audio_array[:last_valid + 1]

    def synthesize(
        self, 
        text: str, 
        *, 
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(
            tts=self, 
            input_text=text, 
            conn_options=conn_options
        )

    def stream(
        self, 
        *, 
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        return SynthesizeStream(tts=self, conn_options=conn_options)

    async def aclose(self) -> None:
        """Close all clients in pool"""
        async with self._pool_lock:
            for client in self._client_pool:
                await client.close()
            self._client_pool.clear()


class ChunkedStream(tts.ChunkedStream):
    """Non-streaming với gRPC"""
    
    def __init__(
        self, 
        *, 
        tts: TTS, 
        input_text: str, 
        conn_options: APIConnectOptions
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        valid_sentences = [
            s for s in self._input_text if self._tts._validate_sentence_length(s)
        ]
        
        if not valid_sentences:
            raise APIError("All sentences too long")

        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._tts.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )

        # Get client from pool
        async with self._tts._pool_semaphore:
            client = await self._tts._get_client()
            
            try:
                # gRPC inference
                audio_array = await self._tts._infer_grpc(client, valid_sentences)
                
                # Process audio
                batch_size = len(valid_sentences)
                for i in range(batch_size):
                    single_audio = audio_array[i]
                    
                    if batch_size > 1:
                        single_audio = self._tts._filter_padding(single_audio)
                    
                    if len(single_audio) == 0:
                        continue

                    # Convert to PCM16
                    single_audio = np.clip(single_audio, -1.0, 1.0)
                    pcm_data = (single_audio * 32767).astype(np.int16)
                    
                    output_emitter.push(pcm_data.tobytes())

                output_emitter.flush()
                
            except asyncio.TimeoutError as e:
                raise APITimeoutError() from e
            except Exception as e:
                raise APIConnectionError(f"gRPC error: {str(e)}") from e
            finally:
                await self._tts._return_client(client)


class SynthesizeStream(tts.SynthesizeStream):
    """Streaming với gRPC - FASTEST"""
    
    def __init__(
        self, 
        *, 
        tts: TTS, 
        conn_options: APIConnectOptions
    ):
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._context_id = utils.shortuuid()
        self._sentence_stream = self._tts._sentence_tokenizer.stream()

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=self._context_id,
            sample_rate=self._tts.sample_rate,
            num_channels=1,
            stream=True,
            mime_type="audio/pcm",
        )
        output_emitter.start_segment(segment_id=self._context_id)

        async def _input_task() -> None:
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    self._sentence_stream.flush()
                    continue
                self._sentence_stream.push_text(data)
            self._sentence_stream.end_input()

        async def _synthesis_task() -> None:
            """gRPC streaming synthesis"""
            async for sentence_token in self._sentence_stream:
                sentence = sentence_token.token.strip()
                if not sentence:
                    continue

                if not self._tts._validate_sentence_length(sentence):
                    # Split if too long
                    words = sentence.split()
                    if len(words) > 20:
                        chunks = [" ".join(words[i:i+20]) for i in range(0, len(words), 20)]
                    else:
                        continue
                else:
                    chunks = [sentence]

                # Synthesize với gRPC
                for chunk in chunks:
                    if not self._tts._validate_sentence_length(chunk):
                        continue

                    try:
                        # Get client from pool
                        async with self._tts._pool_semaphore:
                            client = await self._tts._get_client()
                            
                            try:
                                # gRPC inference (batch_size=1)
                                audio_array = await self._tts._infer_grpc(client, [chunk])
                                
                                # Process audio
                                single_audio = audio_array[0]
                                single_audio = self._tts._filter_padding(single_audio)
                                
                                if len(single_audio) == 0:
                                    continue

                                # Convert to PCM16
                                single_audio = np.clip(single_audio, -1.0, 1.0)
                                pcm_data = (single_audio * 32767).astype(np.int16)
                                
                                # Stream in 200ms chunks
                                chunk_size = int(self._tts.sample_rate * 0.2)
                                for i in range(0, len(pcm_data), chunk_size):
                                    chunk_bytes = pcm_data[i:i+chunk_size].tobytes()
                                    output_emitter.push(chunk_bytes)
                                    self._mark_started()
                                
                                output_emitter.flush()
                                
                            finally:
                                await self._tts._return_client(client)

                    except Exception as e:
                        raise APIError(f"gRPC synthesis failed: {str(e)}")

        input_t = asyncio.create_task(_input_task())
        synth_t = asyncio.create_task(_synthesis_task())

        try:
            await asyncio.gather(input_t, synth_t)
        finally:
            output_emitter.end_segment()
            await utils.aio.gracefully_cancel(input_t, synth_t)
            await self._sentence_stream.aclose()
