import os
from dotenv import load_dotenv

from livekit import agents, rtc
from livekit.agents import AgentServer, AgentSession, Agent, room_io
from livekit.plugins import google, elevenlabs, assemblyai, noise_cancellation, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

from plugins import chunkformer, zipvoice

load_dotenv(".env")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are a helpful voice AI assistant. Always respond in Vietnamese in a polite manner. Because you are voice assistance so answer answer briefly and concisely.""" #. Always response in Vietnamese in polite.""",
        )


server = AgentServer()


@server.rtc_session()
async def my_agent(ctx: agents.JobContext):
    session = AgentSession(
        # stt = elevenlabs.STT(
        #     # base_url = "https://api.elevenlabs.io/v1/model_id=scribe_v2_realtime",
        #     language_code="vi",

        # ),
        # stt=assemblyai.STT(
        #     model="universal-streaming-multilingual",
        # ),
        stt=chunkformer.STT(
                chunk_size=6,
                left_context_size=50,
                language= "vi",
            ),
        llm=google.LLM(
            model="gemini-2.5-flash",
        ),
        tts=zipvoice.TTS(
            model_name="zipvoice",
            voice_settings=zipvoice.VoiceSettings(
                prompt_name="nam1",
            )
        ),
        # elevenlabs.TTS(
        #     voice_id="TX3LPaxmHKxFdv7VOQHJ",
        #     model="eleven_flash_v2_5",
        #     language = "vi",
        # ),
        vad=silero.VAD.load(),
        # turn_detection=MultilingualModel(),
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: noise_cancellation.BVCTelephony() if params.participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP else noise_cancellation.BVC(),
            ),
        ),
    )

    # await session.generate_reply(
    #     instructions="Greet the user and offer your assistance.",
    # )


if __name__ == "__main__":
    agents.cli.run_app(server)