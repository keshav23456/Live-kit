import logging

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    inference,
    room_io,
    transcription,
)
from livekit.plugins import noise_cancellation, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")

# Configurable ignore list for filler words
FILLER_WORDS_IGNORE_LIST = [
    "umm",
    "uh",
    "um",
    "like",
    "you know",
    "so",
    "well",
    "hmm",
    "hm",
    "ah",
    "er",
    "erm",
]


class FillerWordHandler:
    """
    Handles intelligent filtering of filler words during agent speech.
    
    Only filters filler words when the agent is actively speaking.
    Allows immediate barge-in for any non-filler word speech.
    """

    def __init__(self, ignore_list: list[str]):
        self.ignore_list = [word.lower().strip() for word in ignore_list]
        self.agent_is_speaking = False
        logger.info(f"FillerWordHandler initialized with ignore list: {self.ignore_list}")

    def set_agent_speaking(self, is_speaking: bool):
        """Update the agent's speaking state."""
        if self.agent_is_speaking != is_speaking:
            self.agent_is_speaking = is_speaking
            logger.debug(f"Agent speaking state changed to: {is_speaking}")

    def should_ignore_transcript(self, text: str) -> bool:
        """
        Determine if a transcript should be ignored based on agent state.
        
        Returns:
            True if the transcript should be ignored (agent is speaking and text only contains filler words)
            False if the transcript should be processed (agent idle OR text contains non-filler words)
        """
        # If agent is not speaking, never ignore any speech
        if not self.agent_is_speaking:
            logger.debug(f"Agent idle - processing all speech: '{text}'")
            return False

        # Agent is speaking - check if transcript only contains filler words
        text_lower = text.lower().strip()
        
        # Handle empty or whitespace-only transcripts
        if not text_lower:
            logger.debug("Empty transcript - ignoring")
            return True

        # Split into words and check each one
        words = text_lower.split()
        
        # Check if ALL words are in the ignore list
        non_filler_words = [word for word in words if word not in self.ignore_list]
        
        if non_filler_words:
            # Found non-filler words - allow barge-in
            logger.info(
                f"Non-filler word detected while agent speaking: '{text}' "
                f"(non-filler: {non_filler_words}) - ALLOWING BARGE-IN"
            )
            return False
        else:
            # Only filler words - ignore and continue speaking
            logger.info(
                f"Only filler words detected while agent speaking: '{text}' - IGNORING"
            )
            return True


class Assistant(Agent):
    def __init__(self, filler_handler: FillerWordHandler) -> None:
        super().__init__(
            instructions="""You are a helpful voice AI assistant. The user is interacting with you via voice, even if you perceive the conversation as text.
            You eagerly assist users with their questions by providing information from your extensive knowledge.
            Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols.
            You are curious, friendly, and have a sense of humor.""",
        )
        self.filler_handler = filler_handler


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def my_agent(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Initialize the filler word handler
    filler_handler = FillerWordHandler(FILLER_WORDS_IGNORE_LIST)

    # Set up a voice AI pipeline
    session = AgentSession(
        stt=inference.STT(model="assemblyai/universal-streaming", language="en"),
        llm=inference.LLM(model="google/gemini-2.5-pro"),
        tts=inference.TTS(
            model="cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    # Track agent speaking state through session events
    @session.on("agent_started_speaking")
    def on_agent_started_speaking():
        logger.info("EVENT: Agent started speaking")
        filler_handler.set_agent_speaking(True)

    @session.on("agent_stopped_speaking")
    def on_agent_stopped_speaking():
        logger.info("EVENT: Agent stopped speaking")
        filler_handler.set_agent_speaking(False)

    # Intercept user transcripts to filter filler words during agent speech
    @session.on("user_speech_committed")
    def on_user_speech_committed(msg: transcription.UserTranscription):
        """
        Called when user speech is committed (final transcript).
        This is where we implement the filtering logic.
        """
        text = msg.text
        logger.debug(f"User speech committed: '{text}'")
        
        # Check if we should ignore this transcript
        if filler_handler.should_ignore_transcript(text):
            # Mark as ignored - the session won't process it for turn-taking
            msg.ignore = True
            logger.info(f"FILTERED: User transcript ignored: '{text}'")

    # Also handle interim transcripts for faster response
    @session.on("user_speech_interim")
    def on_user_speech_interim(msg: transcription.UserTranscription):
        """
        Called for interim (partial) transcripts during user speech.
        This allows for immediate barge-in detection.
        """
        text = msg.text
        logger.debug(f"User speech interim: '{text}'")
        
        # For interim transcripts, we check if there are any non-filler words
        # If so, we allow the barge-in immediately
        if filler_handler.agent_is_speaking:
            should_ignore = filler_handler.should_ignore_transcript(text)
            if not should_ignore:
                # Non-filler word detected in interim - signal immediate barge-in
                logger.info(f"INTERIM BARGE-IN: Detected non-filler in '{text}'")
                # The session will handle the actual interruption
            msg.ignore = should_ignore

    # Start the session
    await session.start(
        agent=Assistant(filler_handler),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: noise_cancellation.BVCTelephony()
                if params.participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                else noise_cancellation.BVC(),
            ),
        ),
    )

    # Join the room and connect to the user
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)