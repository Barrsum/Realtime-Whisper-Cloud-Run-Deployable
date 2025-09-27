import logging
import io
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from faster_whisper import WhisperModel

# --- Configuration ---
logging.basicConfig()
logging.getLogger("faster_whisper").setLevel(logging.DEBUG)
MODEL_SIZE = "tiny.en"
COMPUTE_TYPE = "int8"
DEVICE = "cpu"

# --- App and Model Loading ---
app = FastAPI()
print("Loading Whisper model...")
model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
print("Model loaded.")

# --- WebSocket Endpoint ---
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket connection accepted.")
    
    try:
        while True:
            # Receive a complete audio chunk (e.g., a 3-second WAV file)
            data = await websocket.receive_bytes()
            
            # Create a file-like object from the bytes
            audio_file = io.BytesIO(data)
            
            # Transcribe the audio
            segments, _ = model.transcribe(
                audio_file,
                beam_size=5,
                language="en",
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500),
            )
            
            # Concatenate the transcribed segments
            transcript = "".join(segment.text for segment in segments)
            
            print(f"Transcript: {transcript}")

            # Send the transcript back to the client
            if transcript.strip():
                await websocket.send_text(transcript + " ")

    except WebSocketDisconnect:
        print("Client disconnected.")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        print("Closing connection.")