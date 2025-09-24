import os
import tempfile
from pathlib import Path

import whisper
import soundfile as sf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from voxcpm import VoxCPM

app = FastAPI(title="Speakify", description="Audio to text and text to audio conversion service")

# Initialize models
whisper_model = None
tts_model = None

class TextInput(BaseModel):
    text: str

class TranscriptionResponse(BaseModel):
    text: str

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global whisper_model, tts_model
    
    # Load Whisper model
    whisper_model = whisper.load_model("base")
    
    # Load VoxCPM model for TTS
    try:
        tts_model = VoxCPM.from_pretrained("openbmb/VoxCPM-0.5B")
        print("VoxCPM model loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load VoxCPM model: {e}")
        tts_model = None

@app.get("/")
async def root():
    return {"message": "Speakify API - Audio to Text and Text to Audio"}

@app.post("/audio-to-text", response_model=TranscriptionResponse)
async def audio_to_text(file: UploadFile = File(...)):
    """Convert audio file to text using Whisper"""
    if not whisper_model:
        raise HTTPException(status_code=500, detail="Whisper model not loaded")
    
    # Validate file type
    allowed_types = ["audio/x-wav", "audio/wav", "audio/mp3", "audio/m4a", "audio/ogg", "audio/flac"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type: {file.content_type}. Supported types: {allowed_types}"
        )
    
    try:
        # Save uploaded file temporarily
        filename = file.filename or "temp_audio"
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        # Transcribe audio
        result = whisper_model.transcribe(tmp_file_path)
        
        # Clean up temporary file
        os.unlink(tmp_file_path)
        
        return TranscriptionResponse(text=result["text"].strip())
        
    except Exception as e:
        # Clean up temporary file if it exists
        if 'tmp_file_path' in locals():
            try:
                os.unlink(tmp_file_path)
            except OSError:
                pass
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

@app.post("/text-to-audio")
async def text_to_audio(text_input: TextInput):
    """Convert text to audio using VoxCPM"""
    if not tts_model:
        raise HTTPException(status_code=500, detail="VoxCPM TTS model not loaded")
    
    if not text_input.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        # Generate audio using VoxCPM
        wav = tts_model.generate(
            text=text_input.text,
            prompt_wav_path="reference_speaker.wav",  # Voice to clone or None for no voice reference
            prompt_text="Hello, this is a test of the text-to-audio endpoint", # reference text of recording
            cfg_value=2.0,         # Language model guidance
            inference_timesteps=10  # Quality/speed tradeoff
        )
        
        # Save audio to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            sf.write(tmp_file.name, wav, 16000)
            
            return FileResponse(
                tmp_file.name, 
                media_type="audio/wav",
                filename="generated_audio.wav"
            )
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating audio: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "whisper_loaded": whisper_model is not None,
        "tts_loaded": tts_model is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9876)
