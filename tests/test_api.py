import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import tempfile
import os
import numpy as np

from main import app

client = TestClient(app)

@pytest.fixture
def mock_whisper_model():
    with patch("main.whisper_model") as mock:
        mock.transcribe.return_value = {"text": "Hello, this is a test transcription."}
        yield mock

@pytest.fixture
def mock_tts_model():
    with patch("main.tts_model") as mock_model:
        yield mock_model

@pytest.fixture
def sample_audio_file():
    """Create a temporary audio file for testing"""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        # Write minimal WAV header
        f.write(b'RIFF')
        f.write((36).to_bytes(4, 'little'))  # file size - 8
        f.write(b'WAVE')
        f.write(b'fmt ')
        f.write((16).to_bytes(4, 'little'))  # subchunk size
        f.write((1).to_bytes(2, 'little'))   # audio format (PCM)
        f.write((1).to_bytes(2, 'little'))   # num channels
        f.write((44100).to_bytes(4, 'little'))  # sample rate
        f.write((88200).to_bytes(4, 'little'))  # byte rate
        f.write((2).to_bytes(2, 'little'))   # block align
        f.write((16).to_bytes(2, 'little'))  # bits per sample
        f.write(b'data')
        f.write((0).to_bytes(4, 'little'))   # data size
        
        yield f.name
        
    # Cleanup
    try:
        os.unlink(f.name)
    except OSError:
        pass

class TestRootEndpoint:
    def test_root_endpoint(self):
        response = client.get("/")
        assert response.status_code == 200
        assert "message" in response.json()
        assert "Speakify API" in response.json()["message"]

class TestHealthEndpoint:
    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "whisper_loaded" in data
        assert "tts_loaded" in data

class TestAudioToTextEndpoint:
    def test_audio_to_text_success(self, mock_whisper_model, sample_audio_file):
        with open(sample_audio_file, "rb") as f:
            response = client.post(
                "/audio-to-text",
                files={"file": ("test.wav", f, "audio/wav")}
            )
        
        assert response.status_code == 200
        data = response.json()
        assert "text" in data
        assert data["text"] == "Hello, this is a test transcription."

    def test_audio_to_text_invalid_file_type(self, mock_whisper_model):
        with tempfile.NamedTemporaryFile(suffix=".txt") as f:
            f.write(b"This is not an audio file")
            f.seek(0)
            response = client.post(
                "/audio-to-text",
                files={"file": ("test.txt", f, "text/plain")}
            )

        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]

    def test_audio_to_text_no_file(self):
        response = client.post("/audio-to-text")
        assert response.status_code == 422  # Validation error

    def test_audio_to_text_whisper_not_loaded(self, sample_audio_file):
        with patch("main.whisper_model", None):
            with open(sample_audio_file, "rb") as f:
                response = client.post(
                    "/audio-to-text",
                    files={"file": ("test.wav", f, "audio/wav")}
                )
        
        assert response.status_code == 500
        assert "Whisper model not loaded" in response.json()["detail"]

    @patch("main.whisper_model")
    def test_audio_to_text_processing_error(self, mock_whisper, sample_audio_file):
        mock_whisper.transcribe.side_effect = Exception("Processing error")
        
        with open(sample_audio_file, "rb") as f:
            response = client.post(
                "/audio-to-text",
                files={"file": ("test.wav", f, "audio/wav")}
            )
        
        assert response.status_code == 500
        assert "Error processing audio" in response.json()["detail"]

class TestTextToAudioEndpoint:
    @patch("main.tts_model")
    @patch("soundfile.write")
    def test_text_to_audio_success(self, mock_sf_write, mock_tts_model):
        mock_tts_model.generate.return_value = np.array([0.1, 0.2, 0.3])

        response = client.post(
            "/text-to-audio",
            json={"text": "Hello, world!"}
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        mock_tts_model.generate.assert_called_once()

    def test_text_to_audio_model_not_loaded(self):
        with patch("main.tts_model", None):
            response = client.post(
                "/text-to-audio",
                json={"text": "Hello, world!"}
            )
        
        assert response.status_code == 500
        assert "VoxCPM TTS model not loaded" in response.json()["detail"]

    def test_text_to_audio_empty_text(self):
        with patch("main.tts_model", MagicMock()):
            response = client.post(
                "/text-to-audio",
                json={"text": ""}
            )
        
        assert response.status_code == 400
        assert "Text cannot be empty" in response.json()["detail"]

    def test_text_to_audio_no_text(self):
        response = client.post("/text-to-audio", json={})
        assert response.status_code == 422  # Validation error

    def test_text_to_audio_invalid_json(self):
        response = client.post(
            "/text-to-audio",
            data="invalid json",
            headers={"content-type": "application/json"}
        )
        assert response.status_code == 422

class TestIntegration:
    """Integration tests for complete workflows"""
    
    @patch("main.tts_model")
    @patch("soundfile.write")
    @patch("main.whisper_model")
    def test_complete_workflow(self, mock_whisper_model, mock_sf_write, mock_tts_model, sample_audio_file):
        """Test the complete audio to text to audio workflow"""

        # Setup Whisper mock
        mock_whisper_model.transcribe.return_value = {"text": " Integration test transcription "}

        # Setup TTS mocks
        mock_tts_model.generate.return_value = np.array([0.1, 0.2, 0.3])
        
        # Test audio to text
        with open(sample_audio_file, "rb") as f:
            stt_response = client.post(
                "/audio-to-text",
                files={"file": ("test.wav", f, "audio/wav")}
            )
        
        assert stt_response.status_code == 200
        transcribed_text = stt_response.json()["text"]
        assert isinstance(transcribed_text, str)
        
        # Test text to audio with transcribed text
        tts_response = client.post(
            "/text-to-audio",
            json={"text": transcribed_text}
        )
        
        assert tts_response.status_code == 200
        assert tts_response.headers["content-type"] == "audio/wav"