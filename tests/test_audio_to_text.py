import pytest
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

class MockUploadFile:
    """Mock UploadFile for testing"""
    def __init__(self, filename: str, content: bytes, content_type: str):
        self.filename = filename
        self.content = content
        self.content_type = content_type
        self._file_position = 0
    
    async def read(self) -> bytes:
        return self.content
    
    async def seek(self, position: int) -> None:
        self._file_position = position

@pytest.fixture
def sample_wav_content():
    """Generate minimal valid WAV file content"""
    # Create a minimal WAV file header
    header = bytearray()
    header.extend(b'RIFF')  # Chunk ID
    header.extend((36).to_bytes(4, 'little'))  # Chunk size
    header.extend(b'WAVE')  # Format
    header.extend(b'fmt ')  # Subchunk1 ID
    header.extend((16).to_bytes(4, 'little'))  # Subchunk1 size
    header.extend((1).to_bytes(2, 'little'))   # Audio format (PCM)
    header.extend((1).to_bytes(2, 'little'))   # Num channels
    header.extend((44100).to_bytes(4, 'little'))  # Sample rate
    header.extend((88200).to_bytes(4, 'little'))  # Byte rate
    header.extend((2).to_bytes(2, 'little'))   # Block align
    header.extend((16).to_bytes(2, 'little'))  # Bits per sample
    header.extend(b'data')  # Subchunk2 ID
    header.extend((0).to_bytes(4, 'little'))   # Subchunk2 size
    return bytes(header)

class TestAudioToTextFunction:
    """Test the audio_to_text endpoint via TestClient"""

    @patch("main.whisper_model")
    def test_successful_transcription(self, mock_whisper, sample_wav_content):
        mock_whisper.transcribe.return_value = {"text": " Hello, this is a test. "}

        response = client.post(
            "/audio-to-text",
            files={"file": ("test.wav", sample_wav_content, "audio/wav")}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["text"] == "Hello, this is a test."
        mock_whisper.transcribe.assert_called_once()

    @patch("main.whisper_model")
    def test_unsupported_file_type(self, mock_whisper, sample_wav_content):
        response = client.post(
            "/audio-to-text",
            files={"file": ("test.txt", b"not audio", "text/plain")}
        )

        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]

    def test_whisper_model_not_loaded(self, sample_wav_content):
        with patch("main.whisper_model", None):
            response = client.post(
                "/audio-to-text",
                files={"file": ("test.wav", sample_wav_content, "audio/wav")}
            )

            assert response.status_code == 500
            assert "Whisper model not loaded" in response.json()["detail"]

    @patch("main.whisper_model")
    @patch("tempfile.NamedTemporaryFile")
    def test_file_cleanup_on_success(self, mock_tempfile, mock_whisper, sample_wav_content):
        mock_temp = MagicMock()
        mock_temp.__enter__.return_value = mock_temp
        mock_temp.__exit__.return_value = None
        mock_temp.name = "tmp_test_audio.wav"
        mock_tempfile.return_value = mock_temp
        
        mock_whisper.transcribe.return_value = {"text": "Test transcription"}
        
        with patch("os.unlink") as mock_unlink:
            response = client.post(
                "/audio-to-text",
                files={"file": ("test.wav", sample_wav_content, "audio/wav")}
            )

            assert response.status_code == 200
            mock_unlink.assert_called_once_with("tmp_test_audio.wav")

    @patch("main.whisper_model")
    @patch("tempfile.NamedTemporaryFile")
    def test_file_cleanup_on_error(self, mock_tempfile, mock_whisper, sample_wav_content):
        mock_temp = MagicMock()
        mock_temp.__enter__.return_value = mock_temp
        mock_temp.__exit__.return_value = None
        mock_temp.name = "tmp_test_audio.wav"
        mock_tempfile.return_value = mock_temp

        mock_whisper.transcribe.side_effect = Exception("Transcription error")

        with patch("os.unlink") as mock_unlink:
            response = client.post(
                "/audio-to-text",
                files={"file": ("test.wav", sample_wav_content, "audio/wav")}
            )

            assert response.status_code == 500
            mock_unlink.assert_called()

class TestSupportedAudioFormats:
    """Test various audio format support"""
    
    @pytest.mark.parametrize("content_type,expected_valid", [
        ("audio/wav", True),
        ("audio/mp3", True),
        ("audio/m4a", True),
        ("audio/ogg", True),
        ("audio/flac", True),
        ("audio/aac", False),
        ("video/mp4", False),
        ("text/plain", False),
        ("application/octet-stream", False),
    ])
    @patch("main.whisper_model")
    def test_file_type_validation(self, mock_whisper, content_type, expected_valid):
        mock_whisper.transcribe.return_value = {"text": "Test"}

        response = client.post(
            "/audio-to-text",
            files={"file": (f"test.{content_type.split('/')[1]}", b"fake content", content_type)}
        )

        if expected_valid:
            # Should be successful or return a different error (not file type)
            if response.status_code == 400:
                assert "Unsupported file type" not in response.json().get("detail", "")
        else:
            assert response.status_code == 400
            assert "Unsupported file type" in response.json()["detail"]

class TestWhisperModelIntegration:
    """Test integration with Whisper model behavior"""
    
    @patch("main.whisper_model")
    def test_whisper_model_various_outputs(self, mock_whisper, sample_wav_content):
        test_cases = [
            {"text": ""},  # Empty transcription
            {"text": "   "},  # Whitespace only
            {"text": "Hello world!"},  # Normal case
            {"text": "  Hello world!  "},  # With padding whitespace
            {"text": "Multiple sentences. With punctuation! And more."},  # Complex case
        ]

        for test_case in test_cases:
            mock_whisper.transcribe.return_value = test_case

            response = client.post(
                "/audio-to-text",
                files={"file": ("test.wav", sample_wav_content, "audio/wav")}
            )

            assert response.status_code == 200
            data = response.json()
            assert data["text"] == test_case["text"].strip()

    @patch("main.whisper_model")
    def test_whisper_model_error_handling(self, mock_whisper, sample_wav_content):
        error_cases = [
            RuntimeError("CUDA out of memory"),
            FileNotFoundError("Audio file not found"),
            ValueError("Invalid audio format"),
            Exception("Unknown error"),
        ]

        for error in error_cases:
            mock_whisper.transcribe.side_effect = error

            response = client.post(
                "/audio-to-text",
                files={"file": ("test.wav", sample_wav_content, "audio/wav")}
            )

            assert response.status_code == 500
            assert "Error processing audio" in response.json()["detail"]

class TestEdgeCases:
    """Test edge cases and boundary conditions"""
    
    @patch("main.whisper_model")
    def test_very_large_file_handling(self, mock_whisper):
        # Simulate a large file (10MB of zeros)
        large_content = b'\x00' * (10 * 1024 * 1024)
        mock_whisper.transcribe.return_value = {"text": "Large file transcription"}

        response = client.post(
            "/audio-to-text",
            files={"file": ("large_file.wav", large_content, "audio/wav")}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["text"] == "Large file transcription"

    @patch("main.whisper_model")
    def test_file_with_no_extension(self, mock_whisper):
        mock_whisper.transcribe.return_value = {"text": "No extension file"}

        response = client.post(
            "/audio-to-text",
            files={"file": ("audiofile", b"fake content", "audio/wav")}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["text"] == "No extension file"

    @patch("main.whisper_model")
    def test_file_with_multiple_extensions(self, mock_whisper):
        mock_whisper.transcribe.return_value = {"text": "Multiple extensions"}

        response = client.post(
            "/audio-to-text",
            files={"file": ("audio.backup.wav", b"fake content", "audio/wav")}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["text"] == "Multiple extensions"