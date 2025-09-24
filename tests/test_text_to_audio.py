import pytest
from unittest.mock import patch, MagicMock
import numpy as np

from main import text_to_audio, TextInput
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

class TestTextToAudioFunction:
    """Test the text_to_audio function directly"""
    
    @pytest.mark.asyncio
    @patch("main.tts_model")
    @patch("soundfile.write")
    @patch("tempfile.NamedTemporaryFile")
    async def test_successful_text_to_audio(self, mock_tempfile, mock_sf_write, mock_tts_model):
        # Setup mocks
        mock_temp = MagicMock()
        mock_temp.__enter__.return_value = mock_temp
        mock_temp.__exit__.return_value = None
        mock_temp.name = "tmp_generated_audio.wav"
        mock_tempfile.return_value = mock_temp
        
        # Mock audio generation
        mock_audio = np.array([0.1, 0.2, 0.3, 0.4])
        mock_tts_model.generate.return_value = mock_audio
        
        text_input = TextInput(text="Hello, world!")
        await text_to_audio(text_input)
        
        # Verify the function calls
        mock_tts_model.generate.assert_called_once_with(
            text="Hello, world!",
            prompt_wav_path=None,
            cfg_value=2.0,
            inference_timesteps=10
        )
        mock_sf_write.assert_called_once_with("tmp_generated_audio.wav", mock_audio, 16000)

    @pytest.mark.asyncio
    async def test_tts_model_not_loaded(self):
        with patch("main.tts_model", None):
            text_input = TextInput(text="Hello, world!")
            
            with pytest.raises(Exception) as exc_info:
                await text_to_audio(text_input)
            
            assert "VoxCPM TTS model not loaded" in str(exc_info.value)

    @pytest.mark.asyncio
    @patch("main.tts_model", MagicMock())
    async def test_empty_text_error(self):
        text_input = TextInput(text="")
        
        with pytest.raises(Exception) as exc_info:
            await text_to_audio(text_input)
        
        assert "Text cannot be empty" in str(exc_info.value)

    @pytest.mark.asyncio
    @patch("main.tts_model", MagicMock())
    async def test_whitespace_only_text_error(self):
        text_input = TextInput(text="   \n\t  ")
        
        with pytest.raises(Exception) as exc_info:
            await text_to_audio(text_input)
        
        assert "Text cannot be empty" in str(exc_info.value)

class TestTextInputValidation:
    """Test TextInput model validation"""
    
    def test_valid_text_input(self):
        valid_inputs = [
            "Hello, world!",
            "This is a longer sentence with punctuation.",
            "123 numbers and symbols!@#",
            "Multi-line\ntext\ninput",
            "Unicode: café, naïve, résumé",
        ]
        
        for text in valid_inputs:
            input_obj = TextInput(text=text)
            assert input_obj.text == text

    def test_text_input_type_validation(self):
        # Test that non-string inputs are handled
        with pytest.raises((ValueError, TypeError)):
            TextInput(text=123)
        
        with pytest.raises((ValueError, TypeError)):
            TextInput(text=None)
        
        with pytest.raises((ValueError, TypeError)):
            TextInput(text=[])

class TestVoxCPMBehavior:
    """Test VoxCPM model integration"""
    
    @pytest.mark.asyncio
    @patch("main.tts_model")
    @patch("soundfile.write")
    @patch("tempfile.NamedTemporaryFile")
    async def test_different_text_lengths(self, mock_tempfile, mock_sf_write, mock_tts_model):
        mock_temp = MagicMock()
        mock_temp.__enter__.return_value = mock_temp
        mock_temp.__exit__.return_value = None
        mock_temp.name = "tmp_test.wav"
        mock_tempfile.return_value = mock_temp
        
        test_texts = [
            "Hi",  # Very short
            "This is a medium length sentence for testing.",  # Medium
            "This is a much longer text input that contains multiple sentences.",  # Long
        ]
        
        for text in test_texts:
            mock_audio = np.array([0.1, 0.2, 0.3])
            mock_tts_model.generate.return_value = mock_audio
            
            text_input = TextInput(text=text)
            await text_to_audio(text_input)
            
            mock_tts_model.generate.assert_called_with(
                text=text,
                prompt_wav_path=None,
                cfg_value=2.0,
                inference_timesteps=10
            )

class TestSpecialCharacters:
    """Test handling of special characters and edge cases in text with VoxCPM"""
    
    @pytest.mark.asyncio
    @patch("main.tts_model")
    @patch("soundfile.write")
    @patch("tempfile.NamedTemporaryFile")
    async def test_special_characters(self, mock_tempfile, mock_sf_write, mock_tts_model):
        mock_temp = MagicMock()
        mock_temp.__enter__.return_value = mock_temp
        mock_temp.__exit__.return_value = None
        mock_temp.name = "tmp_audio.wav"
        mock_tempfile.return_value = mock_temp
        
        special_texts = [
            "Hello, world! How are you?",  # Punctuation
            "Test with numbers: 123, 456.789",  # Numbers
            "Unicode: café, naïve, résumé",  # Unicode characters
            "Mixed: Hello 123 café! @test",  # Mixed content
        ]
        
        for text in special_texts:
            mock_audio = np.array([0.1, 0.2, 0.3])
            mock_tts_model.generate.return_value = mock_audio
            
            text_input = TextInput(text=text)
            await text_to_audio(text_input)
            
            mock_tts_model.generate.assert_called_with(
                text=text,
                prompt_wav_path=None,
                cfg_value=2.0,
                inference_timesteps=10
            )