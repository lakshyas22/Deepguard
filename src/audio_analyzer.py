"""
src/audio_analyzer.py
=====================
Audio deepfake detector using a fine-tuned Wav2Vec2 model.
Model stored at: models/audio_model/  (a HuggingFace directory)
Trained on ASVspoof dataset.

Returns 0.5 (neutral) when no model is loaded.
Always set audio_weight=0.0 in DeepfakeFusion when no audio model exists.
"""

import os
import torch
import numpy as np
import subprocess


class AudioAnalyzer:

    NEUTRAL = 0.5

    def __init__(self, model_path=None):
        self.device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sr        = 16000
        self.processor = None
        self.model     = None

        if model_path and os.path.isdir(model_path):
            try:
                from transformers import (
                    Wav2Vec2ForSequenceClassification,
                    Wav2Vec2Processor,
                )
                self.processor = Wav2Vec2Processor.from_pretrained(model_path)
                self.model     = Wav2Vec2ForSequenceClassification.from_pretrained(model_path)
                self.model.eval().to(self.device)
                print(f'✅ Audio model loaded from {model_path}')
            except Exception as e:
                print(f'⚠ Audio model failed: {e}')
                self.model = self.processor = None
        else:
            print('⚠ No audio model — score will be neutral (0.5)')

    def _extract_audio(self, video_path, out='/tmp/deepguard_audio.wav'):
        r = subprocess.run([
            'ffmpeg', '-i', video_path, '-vn',
            '-acodec', 'pcm_s16le', '-ar', str(self.sr), '-ac', '1',
            out, '-y', '-loglevel', 'quiet',
        ], capture_output=True)
        return out if r.returncode == 0 else None

    def analyze(self, video_path, chunk_seconds=5):
        """Returns float [0,1]: 0=REAL, 1=FAKE, 0.5=uncertain."""
        if self.model is None:
            return self.NEUTRAL

        audio_path = self._extract_audio(video_path)
        if not audio_path or not os.path.exists(audio_path):
            return self.NEUTRAL

        try:
            import librosa
            audio, _ = librosa.load(audio_path, sr=self.sr)
        except Exception:
            return self.NEUTRAL

        if len(audio) < self.sr:
            return self.NEUTRAL

        chunk_len = chunk_seconds * self.sr
        chunks = [
            audio[i: i + chunk_len]
            for i in range(0, len(audio), chunk_len)
            if len(audio[i: i + chunk_len]) >= self.sr
        ]

        scores = []
        try:
            with torch.no_grad():
                for chunk in chunks:
                    inputs = self.processor(
                        chunk, sampling_rate=self.sr,
                        return_tensors='pt', padding=True,
                    )
                    logits = self.model(inputs.input_values.to(self.device)).logits
                    scores.append(torch.softmax(logits, dim=-1)[0][1].item())
        except Exception:
            return self.NEUTRAL

        return float(np.mean(scores)) if scores else self.NEUTRAL
