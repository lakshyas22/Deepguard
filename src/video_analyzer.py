"""
src/video_analyzer.py
=====================
Deepfake video analyser — ResNeXt 32x4d + LSTM architecture.

Architecture is auto-detected from the checkpoint:
    model.0–model.7  →  ResNeXt backbone (groups=32, width_per_group=4)
                         Block counts are inferred from state_dict keys,
                         so both ResNeXt-50 [3,4,6,3] and
                         ResNeXt-101 [3,4,23,3] checkpoints load correctly.
    lstm             →  Single-layer LSTM, input_size=2048, bias=False
    linear1          →  Linear(hidden_size → 2)  |  class 0=FAKE, class 1=REAL

Trained on FaceForensics++ with 100-frame sequences.
All 100 frames MUST be passed as one sequence — the LSTM needs full
temporal context. Running frames independently gives wrong results.
"""

import os
import cv2
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from facenet_pytorch import MTCNN


# ── Helpers ───────────────────────────────────────────────────────────────────

def _infer_hidden_size(state_dict):
    w = state_dict.get('lstm.weight_hh_l0')
    return w.shape[1] if w is not None else 512


def _infer_layer_blocks(state_dict):
    """
    Count how many Bottleneck blocks exist in each of the 4 ResNet layers
    by scanning state_dict keys of the form  model.<layer_idx>.<block_idx>.*

    layer1 → model.4, layer2 → model.5, layer3 → model.6, layer4 → model.7
    Returns list [n1, n2, n3, n4].
    """
    layer_map = {4: set(), 5: set(), 6: set(), 7: set()}
    for key in state_dict:
        parts = key.split('.')
        # keys look like: model.6.3.conv1.weight
        if len(parts) >= 3 and parts[0] == 'model':
            try:
                layer_idx = int(parts[1])
                block_idx = int(parts[2])
                if layer_idx in layer_map:
                    layer_map[layer_idx].add(block_idx)
            except ValueError:
                pass

    blocks = [
        len(layer_map[4]) or 3,   # layer1  default 3
        len(layer_map[5]) or 4,   # layer2  default 4
        len(layer_map[6]) or 6,   # layer3  default 6  (ResNeXt-50)
        len(layer_map[7]) or 3,   # layer4  default 3
    ]
    return blocks


# ── Model ─────────────────────────────────────────────────────────────────────

class ResNetLSTM(nn.Module):
    def __init__(self, hidden_size=512, num_classes=2, layers=(3, 4, 6, 3)):
        super().__init__()
        from torchvision.models.resnet import ResNet, Bottleneck
        # groups=32, width_per_group=4 → ResNeXt 32x4d (confirmed from checkpoint)
        resnext = ResNet(Bottleneck, list(layers), groups=32, width_per_group=4)
        self.model = nn.Sequential(
            resnext.conv1,    # model.0
            resnext.bn1,      # model.1
            resnext.relu,     # model.2
            resnext.maxpool,  # model.3
            resnext.layer1,   # model.4
            resnext.layer2,   # model.5
            resnext.layer3,   # model.6
            resnext.layer4,   # model.7
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.lstm    = nn.LSTM(
            input_size=2048, hidden_size=hidden_size,
            num_layers=1, batch_first=True, bias=False,
        )
        self.linear1 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        x = self.model(x)
        x = self.avgpool(x)
        x = x.view(B, T, 2048)
        _, (h_n, _) = self.lstm(x)
        return self.linear1(h_n[-1])


# ── VideoAnalyzer ─────────────────────────────────────────────────────────────

class VideoAnalyzer:

    def __init__(self, model_path=None, num_frames=100):
        self.device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_frames = num_frames

        self.face_detector = MTCNN(
            keep_all=False, device=self.device,
            margin=20, min_face_size=60, post_process=False,
        )

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        if model_path and os.path.exists(model_path):
            state = torch.load(model_path, map_location=self.device, weights_only=True)
            if isinstance(state, dict):
                if 'state_dict' in state:
                    state = state['state_dict']
                elif 'model' in state and not any(k.startswith('model.') for k in state):
                    state = state['model']

            hidden = _infer_hidden_size(state)
            layers = _infer_layer_blocks(state)   # ← auto-detect from checkpoint
            print(f'ℹ  Detected backbone layers: {layers}  hidden_size: {hidden}')

            self.model = ResNetLSTM(hidden_size=hidden, layers=layers)
            self.model.load_state_dict(state)
            print(f'✅ Video model loaded ({model_path})')
        else:
            print('⚠ Video model not found — using default ResNetLSTM')
            self.model = ResNetLSTM()

        self.model.eval().to(self.device)

    # ─────────────────────────────────────────────────────────────────────────

    def _extract_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, max(total - 1, 0), min(self.num_frames, max(total, 1)), dtype=int)
        frames  = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames

    def _detect_faces(self, frames):
        crops = []
        for frame in frames:
            crop = None
            try:
                boxes, probs = self.face_detector.detect(frame)
                if boxes is not None and probs is not None and probs[0] >= 0.90:
                    x1, y1, x2, y2 = [int(v) for v in boxes[0]]
                    h, w = frame.shape[:2]
                    face = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
                    if face.size > 0 and face.shape[0] >= 40 and face.shape[1] >= 40:
                        crop = face
            except Exception:
                pass
            crops.append(crop)
        return crops

    def analyze(self, video_path):
        """Returns float [0,1]: 0=REAL, 1=FAKE, 0.5=uncertain."""
        frames = self._extract_frames(video_path)
        if not frames:
            return 0.5

        crops = self._detect_faces(frames)
        if not any(c is not None for c in crops):
            return 0.5

        filled = [c if c is not None else f for c, f in zip(crops, frames)]
        if len(filled) < self.num_frames:
            filled += [filled[-1]] * (self.num_frames - len(filled))
        filled = filled[:self.num_frames]

        seq = torch.stack([self.transform(f) for f in filled]).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits    = self.model(seq)
            # class 0 = FAKE, class 1 = REAL (confirmed from checkpoint label mapping)
            fake_prob = torch.softmax(logits, dim=1)[0][0].item()

        return fake_prob
