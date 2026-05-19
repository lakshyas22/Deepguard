"""
src/fusion.py
=============
Fuses video + audio scores into a single deepfake prediction.

Score convention:  0.0 = REAL   1.0 = FAKE   0.5 = uncertain
"""


class DeepfakeFusion:

    def __init__(self, video_weight=1.0, audio_weight=0.0, threshold=0.50):
        assert video_weight + audio_weight > 0
        total    = video_weight + audio_weight
        self.vw  = video_weight / total
        self.aw  = audio_weight / total
        self.thr = threshold

    def fuse(self, video_score, audio_score):
        combined = self.vw * video_score + self.aw * audio_score
        label    = "FAKE" if combined >= self.thr else "REAL"

        distance     = abs(combined - self.thr)
        max_distance = (1.0 - self.thr) if label == "FAKE" else self.thr
        confidence   = round(min((distance / max_distance) * 100, 100.0), 1) if max_distance else 100.0

        warning = None
        if self.aw > 0 and abs(video_score - audio_score) > 0.35:
            dominant = 'video' if (self.vw * video_score) > (self.aw * audio_score) else 'audio'
            warning  = (f'Video ({video_score:.0%}) and audio ({audio_score:.0%}) '
                        f'disagree — {dominant} signal is dominant')

        return {
            "label"         : label,
            "confidence"    : confidence,
            "video_score"   : round(video_score * 100, 1),
            "audio_score"   : round(audio_score * 100, 1),
            "combined_score": round(combined * 100, 1),
            "warning"       : warning,
        }
