"""Decode complete source audio; never silently shorten or normalize it."""
import math
import torch
import torchaudio

from acestep.audio_utils import read_audio_array


def load_audio_stereo(audio_path: str, target_sample_rate: int, max_duration: float):
    values, sr = read_audio_array(audio_path, always_2d=True)
    if values.shape[1] not in (1, 2) or values.shape[0] <= 0:
        raise ValueError("Training source must be nonempty mono or stereo audio")
    duration = values.shape[0] / sr
    if not math.isfinite(duration) or duration > max_duration:
        raise ValueError("Training source exceeds max_duration; refusing to truncate")
    audio = torch.from_numpy(values.T.copy())
    if not bool(torch.isfinite(audio).all()):
        raise ValueError("Training source contains nonfinite audio")
    if sr != target_sample_rate:
        audio = torchaudio.transforms.Resample(sr, target_sample_rate)(audio)
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    return audio, target_sample_rate
