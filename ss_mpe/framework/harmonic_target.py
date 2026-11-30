# Alternative target for the harmonic loss (config: harmonic_target='floor_harmonic')

# My imports
from .hcqtmodule import HCQT

# Regular imports
import torch.nn.functional as F
import librosa
import numpy as np
import torch


__all__ = [
    'FloorHarmonicTarget'
]


class FloorHarmonicTarget(torch.nn.Module):
    """
    Harmonic sum over the local-floor-removed HCQT, used in place of the weighted sum 'db_h'
    as the target of the harmonic loss. Uses no labels.

    1. HCQT with harmonics 1..10 (bins whose centre frequency h * f exceeds max_hz are set to zero)
    2. rescaled decibels in [0, 1] (0 dB = maximum over all channels of the clip, floor -80 dB)
    3. per channel, subtract the median over +/- half an octave along frequency, clamp at 0
    4. weighted sum over harmonics with weights proportional to 1 / h (summing to 1)
    5. divide by the maximum of the clip, so that the target lies in [0, 1] like 'db_h'

    Constants were chosen on single notes of the NSynth validation split
    (scripts/hcqt_f0_argmax_search.py in the outer repository). This module is not part of
    the model and is not saved with checkpoints.
    """

    HARMONICS = list(range(1, 11))
    # Rows (frames) processed at once by the median filter, to bound GPU memory
    CHUNK = 1024

    def __init__(self, sample_rate, hop_length, fmin, bins_per_octave, n_bins, max_hz=8000.):
        super().__init__()

        self.hcqt = HCQT(sample_rate=sample_rate, hop_length=hop_length, fmin=fmin,
                         bins_per_octave=bins_per_octave, n_bins=n_bins, gamma=None,
                         harmonics=self.HARMONICS)

        # Median window spans one octave (+/- half an octave)
        self.half_window = bins_per_octave // 2

        # Zero out bins above the highest frequency present in the training data (NSynth, 16 kHz)
        valid = librosa.midi_to_hz(self.hcqt.midi_freqs) <= max_hz
        self.register_buffer('valid', torch.from_numpy(valid.astype(np.float32))[None, :, :, None])

        weights = 1 / torch.Tensor(self.HARMONICS)
        self.register_buffer('weights', weights / weights.sum())

    def remove_floor(self, x):
        """
        Subtract the local median along frequency from a (B x F x T) tensor and clamp at 0.
        """

        B, n_bins, T = x.shape

        # Treat every frame as an independent row (B * T x F)
        rows = x.transpose(1, 2).reshape(B * T, n_bins)

        out = []
        for start in range(0, rows.size(0), self.CHUNK):
            chunk = rows[start: start + self.CHUNK]
            # Repeat the edge values, as mode='nearest' of scipy.ndimage.median_filter
            padded = F.pad(chunk.unsqueeze(1), (self.half_window, self.half_window),
                           mode='replicate').squeeze(1)
            floor = padded.unfold(-1, 2 * self.half_window + 1, 1).median(-1).values
            out.append(torch.clamp(chunk - floor, min=0))

        return torch.cat(out).reshape(B, T, n_bins).transpose(1, 2)

    @torch.no_grad()
    def forward(self, audio):
        """
        Parameters
        ----------
        audio : Tensor (B x 1 x N)

        Returns
        ----------
        target : Tensor (B x F x T) in [0, 1]
        """

        with torch.autocast(device_type=audio.device.type, enabled=False):
            amplitude = self.hcqt(audio).abs() * self.valid

            features = self.hcqt.to_decibels(amplitude, rescale=True)

            target = 0
            for i in range(len(self.HARMONICS)):
                target = target + self.weights[i] * self.remove_floor(features[:, i])

            peak = target.amax(dim=(-2, -1), keepdim=True)
            target = target / torch.clamp(peak, min=1e-8)

        return target
