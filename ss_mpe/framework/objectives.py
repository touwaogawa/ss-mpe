# Author: Frank Cwitkowitz <fcwitkow@ur.rochester.edu>

import torch.nn.functional as F
import torch
import math


__all__ = [
    'compute_support_loss',
    'compute_harmonic_loss',
    'compute_sparsity_loss',
    'sample_random_equalization',
    'sample_parabolic_equalization',
    'sample_gaussian_equalization',
    'sample_eq_tilt',
    'compute_timbre_loss',
    'compute_geometric_loss',
    'compute_supervised_loss',
    'compute_overtone_loss',
    'compute_smoothness_loss',
    'compute_floor_explain10_loss',
    'compute_floor_noisy_or10_loss',
    'compute_floor_noisy_or10_focal_loss',
    'compute_hpss_explain10_loss',
    'compute_mix_noisy_or10_loss',
    'compute_mix3_noisy_or10_loss',
    'compute_mix_noisy_or_skip2_loss',
    'compute_mix_octave_noisy_or10_loss',
    'compute_hpss_noisy_or10_loss',
    'compute_noise_loss',
    'compute_vibrato_loss',
    'clean_salience_by_residual',
    'compute_mixture_loss',
    'build_input_mixture'
]


def compute_support_loss(embeddings, h1_features):
    # Set the weight for positive activations to zero
    pos_weight = torch.tensor(0)

    # Compute support loss as BCE of activations with respect to features (negative activations only)
    support_loss = F.binary_cross_entropy_with_logits(embeddings, h1_features, reduction='none', pos_weight=pos_weight)

    # Sum across frequency bins and average across time and batch
    support_loss = support_loss.sum(-2).mean(-1).mean(-1)

    return support_loss


def compute_harmonic_loss(embeddings, salience):
    # Set the weight for negative activations to zero
    neg_weight = torch.tensor(0)

    # Compute harmonic loss as BCE of activations with respect to salience estimate (positive activations only)
    harmonic_loss = F.binary_cross_entropy_with_logits(-embeddings, (1 - salience), reduction='none', pos_weight=neg_weight)

    # Sum across frequency bins and average across time and batch
    harmonic_loss = harmonic_loss.sum(-2).mean(-1).mean(-1)

    return harmonic_loss


def compute_sparsity_loss(activations):
    # Compute sparsity loss as the L1 norm of the activations
    sparsity_loss = torch.norm(activations, 1, dim=-2)

    # Average loss across time and batch
    sparsity_loss = sparsity_loss.mean(-1).mean(-1)

    return sparsity_loss


def sample_random_equalization(n_bins, batch_size=1, n_points=None, std_dev=0.10, device='cpu'):
    """
    Uniformly sample multiplicative equalization factors and upsample to cover whole frequency spectrum.

    Parameters
    ----------
    n_bins : int
      Final number of frequency bins
    batch_size : int
      Number of curves to sample
    n_points : int or None (optional)
      Number of peaks/troughs to sample
    std_dev : float
      Standard deviation of boost/cut
    device : string
      Device on which to initialize curves

    Returns
    ----------
    curves : Tensor (B x F)
      Sampled equalization curves
    """

    if n_points is None:
        # Default to provided output size
        n_points = n_bins

    # Sample a random equalization curve factor for each sample in batch
    curves = 1 + torch.randn(size=(batch_size, 1, n_points), device=device) * std_dev

    if n_bins != n_points:
        # Upsample equalization curves to number of frequency bins via linear interpolation
        curves = F.interpolate(curves, size=n_bins, mode='linear', align_corners=True)

    # Remove channel dimension
    curves = curves.squeeze(-2)

    return curves


def sample_parabolic_equalization(n_bins, batch_size=1, pointiness=1, device=None):
    """
    Randomly sample parabolic equalization curves covering whole frequency spectrum.

    Parameters
    ----------
    n_bins : int
      Number of frequency bins
    batch_size : int
      Number of curves to sample
    pointiness : float
      Multiplier to shrink parabolic opening
    device : string
      Device on which to initialize curves

    Returns
    ----------
    curves : Tensor (B x F)
      Sampled equalization curves
    """

    # Randomly sample parametric parabolic functions
    alpha, beta = torch.rand(size=(2, batch_size, 1), device=device)
    # Scale parameters to appropriate ranges
    alpha, beta = alpha / (n_bins - 1) ** 2, beta * (n_bins - 1)

    # Create a Tensor of indices for frequency bins of each curve
    idcs = torch.arange(n_bins, device=device).repeat((batch_size, 1))

    # Compute parabolic equalization curves
    curves = 1 - pointiness * alpha * (idcs - beta) ** 2

    return curves


def sample_gaussian_equalization(n_bins, batch_size=1, max_A=0.25, max_std_dev=None, fixed_shape=False, device=None):
    """
    Randomly sample Gaussian equalization curves covering whole frequency spectrum.

    Parameters
    ----------
    n_bins : int
      Number of frequency bins
    batch_size : int
      Number of curves to sample
    max_A : float
      Maximum amplitude of sampled Gaussians
    max_std_dev : float or None (optional)
      Maximum standard deviation of sampled Gaussians
    device : string
      Device on which to initialize curves

    Returns
    ----------
    curves : Tensor (B x F)
      Sampled equalization curves
    """

    if max_std_dev is None:
        # Default to 10% of frequency bins
        max_std_dev = 0.10 * n_bins

    # Randomly sample parametric Gaussian functions
    A, mu, sigma = torch.rand(size=(3, batch_size, 1), device=device)

    if fixed_shape:
        # Amplitude and standard deviation go to maximum values
        A, sigma = A.round(), torch.ones_like(sigma, device=device)

    # Scale parameters to appropriate ranges
    A, mu, sigma = max_A * (A * 2 - 1), mu * (n_bins - 1), sigma * max_std_dev

    # Create a Tensor of indices for frequency bins of each curve
    idcs = torch.arange(n_bins, device=device).repeat((batch_size, 1))

    # Compute Gaussian equalization curves
    curves = 1 + A * torch.exp(-0.5 * (idcs - mu) ** 2 / sigma ** 2)

    return curves


def sample_eq_tilt(n_bins, batch_size=1, max_db=0.0, bins_per_octave=60, device=None):
    """
    Randomly sample a linear (in octaves) dB tilt per batch entry: a pivot bin and a slope,
    clamped to +/- one octave from the pivot so no bin is shifted by more than the slope.

    Parameters
    ----------
    n_bins : int
      Number of frequency bins spanned by the curve
    batch_size : int
      Number of curves to sample
    max_db : float
      Maximum magnitude of the sampled slope (dB per octave)
    bins_per_octave : int
      Number of bins spanned by one octave
    device : string
      Device on which to initialize curves

    Returns
    ----------
    tilt : Tensor (B x F)
      Additive shift, in rescaled-decibel units (i.e. dB / 80), to apply to equalized features
    """

    # Randomly sample a pivot bin and a slope (dB per octave) for each curve in batch
    pivot = torch.randint(0, n_bins, size=(batch_size, 1), device=device).float()
    slope = max_db * (2 * torch.rand(size=(batch_size, 1), device=device) - 1)

    # Create a Tensor of indices for frequency bins of each curve
    idcs = torch.arange(n_bins, device=device).repeat((batch_size, 1))

    # Normalize distance from pivot in octaves, clamped to +/- 1 octave so the tilt saturates
    octave_dist = torch.clamp((idcs - pivot) / bins_per_octave, min=-1, max=1)

    # Convert dB tilt to an additive shift in rescaled-decibel units (80 dB floor, as in HCQT.rescale_decibels)
    tilt = slope * octave_dist / 80

    return tilt


def apply_random_eq(features, hcqt, eq_fn, use_eq_tilt=False, tilt_max_db=0.0, **eq_kwargs):
    # Obtain dimensionality of features and appropriate device
    (B, H, K, _), device = features.size(), features.device

    # Extract relevant HCQT parameters
    bins_per_octave = hcqt.bins_per_octave

    # Obtain center frequencies (MIDI) associated with each HCQT bin
    midi_freqs = torch.from_numpy(hcqt.midi_freqs).to(device)

    # Infer the number of bins per semitone
    bins_per_semitone = bins_per_octave / 12

    # Determine semitone span of frequency support
    semitone_span = midi_freqs.max() - midi_freqs.min()

    # Determine how many bins are represented across all harmonics
    n_psuedo_bins = (bins_per_semitone * semitone_span).round()

    # Determine how many octaves have been covered
    n_octaves = int(torch.ceil(n_psuedo_bins / bins_per_octave))

    # Perform equalization over full octave
    n_total_bins = n_octaves * bins_per_octave

    # Randomly sample an equalization curve for each sample in batch
    curves = eq_fn(n_total_bins, batch_size=B, device=device, **eq_kwargs)

    # Determine nearest equalization corresponding to each frequency bin
    equalization_bins = bins_per_semitone * (midi_freqs - midi_freqs.min())
    # Round, convert equalization bins to integers, and flatten
    equalization_bins = equalization_bins.round().long().flatten()
    # Obtain indices corresponding to equalization for each sample in the batch
    equalization_idcs = torch.meshgrid(torch.arange(B, device=device), equalization_bins)
    # Obtain the equalization for each sample in the batch
    equalization = curves[equalization_idcs].view(B, H, K, -1)

    # Apply sampled equalization curves to the batch and clamp features
    equalized_features = torch.clip(equalization * features, min=0, max=1)

    if use_eq_tilt and tilt_max_db > 0:
        # Randomly sample a linear dB tilt curve (independent of the equalization curve above) for each batch entry
        tilt_curves = sample_eq_tilt(n_total_bins, batch_size=B, max_db=tilt_max_db,
                                     bins_per_octave=bins_per_octave, device=device)
        # Map the tilt curve onto frequency bins the same way as the equalization curve
        tilt = tilt_curves[equalization_idcs].view(B, H, K, -1)
        # Add the tilt on top of the equalized features and re-clamp, but leave bins already at the floor (silence) untouched
        equalized_features = torch.where(equalized_features == 0, equalized_features,
                                         torch.clip(equalized_features + tilt, min=0, max=1))

    return equalized_features


def compute_timbre_loss(model, features, embeddings, eq_fn, detach=False, use_eq_tilt=False, tilt_max_db=0.0, **eq_kwargs):
    # Perform random equalizations on batch of features
    equalized_features = apply_random_eq(features, model.hcqt, eq_fn, use_eq_tilt=use_eq_tilt,
                                         tilt_max_db=tilt_max_db, **eq_kwargs)

    # Process equalized features with provided model
    equalization_embeddings = model(equalized_features)[0]

    # Convert both sets of logits to activations (implicit pitch salience)
    original_salience, equalization_salience = torch.sigmoid(embeddings), torch.sigmoid(equalization_embeddings)

    if detach:
        # Treat original activations as fixed targets
        original_salience = original_salience.detach()

    # Compute timbre loss as BCE of embeddings computed from equalized features with respect to original activations
    timbre_loss = F.binary_cross_entropy_with_logits(equalization_embeddings, original_salience, reduction='none')

    # Sum across frequency bins and average across time and batch
    timbre_loss = timbre_loss.sum(-2).mean(-1).mean(-1)

    return timbre_loss


def apply_translation(tensor, shifts, axis=-1, val=None):
    """
    Perform an independent translation on each entry of a tensor.

    Parameters
    ----------
    tensor : Tensor (B x ...)
      Input tensor with at least 2 dimensions
    shifts : Tensor (B)
      Independent translations to perform
    axis : int
      Axis to translate
    val : float or None (optional)
      Value to insert or None to wrap original data

    Returns
    ----------
    translated : Tensor (B x ...)
      Original tensor translated as specified
    """

    # Determine dimensionality and device of input tensor
    dimensionality, device = tensor.size(), tensor.device

    # Copy original tensor
    tensor = tensor.clone()

    if val is not None:
        # Initialize hidden data to replace wrapped elements
        hidden_data = torch.full(dimensionality, val, device=device)
        # Combine original and hidden data to disable wrapping
        tensor = torch.cat([tensor, hidden_data], dim=axis)

    # Translate each entry by specified amount at specified axis
    translated = torch.cat([x.unsqueeze(0).roll(k.item(), axis)
                            for x, k in zip(tensor, shifts)])

    # Trim translated tensor to original dimensionality
    translated = translated.narrow(axis, 0, dimensionality[axis])

    return translated


def apply_distortion(tensor, stretch_factors):
    """
    Perform an independent distortion on each entry of a tensor.

    Parameters
    ----------
    tensor : Tensor (B x C x H x W)
      Input tensor with standard 4 dimensions
    stretch_factors : Tensor (B)
      Independent distortions to perform

    Returns
    ----------
    distorted : Tensor (B x ...)
      Original tensor distorted as specified
    """

    # Initialize list for distortions
    distorted = list()

    # Loop through each entry and scale
    for x, t in zip(tensor, stretch_factors):
        # Stretch entry by specified factor using linear interpolation
        distorted_ = F.interpolate(x, scale_factor=t.item(), mode='linear')

        if t >= 1:
            # Determine starting index to center distortion
            start_idx = (distorted_.size(-1) - x.size(-1)) // 2
            # Center distorted tensor and trim to original width
            distorted_ = distorted_.narrow(-1, start_idx, x.size(-1))
        else:
            # Determine total padding necessary
            pad_t = x.size(-1) - distorted_.size(-1)
            # Distribute padding between both sides
            pad_l, pad_r = pad_t // 2, pad_t - pad_t // 2
            # Pad distorted tensor to match original width
            distorted_ = F.pad(distorted_, (pad_l, pad_r))

        # Append distorted entry to distortion list
        distorted.append(distorted_.unsqueeze(0))

    # Combine all distorted entries
    distorted = torch.cat(distorted)

    return distorted


def compute_geometric_loss(model, features, embeddings, max_shift_v, max_shift_h, max_stretch_factor, detach=False):
    # Determine batch size
    B = features.size(0)

    # Sample a random vertical / horizontal shift for each sample in the batch
    v_shifts = torch.randint(low=-max_shift_v, high=max_shift_v + 1, size=(B,))
    h_shifts = torch.randint(low=-max_shift_h, high=max_shift_h + 1, size=(B,))

    # Compute inverse of maximum stretch factor
    min_stretch_factor = 1 / max_stretch_factor

    # Sample a random stretch factor for each sample in the batch, starting at minimum
    stretch_factors, stretch_factors_ = min_stretch_factor, torch.rand(size=(B,))
    # Split sampled values into piecewise ranges
    neg_perc = 2 * stretch_factors_.clip(max=0.5)
    pos_perc = 2 * (stretch_factors_ - 0.5).relu()
    # Scale stretch factor evenly across effective range
    stretch_factors += neg_perc * (1 - min_stretch_factor)
    stretch_factors += pos_perc * (max_stretch_factor - 1)

    # Apply vertical and horizontal translations, inserting zero at empties
    transformed_features = apply_translation(features, v_shifts, axis=-2, val=0)
    transformed_features = apply_translation(transformed_features, h_shifts, axis=-1, val=0)
    # Apply time distortion, maintaining original dimensionality and padding with zeros
    transformed_features = apply_distortion(transformed_features, stretch_factors)

    # Process transformed features with provided model
    transformation_embeddings = model(transformed_features)[0]

    # Convert logits to activations (implicit pitch salience)
    salience = torch.sigmoid(embeddings).unsqueeze(-3)

    if detach:
        # Treat original activations as fixed targets
        salience = salience.detach()

    # Apply same transformations to activations produced for original features
    transformed_salience = apply_translation(salience, v_shifts, axis=-2, val=0)
    transformed_salience = apply_translation(transformed_salience, h_shifts, axis=-1, val=0)
    transformed_salience = apply_distortion(transformed_salience, stretch_factors)

    # Remove temporarily added channel dimension
    transformed_salience = transformed_salience.squeeze(-3)

    # Compute geometric loss as BCE of embeddings computed from transformed features with respect to transformed activations
    geometric_loss = F.binary_cross_entropy_with_logits(transformation_embeddings, transformed_salience, reduction='none')

    # Sum across frequency bins and average across time and batch
    geometric_loss = geometric_loss.sum(-2).mean(-1).mean(-1)

    return geometric_loss


def compute_supervised_loss(embeddings, ground_truth):
    # Compute supervised loss as BCE of activations with respect to ground-truth
    supervised_loss = F.binary_cross_entropy_with_logits(embeddings, ground_truth, reduction='none')

    # Sum across frequency bins and average across time and batch
    supervised_loss = supervised_loss.sum(-2).mean(-1).mean(-1)

    return supervised_loss


def compute_overtone_loss(activations, bins_per_octave, harmonics=(2, 3, 4, 5), tolerance=1):
    """
    Penalize activations located at overtones of other activations.

    Parameters
    ----------
    activations : Tensor (B x F x T)
      Batch of (implicit) pitch salience activations
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Overtones (multiples of fundamental) to penalize
    tolerance : int
      Number of neighboring bins (each side) considered for the fundamental

    Returns
    ----------
    overtone_loss : Tensor (1)
      Co-activation of fundamentals and their overtones
    """

    # Treat lower activations as fixed so only the overtones are suppressed
    fundamentals = activations.detach()

    if tolerance:
        # Take maximum over neighboring bins to account for rounded offsets
        fundamentals = F.max_pool1d(fundamentals.transpose(-1, -2),
                                    kernel_size=2 * tolerance + 1,
                                    stride=1,
                                    padding=tolerance).transpose(-1, -2)

    # Initialize the loss for each frame
    overtone_loss = 0

    for h in harmonics:
        # Determine the bin offset corresponding to the overtone
        offset = round(bins_per_octave * math.log2(h))

        if offset >= activations.size(-2):
            # Overtone is outside of frequency support
            continue

        # Compute co-activation of each bin with its overtone and sum across frequency bins
        overtone_loss += (fundamentals[..., :-offset, :] * activations[..., offset:, :]).sum(-2)

    # Average loss across time and batch
    overtone_loss = overtone_loss.mean(-1).mean(-1)

    return overtone_loss


def compute_smoothness_loss(activations):
    """
    Penalize differences between the activations of adjacent frames.

    Parameters
    ----------
    activations : Tensor (B x F x T)
      Batch of (implicit) pitch salience activations

    Returns
    ----------
    smoothness_loss : Tensor (1)
      Total variation of activations along time
    """

    # Compute absolute difference between adjacent frames
    smoothness_loss = (activations[..., 1:] - activations[..., :-1]).abs()

    # Sum across frequency bins and average across time and batch
    smoothness_loss = smoothness_loss.sum(-2).mean(-1).mean(-1)

    return smoothness_loss


# Harmonics and stabilizing constant for compute_floor_explain10_loss, copied as-is from
# research/losslab/terms/floor_explain10.py (see research/impl/imp45_b3_eqtilt_a47_floorexplain10.md)
FLOOR_EXPLAIN10_HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
FLOOR_EXPLAIN10_EPS = 1e-4


def _floor_explain10_shift_up(signal, offset):
    # Shift a (B x F x T) tensor up along the frequency axis (dim 1) by offset bins, discarding
    # bins pushed past the top edge (copied from research/losslab/terms/floor_explain10.py:shift_up)
    shifted = torch.zeros_like(signal)
    if offset < signal.shape[1]:
        shifted[:, offset:, :] = signal[:, :signal.shape[1] - offset, :]
    return shifted


def _floor_explain10_local_median(x, half):
    # Median over a centered window of (2 * half + 1) bins along the frequency axis (dim 1),
    # replicating the edge value past the boundary (copied from
    # research/losslab/terms/floor_explain10.py:local_median)
    padded = torch.cat([x[:, :1].expand(-1, half, -1), x, x[:, -1:].expand(-1, half, -1)], dim=1)
    return padded.unfold(1, 2 * half + 1, 1).median(dim=-1).values


def compute_floor_explain10_loss(activations, h1_features, bins_per_octave,
                                 harmonics=FLOOR_EXPLAIN10_HARMONICS, eps=FLOOR_EXPLAIN10_EPS):
    """
    losslab の独自項 floor_explain10 の写し(research/losslab/terms/floor_explain10.py、
    research/impl/imp45_b3_eqtilt_a47_floorexplain10.md)。最初の倍音(h1_features)の、周波数方向
    半オクターブの中央値(床)より上の飛び出し量を振幅 a に変換し、活性(activations)で門をかけた
    音源を 1〜10倍音(1/h の重みで上にずらして加算)で合成した r との一般化 KL ダイバージェンスを
    取る。losslab 側の変更の影響を受けないよう、実行時に import せずそのまま写してある。

    Parameters
    ----------
    activations : Tensor (B x F x T)
      Batch of (implicit) pitch salience activations (sigmoid of logits)
    h1_features : Tensor (B x F x T)
      First-harmonic rescaled-decibel features
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Harmonics (multiples of fundamental) summed into the explanation, weighted by 1/h
    eps : float
      Small constant stabilizing the generalized KL divergence

    Returns
    ----------
    floor_explain10_loss : Tensor (1)
      Generalized KL divergence between the floor-relative amplitude and its harmonic explanation
    """

    # Gate for the harmonic explanation (gradients flow through the activations)
    g = activations.float()

    with torch.no_grad():
        # Floor-relative amplitude derived from the first-harmonic features only
        x = h1_features.float().clamp(0, 1)
        v = (x - _floor_explain10_local_median(x, bins_per_octave // 2)).clamp_min(0)
        amp = 10 ** (4 * v) - 1
        a = amp / amp.amax(dim=1, keepdim=True).clamp_min(1e-6)

    src = g * a

    # Sum of the harmonic explanation (fundamentals below, weighted by 1/h) plus the stabilizer
    r = eps
    for h in harmonics:
        r = r + _floor_explain10_shift_up(src, int(round(bins_per_octave * math.log2(h)))) / h

    # Generalized KL divergence between the floor-relative amplitude and its explanation
    kl = a * torch.log((a + eps) / r) - a + r

    return kl.sum(-2).mean()


# Harmonics and stabilizing constant for compute_floor_noisy_or10_loss, copied as-is from
# research/losslab/terms/floor_noisy_or10.py (see research/impl/imp47_b3_eqtilt_a47_floornoisyor10.md)
FLOOR_NOISY_OR10_HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
FLOOR_NOISY_OR10_EPS = 1e-6


def _floor_noisy_or10_shift_up(signal, offset):
    # Shift a (B x F x T) tensor up along the frequency axis (dim 1) by offset bins, discarding
    # bins pushed past the top edge (copied from research/losslab/terms/floor_noisy_or10.py, inline
    # in loss())
    shifted = torch.zeros_like(signal)
    if offset < signal.shape[1]:
        shifted[:, offset:, :] = signal[:, :signal.shape[1] - offset, :]
    return shifted


def _floor_noisy_or10_local_median(x, half):
    # Median over a centered window of (2 * half + 1) bins along the frequency axis (dim 1),
    # replicating the edge value past the boundary (copied from
    # research/losslab/terms/floor_noisy_or10.py:local_median)
    padded = torch.cat([x[:, :1].expand(-1, half, -1), x, x[:, -1:].expand(-1, half, -1)], dim=1)
    return padded.unfold(1, 2 * half + 1, 1).median(dim=-1).values


def compute_floor_noisy_or10_loss(activations, h1_features, bins_per_octave,
                                   harmonics=FLOOR_NOISY_OR10_HARMONICS, eps=FLOOR_NOISY_OR10_EPS):
    """
    losslab の独自項 floor_noisy_or10 の写し(research/losslab/terms/floor_noisy_or10.py、
    research/impl/imp47_b3_eqtilt_a47_floornoisyor10.md)。最初の倍音(h1_features)の、周波数方向
    半オクターブの中央値(床)より上の飛び出し量をフレームごとの最大値で正規化した有無の尺度 v と、
    活性(activations)の 1〜10倍音(1/h の重みで noisy-OR 合成)から求めた存在確率 r との
    二値交差エントロピーを取る。losslab 側の変更の影響を受けないよう、実行時に import せずそのまま
    写してある。

    Parameters
    ----------
    activations : Tensor (B x F x T)
      Batch of (implicit) pitch salience activations (sigmoid of logits)
    h1_features : Tensor (B x F x T)
      First-harmonic rescaled-decibel features
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Harmonics (multiples of fundamental) combined via noisy-OR, weighted by 1/h
    eps : float
      Small constant stabilizing the noisy-OR probability and the BCE

    Returns
    ----------
    floor_noisy_or10_loss : Tensor (1)
      Binary cross-entropy between the floor-relative presence target and the noisy-OR explanation
    """

    s = activations.float()

    with torch.no_grad():
        # Floor-relative presence target derived from the first-harmonic features only
        x = h1_features.float().clamp(0, 1)
        v = (x - _floor_noisy_or10_local_median(x, bins_per_octave // 2)).clamp_min(0)
        v = v / v.amax(dim=1, keepdim=True).clamp_min(1e-6)

    n_bins = s.shape[1]

    # Probability that none of the harmonics explain the bin (noisy-OR of 1 - s/h), computed only
    # over harmonics whose shift stays within the frequency axis
    miss = torch.ones_like(s)
    for h in harmonics:
        offset = int(round(bins_per_octave * math.log2(h)))
        if offset >= n_bins:
            continue
        miss = miss * (1 - _floor_noisy_or10_shift_up(s, offset) / h)

    r = (1 - miss).clamp(eps, 1 - eps)

    # Binary cross-entropy between the floor-relative presence target and the noisy-OR explanation
    bce = -(v * torch.log(r) + (1 - v) * torch.log(1 - r))

    return bce.sum(-2).mean()


# Harmonics, focal exponent and stabilizing constant for compute_floor_noisy_or10_focal_loss,
# copied as-is from research/losslab/terms/floor_noisy_or10_focal.py (see
# research/impl/imp50_own_floornoisyor10focal.md)
FLOOR_NOISY_OR10_FOCAL_HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
FLOOR_NOISY_OR10_FOCAL_GAMMA = 2.0
FLOOR_NOISY_OR10_FOCAL_EPS = 1e-6


def _floor_noisy_or10_focal_shift_up(signal, offset):
    # Shift a (B x F x T) tensor up along the frequency axis (dim 1) by offset bins, discarding
    # bins pushed past the top edge (copied from research/losslab/terms/floor_noisy_or10_focal.py,
    # inline in loss())
    shifted = torch.zeros_like(signal)
    if offset < signal.shape[1]:
        shifted[:, offset:, :] = signal[:, :signal.shape[1] - offset, :]
    return shifted


def _floor_noisy_or10_focal_local_median(x, half):
    # Median over a centered window of (2 * half + 1) bins along the frequency axis (dim 1),
    # replicating the edge value past the boundary (copied from
    # research/losslab/terms/floor_noisy_or10_focal.py:local_median)
    padded = torch.cat([x[:, :1].expand(-1, half, -1), x, x[:, -1:].expand(-1, half, -1)], dim=1)
    return padded.unfold(1, 2 * half + 1, 1).median(dim=-1).values


def compute_floor_noisy_or10_focal_loss(activations, h1_features, bins_per_octave,
                                         harmonics=FLOOR_NOISY_OR10_FOCAL_HARMONICS,
                                         gamma=FLOOR_NOISY_OR10_FOCAL_GAMMA,
                                         eps=FLOOR_NOISY_OR10_FOCAL_EPS):
    """
    losslab の独自項 floor_noisy_or10_focal の写し(research/losslab/terms/floor_noisy_or10_focal.py、
    research/impl/imp50_own_floornoisyor10focal.md)。floor_noisy_or10 と同じ有無の尺度 v(最初の倍音
    h1_features の、周波数方向半オクターブの中央値(床)より上の飛び出し量をフレームごとの最大値で
    正規化したもの)と、活性(activations)の 1〜10倍音(1/h の重みで noisy-OR 合成)から求めた存在確率
    r との交差エントロピーを、重み w = |v - r|^gamma(勾配なし)で focal 化して取る。losslab 側の
    変更の影響を受けないよう、実行時に import せずそのまま写してある。

    Parameters
    ----------
    activations : Tensor (B x F x T)
      Batch of (implicit) pitch salience activations (sigmoid of logits)
    h1_features : Tensor (B x F x T)
      First-harmonic rescaled-decibel features
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Harmonics (multiples of fundamental) combined via noisy-OR, weighted by 1/h
    gamma : float
      Focal exponent applied to the (detached) absolute explanation error
    eps : float
      Small constant stabilizing the noisy-OR probability and the BCE

    Returns
    ----------
    floor_noisy_or10_focal_loss : Tensor (1)
      Focal-weighted binary cross-entropy between the floor-relative presence target and the
      noisy-OR explanation
    """

    s = activations.float()

    with torch.no_grad():
        # Floor-relative presence target derived from the first-harmonic features only
        x = h1_features.float().clamp(0, 1)
        v = (x - _floor_noisy_or10_focal_local_median(x, bins_per_octave // 2)).clamp_min(0)
        v = v / v.amax(dim=1, keepdim=True).clamp_min(1e-6)

    n_bins = s.shape[1]

    # Probability that none of the harmonics explain the bin (noisy-OR of 1 - s/h), computed only
    # over harmonics whose shift stays within the frequency axis
    miss = torch.ones_like(s)
    for h in harmonics:
        offset = int(round(bins_per_octave * math.log2(h)))
        if offset >= n_bins:
            continue
        miss = miss * (1 - _floor_noisy_or10_focal_shift_up(s, offset) / h)

    r = (1 - miss).clamp(eps, 1 - eps)

    # Focal weight from the (detached) absolute explanation error
    w = (v - r).abs().detach().pow(gamma)

    # Focal-weighted binary cross-entropy between the floor-relative presence target and the
    # noisy-OR explanation
    bce = -(v * torch.log(r) + (1 - v) * torch.log(1 - r))

    return (w * bce).sum(-2).mean()


# Harmonics and stabilizing constant for compute_hpss_explain10_loss, copied as-is from
# research/losslab/terms/hpss_explain10.py (see research/impl/imp49_b3_eqtilt_a47_hpssexplain10.md)
HPSS_EXPLAIN10_HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
HPSS_EXPLAIN10_EPS = 1e-4
HPSS_EXPLAIN10_HALF_T = 8  # harmonic estimate: time-direction median half-width (17 frames)
HPSS_EXPLAIN10_HALF_F = 8  # percussive estimate: frequency-direction median half-width (17 bins)


def _hpss_explain10_shift_up(signal, offset):
    # Shift a (B x F x T) tensor up along the frequency axis (dim 1) by offset bins, discarding
    # bins pushed past the top edge (copied from research/losslab/terms/hpss_explain10.py:shift_up)
    shifted = torch.zeros_like(signal)
    if offset < signal.shape[1]:
        shifted[:, offset:, :] = signal[:, :signal.shape[1] - offset, :]
    return shifted


def _hpss_explain10_median_along(x, dim, half):
    # Median over a centered window of (2 * half + 1) along the given axis, replicating the edge
    # value past the boundary, shrinking half to (n - 1) if the axis is too short (copied from
    # research/losslab/terms/hpss_explain10.py:median_along)
    n = x.shape[dim]
    half = min(half, max(n - 1, 0))
    if half == 0:
        return x
    expand_shape = [half if i == dim else -1 for i in range(x.dim())]
    first = x.narrow(dim, 0, 1).expand(*expand_shape)
    last = x.narrow(dim, n - 1, 1).expand(*expand_shape)
    padded = torch.cat([first, x, last], dim=dim)
    return padded.unfold(dim, 2 * half + 1, 1).median(dim=-1).values


def compute_hpss_explain10_loss(activations, h1_features, bins_per_octave,
                                 harmonics=HPSS_EXPLAIN10_HARMONICS, eps=HPSS_EXPLAIN10_EPS,
                                 half_t=HPSS_EXPLAIN10_HALF_T, half_f=HPSS_EXPLAIN10_HALF_F):
    """
    losslab の独自項 hpss_explain10 の写し(research/losslab/terms/hpss_explain10.py、
    research/impl/imp49_b3_eqtilt_a47_hpssexplain10.md)。floor_explain10 と同じ「床より上の飛び出し
    量を 1〜10倍音の合成で一般化 KL で説明する」考え方に、中央値フィルタによる調波・打撃分離
    (HPSS、Fitzgerald 2010)の柔らかいマスクを掛け合わせ、説明の対象を調波の側だけに絞る。最初の
    倍音(h1_features)について、時間方向の長い中央値窓(半幅 half_t)を調波成分、周波数方向の中央値窓
    (半幅 half_f)を打撃成分の推定とし、それぞれの二乗の比をマスク m として床より上の振幅に掛ける。
    losslab 側の変更の影響を受けないよう、実行時に import せずそのまま写してある。

    Parameters
    ----------
    activations : Tensor (B x F x T)
      Batch of (implicit) pitch salience activations (sigmoid of logits)
    h1_features : Tensor (B x F x T)
      First-harmonic rescaled-decibel features
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Harmonics (multiples of fundamental) summed into the explanation, weighted by 1/h
    eps : float
      Small constant stabilizing the generalized KL divergence
    half_t : int
      Half-width (in frames) of the time-direction median filter used for the harmonic estimate
    half_f : int
      Half-width (in bins) of the frequency-direction median filter used for the percussive estimate

    Returns
    ----------
    hpss_explain10_loss : Tensor (1)
      Generalized KL divergence between the HPSS-masked floor-relative amplitude and its harmonic
      explanation
    """

    # Gate for the harmonic explanation (gradients flow through the activations)
    g = activations.float()

    with torch.no_grad():
        # Floor-relative amplitude derived from the first-harmonic features only
        x = h1_features.float().clamp(0, 1)
        lin = 10 ** (4 * x) - 1
        # Time-direction median (long window) estimates the harmonic (steady-pitch) component
        harm = _hpss_explain10_median_along(lin, 2, half_t)
        # Frequency-direction median estimates the percussive (broadband) component
        perc = _hpss_explain10_median_along(lin, 1, half_f)
        m = harm ** 2 / (harm ** 2 + perc ** 2).clamp_min(1e-12)
        v = (x - _hpss_explain10_median_along(x, 1, bins_per_octave // 2)).clamp_min(0)
        amp = (10 ** (4 * v) - 1) * m
        a = amp / amp.amax(dim=1, keepdim=True).clamp_min(1e-6)

    src = g * a

    # Sum of the harmonic explanation (fundamentals below, weighted by 1/h) plus the stabilizer
    r = eps
    for h in harmonics:
        r = r + _hpss_explain10_shift_up(src, int(round(bins_per_octave * math.log2(h)))) / h

    # Generalized KL divergence between the HPSS-masked floor-relative amplitude and its explanation
    kl = a * torch.log((a + eps) / r) - a + r

    return kl.sum(-2).mean()


# Harmonics, minimum second-source gain and stabilizing constant for compute_mix_noisy_or10_loss,
# copied as-is from research/losslab/terms/mix_noisy_or10.py (see
# research/impl/imp52_own_mixnoisyor10.md)
MIX_NOISY_OR10_HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
MIX_NOISY_OR10_MIN_GAIN = 0.25  # second source's amplitude ratio lower bound (-12 dB)
MIX_NOISY_OR10_EPS = 1e-6


def _mix_noisy_or10_shift_up(signal, offset):
    # Shift a (B x F x T) tensor up along the frequency axis (dim 1) by offset bins, discarding
    # bins pushed past the top edge (copied from research/losslab/terms/mix_noisy_or10.py, inline
    # in loss())
    shifted = torch.zeros_like(signal)
    if offset < signal.shape[1]:
        shifted[:, offset:, :] = signal[:, :signal.shape[1] - offset, :]
    return shifted


def _mix_noisy_or10_local_median(x, half):
    # Median over a centered window of (2 * half + 1) bins along the frequency axis (dim 1),
    # replicating the edge value past the boundary (copied from
    # research/losslab/terms/mix_noisy_or10.py:local_median)
    padded = torch.cat([x[:, :1].expand(-1, half, -1), x, x[:, -1:].expand(-1, half, -1)], dim=1)
    return padded.unfold(1, 2 * half + 1, 1).median(dim=-1).values


def compute_mix_noisy_or10_loss(model, audio, bins_per_octave, harmonics=MIX_NOISY_OR10_HARMONICS,
                                 min_gain=MIX_NOISY_OR10_MIN_GAIN, eps=MIX_NOISY_OR10_EPS, generator=None):
    """
    losslab の独自項 mix_noisy_or10 の写し(research/losslab/terms/mix_noisy_or10.py、
    research/impl/imp52_own_mixnoisyor10.md)。バッチ内の2つの音を足して作った多重音(roll で
    ずらしたもう1つの音を 0.25〜1 倍の振幅で足し、元の音の最大振幅に揃える)を模型に通し、最初の
    倍音(多重音自身の db_1)の、周波数方向半オクターブの中央値(床)より上の飛び出し量をフレームごと
    の最大値で正規化した有無の尺度 v と、多重音の出力の 1〜10倍音(1/h の重みで noisy-OR 合成)から
    求めた存在確率 r との二値交差エントロピーを取る。元の(混ぜる前の)音の出力は目標に使わない。
    losslab 側の変更の影響を受けないよう、実行時に import せずそのまま写してある。

    Parameters
    ----------
    model : SS_MPE
      Model used to extract features for, and process, the mixture
    audio : Tensor (B x 1 x N)
      Batch of input raw audio to be mixed in pairs (rolled by one position along the batch axis)
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Harmonics (multiples of fundamental) combined via noisy-OR, weighted by 1/h
    min_gain : float
      Minimum amplitude ratio (relative to the primary source) of the second source added to
      each mixture; the ratio is sampled uniformly up to 1
    eps : float
      Small constant stabilizing the noisy-OR probability and the BCE
    generator : torch.Generator or None
      Optional CPU random number generator for the mixture gain (used to obtain a fixed-seed,
      checkpoint-independent mixture during validation; None samples with the ambient RNG on
      audio's device, as during training)

    Returns
    ----------
    mix_noisy_or10_loss : Tensor (1)
      Binary cross-entropy between the floor-relative presence target of the mixture and the
      noisy-OR explanation of the mixture's activations, or a zero-valued tensor if the batch has
      fewer than 2 entries to mix
    """

    if audio.shape[0] < 2:
        return torch.zeros((), device=audio.device, dtype=torch.float32)

    with torch.no_grad():
        a = audio.float()

        if generator is not None:
            # Draw the gain on CPU with the fixed-seed generator, then move it to audio's device
            g = (min_gain + (1 - min_gain) * torch.rand(a.shape[0], 1, 1, generator=generator)).to(a.device)
        else:
            g = min_gain + (1 - min_gain) * torch.rand(a.shape[0], 1, 1, device=a.device)

        # Combine each entry with another (rolled) entry of the batch, then rescale the mixture to
        # match the original entry's peak amplitude
        mix = a + g * torch.roll(a, 1, dims=0)
        mix = mix / mix.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) * a.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)

        # Floor-relative presence target derived from the mixture's first-harmonic features only
        mix_features = model.get_all_features(mix)
        x = mix_features['db_1'].float().clamp(0, 1)
        v = (x - _mix_noisy_or10_local_median(x, bins_per_octave // 2)).clamp_min(0)
        v = v / v.amax(dim=1, keepdim=True).clamp_min(1e-6)

    # Activations produced for the mixture (gradients flow through the model via the mixture's db features)
    s = torch.sigmoid(model(mix_features['db'])[0]).float()

    n_bins = s.shape[1]

    # Probability that none of the harmonics explain the bin (noisy-OR of 1 - s/h), computed only
    # over harmonics whose shift stays within the frequency axis
    miss = torch.ones_like(s)
    for h in harmonics:
        offset = int(round(bins_per_octave * math.log2(h)))
        if offset >= n_bins:
            continue
        miss = miss * (1 - _mix_noisy_or10_shift_up(s, offset) / h)

    r = (1 - miss).clamp(eps, 1 - eps)

    # Binary cross-entropy between the floor-relative presence target and the noisy-OR explanation
    bce = -(v * torch.log(r) + (1 - v) * torch.log(1 - r))

    return bce.sum(-2).mean()


# Harmonics, second/third-source gain bounds, third-source probability and stabilizing constant
# for compute_mix3_noisy_or10_loss, copied as-is from research/losslab/terms/mix3_noisy_or10.py
# (see research/impl/imp53_own_mix3noisyor10.md)
MIX3_NOISY_OR10_HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
MIX3_NOISY_OR10_MIN_GAIN = 0.25  # second/third source's amplitude ratio lower bound (-12 dB)
MIX3_NOISY_OR10_P_THIRD = 0.5  # probability of adding a third source (if the batch allows it)
MIX3_NOISY_OR10_EPS = 1e-6


def _mix3_noisy_or10_shift_up(signal, offset):
    # Shift a (B x F x T) tensor up along the frequency axis (dim 1) by offset bins, discarding
    # bins pushed past the top edge (copied from research/losslab/terms/mix3_noisy_or10.py, inline
    # in loss())
    shifted = torch.zeros_like(signal)
    if offset < signal.shape[1]:
        shifted[:, offset:, :] = signal[:, :signal.shape[1] - offset, :]
    return shifted


def _mix3_noisy_or10_local_median(x, half):
    # Median over a centered window of (2 * half + 1) bins along the frequency axis (dim 1),
    # replicating the edge value past the boundary (copied from
    # research/losslab/terms/mix3_noisy_or10.py:local_median)
    padded = torch.cat([x[:, :1].expand(-1, half, -1), x, x[:, -1:].expand(-1, half, -1)], dim=1)
    return padded.unfold(1, 2 * half + 1, 1).median(dim=-1).values


def compute_mix3_noisy_or10_loss(model, audio, bins_per_octave, harmonics=MIX3_NOISY_OR10_HARMONICS,
                                  min_gain=MIX3_NOISY_OR10_MIN_GAIN, p_third=MIX3_NOISY_OR10_P_THIRD,
                                  eps=MIX3_NOISY_OR10_EPS, generator=None):
    """
    losslab の独自項 mix3_noisy_or10 の写し(research/losslab/terms/mix3_noisy_or10.py、
    research/impl/imp53_own_mix3noisyor10.md)。compute_mix_noisy_or10_loss の多重音を、バッチ内の
    2〜3 個の音の和に広げたもの(3つ目は確率 p_third で、バッチが3未満のときは常に加えない)。それ
    以外(床より上の目標・1〜10倍音の noisy-OR による説明・BCE)は compute_mix_noisy_or10_loss と同じ。
    元の(混ぜる前の)音の出力は目標に使わない。losslab 側の変更の影響を受けないよう、実行時に import
    せずそのまま写してある。

    Parameters
    ----------
    model : SS_MPE
      Model used to extract features for, and process, the mixture
    audio : Tensor (B x 1 x N)
      Batch of input raw audio to be mixed in groups of 2 or 3 (rolled by one and two positions
      along the batch axis)
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Harmonics (multiples of fundamental) combined via noisy-OR, weighted by 1/h
    min_gain : float
      Minimum amplitude ratio (relative to the primary source) of each added source; the ratio is
      sampled uniformly up to 1, independently for the second and third source
    p_third : float
      Probability of adding a third source to the mixture (only possible if the batch has at
      least 3 entries; otherwise no third source is added)
    eps : float
      Small constant stabilizing the noisy-OR probability and the BCE
    generator : torch.Generator or None
      Optional CPU random number generator for the mixture gains and the third-source coin flip
      (used to obtain a fixed-seed, checkpoint-independent mixture during validation; None samples
      with the ambient RNG on audio's device, as during training)

    Returns
    ----------
    mix3_noisy_or10_loss : Tensor (1)
      Binary cross-entropy between the floor-relative presence target of the mixture and the
      noisy-OR explanation of the mixture's activations, or a zero-valued tensor if the batch has
      fewer than 2 entries to mix
    """

    b = audio.shape[0]

    if b < 2:
        return torch.zeros((), device=audio.device, dtype=torch.float32)

    with torch.no_grad():
        a = audio.float()

        if generator is not None:
            # Draw the gains and third-source coin flip on CPU with the fixed-seed generator, then
            # move them to audio's device
            g2 = (min_gain + (1 - min_gain) * torch.rand(b, 1, 1, generator=generator)).to(a.device)
            g3 = (min_gain + (1 - min_gain) * torch.rand(b, 1, 1, generator=generator)).to(a.device)
            on3 = ((torch.rand(b, 1, 1, generator=generator) < p_third).float() if b >= 3
                   else torch.zeros(b, 1, 1)).to(a.device)
        else:
            g2 = min_gain + (1 - min_gain) * torch.rand(b, 1, 1, device=a.device)
            g3 = min_gain + (1 - min_gain) * torch.rand(b, 1, 1, device=a.device)
            on3 = (torch.rand(b, 1, 1, device=a.device) < p_third).float() if b >= 3 \
                else torch.zeros(b, 1, 1, device=a.device)

        # Combine each entry with one (always) and a second (with probability p_third, if the
        # batch allows it) other entry of the batch, then rescale the mixture to match the
        # original entry's peak amplitude
        mix = a + g2 * torch.roll(a, 1, dims=0) + on3 * g3 * torch.roll(a, 2, dims=0)
        mix = mix / mix.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) * a.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)

        # Floor-relative presence target derived from the mixture's first-harmonic features only
        mix_features = model.get_all_features(mix)
        x = mix_features['db_1'].float().clamp(0, 1)
        v = (x - _mix3_noisy_or10_local_median(x, bins_per_octave // 2)).clamp_min(0)
        v = v / v.amax(dim=1, keepdim=True).clamp_min(1e-6)

    # Activations produced for the mixture (gradients flow through the model via the mixture's db features)
    s = torch.sigmoid(model(mix_features['db'])[0]).float()

    n_bins = s.shape[1]

    # Probability that none of the harmonics explain the bin (noisy-OR of 1 - s/h), computed only
    # over harmonics whose shift stays within the frequency axis
    miss = torch.ones_like(s)
    for h in harmonics:
        offset = int(round(bins_per_octave * math.log2(h)))
        if offset >= n_bins:
            continue
        miss = miss * (1 - _mix3_noisy_or10_shift_up(s, offset) / h)

    r = (1 - miss).clamp(eps, 1 - eps)

    # Binary cross-entropy between the floor-relative presence target and the noisy-OR explanation
    bce = -(v * torch.log(r) + (1 - v) * torch.log(1 - r))

    return bce.sum(-2).mean()


# Harmonics, minimum second-source gain and stabilizing constant for
# compute_mix_noisy_or_skip2_loss, copied as-is from research/losslab/terms/mix_noisy_or_skip2.py
# (see research/impl/imp54_own_mixnoisyorskip2.md)
MIX_NOISY_OR_SKIP2_HARMONICS = (1, 3, 4, 5, 6, 7, 8, 9, 10)
MIX_NOISY_OR_SKIP2_MIN_GAIN = 0.25  # second source's amplitude ratio lower bound (-12 dB)
MIX_NOISY_OR_SKIP2_EPS = 1e-6


def _mix_noisy_or_skip2_shift_up(signal, offset):
    # Shift a (B x F x T) tensor up along the frequency axis (dim 1) by offset bins, discarding
    # bins pushed past the top edge (copied from research/losslab/terms/mix_noisy_or_skip2.py,
    # inline in loss())
    shifted = torch.zeros_like(signal)
    if offset < signal.shape[1]:
        shifted[:, offset:, :] = signal[:, :signal.shape[1] - offset, :]
    return shifted


def _mix_noisy_or_skip2_local_median(x, half):
    # Median over a centered window of (2 * half + 1) bins along the frequency axis (dim 1),
    # replicating the edge value past the boundary (copied from
    # research/losslab/terms/mix_noisy_or_skip2.py:local_median)
    padded = torch.cat([x[:, :1].expand(-1, half, -1), x, x[:, -1:].expand(-1, half, -1)], dim=1)
    return padded.unfold(1, 2 * half + 1, 1).median(dim=-1).values


def compute_mix_noisy_or_skip2_loss(model, audio, bins_per_octave, harmonics=MIX_NOISY_OR_SKIP2_HARMONICS,
                                     min_gain=MIX_NOISY_OR_SKIP2_MIN_GAIN, eps=MIX_NOISY_OR_SKIP2_EPS,
                                     generator=None):
    """
    losslab の独自項 mix_noisy_or_skip2 の写し(research/losslab/terms/mix_noisy_or_skip2.py、
    research/impl/imp54_own_mixnoisyorskip2.md)。compute_mix_noisy_or10_loss から2倍音を説明に
    使わないようにしたもの(harmonics のデフォルトが (1, 3, 4, ..., 10) になるだけで、それ以外
    (多重音の作り方・床より上の目標・noisy-OR による説明・BCE)は同じ)。元の(混ぜる前の)音の出力は
    目標に使わない。losslab 側の変更の影響を受けないよう、実行時に import せずそのまま写してある。

    Parameters
    ----------
    model : SS_MPE
      Model used to extract features for, and process, the mixture
    audio : Tensor (B x 1 x N)
      Batch of input raw audio to be mixed in pairs (rolled by one position along the batch axis)
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Harmonics (multiples of fundamental) combined via noisy-OR, weighted by 1/h (2 excluded by
      default)
    min_gain : float
      Minimum amplitude ratio (relative to the primary source) of the second source added to
      each mixture; the ratio is sampled uniformly up to 1
    eps : float
      Small constant stabilizing the noisy-OR probability and the BCE
    generator : torch.Generator or None
      Optional CPU random number generator for the mixture gain (used to obtain a fixed-seed,
      checkpoint-independent mixture during validation; None samples with the ambient RNG on
      audio's device, as during training)

    Returns
    ----------
    mix_noisy_or_skip2_loss : Tensor (1)
      Binary cross-entropy between the floor-relative presence target of the mixture and the
      noisy-OR explanation of the mixture's activations, or a zero-valued tensor if the batch has
      fewer than 2 entries to mix
    """

    if audio.shape[0] < 2:
        return torch.zeros((), device=audio.device, dtype=torch.float32)

    with torch.no_grad():
        a = audio.float()

        if generator is not None:
            # Draw the gain on CPU with the fixed-seed generator, then move it to audio's device
            g = (min_gain + (1 - min_gain) * torch.rand(a.shape[0], 1, 1, generator=generator)).to(a.device)
        else:
            g = min_gain + (1 - min_gain) * torch.rand(a.shape[0], 1, 1, device=a.device)

        # Combine each entry with another (rolled) entry of the batch, then rescale the mixture to
        # match the original entry's peak amplitude
        mix = a + g * torch.roll(a, 1, dims=0)
        mix = mix / mix.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) * a.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)

        # Floor-relative presence target derived from the mixture's first-harmonic features only
        mix_features = model.get_all_features(mix)
        x = mix_features['db_1'].float().clamp(0, 1)
        v = (x - _mix_noisy_or_skip2_local_median(x, bins_per_octave // 2)).clamp_min(0)
        v = v / v.amax(dim=1, keepdim=True).clamp_min(1e-6)

    # Activations produced for the mixture (gradients flow through the model via the mixture's db features)
    s = torch.sigmoid(model(mix_features['db'])[0]).float()

    n_bins = s.shape[1]

    # Probability that none of the harmonics explain the bin (noisy-OR of 1 - s/h), computed only
    # over harmonics whose shift stays within the frequency axis
    miss = torch.ones_like(s)
    for h in harmonics:
        offset = int(round(bins_per_octave * math.log2(h)))
        if offset >= n_bins:
            continue
        miss = miss * (1 - _mix_noisy_or_skip2_shift_up(s, offset) / h)

    r = (1 - miss).clamp(eps, 1 - eps)

    # Binary cross-entropy between the floor-relative presence target and the noisy-OR explanation
    bce = -(v * torch.log(r) + (1 - v) * torch.log(1 - r))

    return bce.sum(-2).mean()


# Harmonics, minimum partner gain, octave-partner probability and stabilizing constant for
# compute_mix_octave_noisy_or10_loss, copied as-is from
# research/losslab/terms/mix_octave_noisy_or10.py (see research/impl/imp55_own_mixoctavenoisyor10.md)
MIX_OCTAVE_NOISY_OR10_HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
MIX_OCTAVE_NOISY_OR10_MIN_GAIN = 0.25  # partner's amplitude ratio lower bound (-12 dB)
MIX_OCTAVE_NOISY_OR10_P_OCTAVE = 0.5  # probability that the partner is the track itself one octave up
MIX_OCTAVE_NOISY_OR10_EPS = 1e-6


def _mix_octave_noisy_or10_shift_up(signal, offset):
    # Shift a (B x F x T) tensor up along the frequency axis (dim 1) by offset bins, discarding
    # bins pushed past the top edge (copied from research/losslab/terms/mix_octave_noisy_or10.py,
    # inline in loss())
    shifted = torch.zeros_like(signal)
    if offset < signal.shape[1]:
        shifted[:, offset:, :] = signal[:, :signal.shape[1] - offset, :]
    return shifted


def _mix_octave_noisy_or10_local_median(x, half):
    # Median over a centered window of (2 * half + 1) bins along the frequency axis (dim 1),
    # replicating the edge value past the boundary (copied from
    # research/losslab/terms/mix_octave_noisy_or10.py:local_median)
    padded = torch.cat([x[:, :1].expand(-1, half, -1), x, x[:, -1:].expand(-1, half, -1)], dim=1)
    return padded.unfold(1, 2 * half + 1, 1).median(dim=-1).values


def _mix_octave_noisy_or10_octave_up(a):
    # The audio one octave up (2x speed): average adjacent sample pairs (low-pass), decimate by 2,
    # then repeat twice to restore the length (copied from
    # research/losslab/terms/mix_octave_noisy_or10.py:octave_up)
    n = a.shape[-1]
    m = n // 2 * 2
    up = 0.5 * (a[..., 0:m:2] + a[..., 1:m:2])
    return torch.cat([up, up, up[..., :1]], dim=-1)[..., :n]


def compute_mix_octave_noisy_or10_loss(model, audio, bins_per_octave, harmonics=MIX_OCTAVE_NOISY_OR10_HARMONICS,
                                       min_gain=MIX_OCTAVE_NOISY_OR10_MIN_GAIN, p_octave=MIX_OCTAVE_NOISY_OR10_P_OCTAVE,
                                       eps=MIX_OCTAVE_NOISY_OR10_EPS, generator=None):
    """
    losslab の独自項 mix_octave_noisy_or10 の写し(research/losslab/terms/mix_octave_noisy_or10.py、
    research/impl/imp55_own_mixoctavenoisyor10.md)。compute_mix_noisy_or10_loss の多重音の相手を、
    確率 p_octave で「同じ音を1オクターブ上(2倍速)にしたもの」に置き換えたもの(それ以外は
    バッチ内で roll した別の音。バッチが1のときは常にオクターブ上)。それ以外(床より上の目標・
    1〜10倍音の noisy-OR による説明・BCE)は compute_mix_noisy_or10_loss と同じ。元の(混ぜる前の)
    音の出力は目標に使わない。losslab 側の変更の影響を受けないよう、実行時に import せずそのまま
    写してある。

    Parameters
    ----------
    model : SS_MPE
      Model used to extract features for, and process, the mixture
    audio : Tensor (B x 1 x N)
      Batch of input raw audio to be mixed with either another entry (rolled by one position along
      the batch axis) or itself one octave up
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Harmonics (multiples of fundamental) combined via noisy-OR, weighted by 1/h
    min_gain : float
      Minimum amplitude ratio (relative to the primary source) of the partner added to each
      mixture; the ratio is sampled uniformly up to 1
    p_octave : float
      Probability of using the entry itself one octave up as the partner (always, if the batch has
      fewer than 2 entries)
    eps : float
      Small constant stabilizing the noisy-OR probability and the BCE
    generator : torch.Generator or None
      Optional CPU random number generator for the mixture gain and the octave coin flip (used to
      obtain a fixed-seed, checkpoint-independent mixture during validation; None samples with the
      ambient RNG on audio's device, as during training)

    Returns
    ----------
    mix_octave_noisy_or10_loss : Tensor (1)
      Binary cross-entropy between the floor-relative presence target of the mixture and the
      noisy-OR explanation of the mixture's activations
    """

    with torch.no_grad():
        a = audio.float()
        b = a.shape[0]

        if generator is not None:
            # Draw the gain and octave coin flip on CPU with the fixed-seed generator, then move
            # them to audio's device
            g = (min_gain + (1 - min_gain) * torch.rand(b, 1, 1, generator=generator)).to(a.device)
            on = ((torch.rand(b, 1, 1, generator=generator) < p_octave).float() if b >= 2
                  else torch.ones(b, 1, 1)).to(a.device)
        else:
            g = min_gain + (1 - min_gain) * torch.rand(b, 1, 1, device=a.device)
            on = (torch.rand(b, 1, 1, device=a.device) < p_octave).float() if b >= 2 \
                else torch.ones(b, 1, 1, device=a.device)

        # Combine each entry with a partner (itself one octave up, or another rolled entry of the
        # batch), then rescale the mixture to match the original entry's peak amplitude
        partner = on * _mix_octave_noisy_or10_octave_up(a) + (1 - on) * torch.roll(a, 1, dims=0)
        mix = a + g * partner
        mix = mix / mix.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) * a.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)

        # Floor-relative presence target derived from the mixture's first-harmonic features only
        mix_features = model.get_all_features(mix)
        x = mix_features['db_1'].float().clamp(0, 1)
        v = (x - _mix_octave_noisy_or10_local_median(x, bins_per_octave // 2)).clamp_min(0)
        v = v / v.amax(dim=1, keepdim=True).clamp_min(1e-6)

    # Activations produced for the mixture (gradients flow through the model via the mixture's db features)
    s = torch.sigmoid(model(mix_features['db'])[0]).float()

    n_bins = s.shape[1]

    # Probability that none of the harmonics explain the bin (noisy-OR of 1 - s/h), computed only
    # over harmonics whose shift stays within the frequency axis
    miss = torch.ones_like(s)
    for h in harmonics:
        offset = int(round(bins_per_octave * math.log2(h)))
        if offset >= n_bins:
            continue
        miss = miss * (1 - _mix_octave_noisy_or10_shift_up(s, offset) / h)

    r = (1 - miss).clamp(eps, 1 - eps)

    # Binary cross-entropy between the floor-relative presence target and the noisy-OR explanation
    bce = -(v * torch.log(r) + (1 - v) * torch.log(1 - r))

    return bce.sum(-2).mean()


# Harmonics and stabilizing constant for compute_hpss_noisy_or10_loss, copied as-is from
# research/losslab/terms/hpss_noisy_or10.py (see research/impl/imp51_own_hpssnoisyor10.md)
HPSS_NOISY_OR10_HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
HPSS_NOISY_OR10_EPS = 1e-6
HPSS_NOISY_OR10_HALF_T = 8  # harmonic estimate: time-direction median half-width (17 frames)
HPSS_NOISY_OR10_HALF_F = 8  # percussive estimate: frequency-direction median half-width (17 bins)


def _hpss_noisy_or10_shift_up(signal, offset):
    # Shift a (B x F x T) tensor up along the frequency axis (dim 1) by offset bins, discarding
    # bins pushed past the top edge (copied from research/losslab/terms/hpss_noisy_or10.py, inline
    # in loss())
    shifted = torch.zeros_like(signal)
    if offset < signal.shape[1]:
        shifted[:, offset:, :] = signal[:, :signal.shape[1] - offset, :]
    return shifted


def _hpss_noisy_or10_median_along(x, dim, half):
    # Median over a centered window of (2 * half + 1) along the given axis, replicating the edge
    # value past the boundary, shrinking half to (n - 1) if the axis is too short (copied from
    # research/losslab/terms/hpss_noisy_or10.py:median_along)
    n = x.shape[dim]
    half = min(half, max(n - 1, 0))
    if half == 0:
        return x
    expand_shape = [half if i == dim else -1 for i in range(x.dim())]
    first = x.narrow(dim, 0, 1).expand(*expand_shape)
    last = x.narrow(dim, n - 1, 1).expand(*expand_shape)
    padded = torch.cat([first, x, last], dim=dim)
    return padded.unfold(dim, 2 * half + 1, 1).median(dim=-1).values


def compute_hpss_noisy_or10_loss(activations, h1_features, bins_per_octave,
                                  harmonics=HPSS_NOISY_OR10_HARMONICS, eps=HPSS_NOISY_OR10_EPS,
                                  half_t=HPSS_NOISY_OR10_HALF_T, half_f=HPSS_NOISY_OR10_HALF_F):
    """
    losslab の独自項 hpss_noisy_or10 の写し(research/losslab/terms/hpss_noisy_or10.py、
    research/impl/imp51_own_hpssnoisyor10.md)。floor_noisy_or10 と同じ「床より上の飛び出し量を
    1〜10倍音の noisy-OR 合成で二値交差エントロピーにより説明する」考え方に、hpss_explain10 と同じ
    中央値フィルタによる調波・打撃分離(HPSS、Fitzgerald 2010)の柔らかいマスクを掛け合わせ、目標の
    対象を調波の側だけに絞る。最初の倍音(h1_features)について、時間方向の長い中央値窓(半幅 half_t)
    を調波成分、周波数方向の中央値窓(半幅 half_f)を打撃成分の推定とし、それぞれの二乗の比をマスク m
    として床より上の振幅に掛けたものをフレームごとの最大値で正規化し、有無の目標 v とする。losslab
    側の変更の影響を受けないよう、実行時に import せずそのまま写してある。

    Parameters
    ----------
    activations : Tensor (B x F x T)
      Batch of (implicit) pitch salience activations (sigmoid of logits)
    h1_features : Tensor (B x F x T)
      First-harmonic rescaled-decibel features
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Harmonics (multiples of fundamental) combined via noisy-OR, weighted by 1/h
    eps : float
      Small constant stabilizing the noisy-OR probability and the BCE
    half_t : int
      Half-width (in frames) of the time-direction median filter used for the harmonic estimate
    half_f : int
      Half-width (in bins) of the frequency-direction median filter used for the percussive estimate

    Returns
    ----------
    hpss_noisy_or10_loss : Tensor (1)
      Binary cross-entropy between the HPSS-masked floor-relative presence target and the
      noisy-OR explanation
    """

    s = activations.float()

    with torch.no_grad():
        # Floor-relative presence target derived from the first-harmonic features only, masked by
        # the HPSS harmonic/percussive ratio
        x = h1_features.float().clamp(0, 1)
        lin = 10 ** (4 * x) - 1
        # Time-direction median (long window) estimates the harmonic (steady-pitch) component
        harm = _hpss_noisy_or10_median_along(lin, 2, half_t)
        # Frequency-direction median estimates the percussive (broadband) component
        perc = _hpss_noisy_or10_median_along(lin, 1, half_f)
        m = harm ** 2 / (harm ** 2 + perc ** 2).clamp_min(1e-12)
        v = (x - _hpss_noisy_or10_median_along(x, 1, bins_per_octave // 2)).clamp_min(0) * m
        v = v / v.amax(dim=1, keepdim=True).clamp_min(1e-6)

    n_bins = s.shape[1]

    # Probability that none of the harmonics explain the bin (noisy-OR of 1 - s/h), computed only
    # over harmonics whose shift stays within the frequency axis
    miss = torch.ones_like(s)
    for h in harmonics:
        offset = int(round(bins_per_octave * math.log2(h)))
        if offset >= n_bins:
            continue
        miss = miss * (1 - _hpss_noisy_or10_shift_up(s, offset) / h)

    r = (1 - miss).clamp(eps, 1 - eps)

    # Binary cross-entropy between the HPSS-masked floor-relative presence target and the
    # noisy-OR explanation
    bce = -(v * torch.log(r) + (1 - v) * torch.log(1 - r))

    return bce.sum(-2).mean()


def extract_features(model, audio):
    """
    Compute input features for audio outside of the computational graph.

    Parameters
    ----------
    model : SS_MPE
      Model with feature extraction module
    audio : Tensor (B x 1 x N)
      Batch of input raw audio

    Returns
    ----------
    features : Tensor (B x H x F x T)
      Batch of HCQT spectral features (dB) scaled to [0, 1]
    """

    with torch.no_grad(), torch.autocast(device_type=audio.device.type, enabled=False):
        # Compute features at full precision
        features = model.get_all_features(audio.float())['db']

    return features


def apply_random_noise(audio, min_snr=10, max_snr=40):
    """
    Add white noise with an independent signal-to-noise ratio to each entry of a batch.

    Parameters
    ----------
    audio : Tensor (B x 1 x N)
      Batch of input raw audio
    min_snr : float
      Minimum signal-to-noise ratio (dB)
    max_snr : float
      Maximum signal-to-noise ratio (dB)

    Returns
    ----------
    noisy_audio : Tensor (B x 1 x N)
      Batch of audio with added noise
    """

    # Determine batch size and appropriate device
    B, device = audio.size(0), audio.device

    # Sample a random signal-to-noise ratio for each sample in the batch
    snrs = min_snr + (max_snr - min_snr) * torch.rand(size=(B, 1, 1), device=device)

    # Compute root-mean-square amplitude of each sample in the batch
    rms = audio.pow(2).mean(-1, keepdim=True).sqrt()

    # Sample white noise and scale to obtain chosen signal-to-noise ratio
    noise = torch.randn_like(audio) * rms * 10 ** (-snrs / 20)

    # Add noise to the original audio
    noisy_audio = audio + noise

    return noisy_audio


def compute_noise_loss(model, audio, embeddings, min_snr=10, max_snr=40, detach=False):
    # Add random noise to batch of audio
    noisy_audio = apply_random_noise(audio, min_snr, max_snr)

    # Process features for noisy audio with provided model
    noise_embeddings = model(extract_features(model, noisy_audio))[0]

    # Convert logits to activations (implicit pitch salience)
    original_salience = torch.sigmoid(embeddings)

    if detach:
        # Treat original activations as fixed targets
        original_salience = original_salience.detach()

    # Compute noise loss as BCE of embeddings computed from noisy audio with respect to original activations
    noise_loss = F.binary_cross_entropy_with_logits(noise_embeddings, original_salience, reduction='none')

    # Sum across frequency bins and average across time and batch
    noise_loss = noise_loss.sum(-2).mean(-1).mean(-1)

    return noise_loss


def apply_vibrato(tensor, depths, rates, phases):
    """
    Perform an independent time-varying frequency shift on each entry of a tensor.

    Parameters
    ----------
    tensor : Tensor (B x C x F x T)
      Input tensor with standard 4 dimensions
    depths : Tensor (B)
      Maximum deviation (bins) of each shift
    rates : Tensor (B)
      Modulation rate (cycles per frame) of each shift
    phases : Tensor (B)
      Initial phase (radians) of each shift

    Returns
    ----------
    modulated : Tensor (B x C x F x T)
      Original tensor shifted along frequency by sinusoidal amount
    """

    # Determine dimensionality and device of input tensor
    (B, C, K, T), device = tensor.size(), tensor.device

    # Create a Tensor of indices for the frames of each entry
    t = torch.arange(T, device=device).unsqueeze(0)

    # Compute frequency shift (bins) for each frame
    shifts = depths.unsqueeze(-1) * torch.sin(2 * math.pi * rates.unsqueeze(-1) * t + phases.unsqueeze(-1))

    # Determine the (fractional) source bin for each frequency bin and frame
    source = torch.arange(K, device=device).view(1, K, 1) - shifts.unsqueeze(-2)

    # Split source bins into lower index and interpolation weight
    lower = source.floor()
    weight = (source - lower).unsqueeze(1).to(tensor.dtype)
    lower = lower.long()

    def gather(idcs):
        # Determine which indices fall within frequency support
        valid = ((idcs >= 0) & (idcs < K)).unsqueeze(1)
        # Broadcast clamped indices across channels
        idcs = idcs.clamp(0, K - 1).unsqueeze(1).expand(B, C, K, T)
        # Obtain values for each index, inserting zero outside of support
        return torch.gather(tensor, -2, idcs) * valid

    # Linearly interpolate between the two nearest bins
    modulated = (1 - weight) * gather(lower) + weight * gather(lower + 1)

    return modulated


def compute_vibrato_loss(model, features, embeddings, max_depth, min_rate, max_rate, detach=False):
    # Determine batch size and appropriate device
    B, device = features.size(0), features.device

    # Sample a random depth, rate, and phase for each sample in the batch
    depths, rates, phases = torch.rand(size=(3, B), device=device)
    # Scale parameters to appropriate ranges
    depths, rates, phases = max_depth * depths, min_rate + (max_rate - min_rate) * rates, 2 * math.pi * phases

    # Apply time-varying frequency shift to batch of features
    modulated_features = apply_vibrato(features, depths, rates, phases)

    # Process modulated features with provided model
    modulation_embeddings = model(modulated_features)[0]

    # Convert logits to activations (implicit pitch salience)
    salience = torch.sigmoid(embeddings).unsqueeze(-3)

    if detach:
        # Treat original activations as fixed targets
        salience = salience.detach()

    # Apply same modulation to activations produced for original features
    modulated_salience = apply_vibrato(salience.float(), depths, rates, phases).squeeze(-3)

    # Compute vibrato loss as BCE of embeddings computed from modulated features with respect to modulated activations
    vibrato_loss = F.binary_cross_entropy_with_logits(modulation_embeddings, modulated_salience, reduction='none')

    # Sum across frequency bins and average across time and batch
    vibrato_loss = vibrato_loss.sum(-2).mean(-1).mean(-1)

    return vibrato_loss


def clean_salience(salience, bins_per_octave=60, harmonics=(2, 3, 4), tolerance=1, gamma=0.8, max_picks=10):
    """
    Attenuate the overtone positions of the most prominent local maxima in each frame, following
    the same iterative pick-and-suppress rule as rel_cancel (scripts/rel_cancel_eval.py::pick_sequence),
    while leaving the picked (fundamental) bins themselves untouched at their original value.

    Parameters
    ----------
    salience : Tensor (B x F x T)
      Batch of (sigmoid) pitch salience activations
    bins_per_octave : int
      Number of frequency bins per octave
    harmonics : tuple of int
      Overtones (multiples of fundamental) to attenuate
    tolerance : int
      Number of neighboring bins (each side) attenuated around each overtone position
    gamma : float
      Attenuation factor applied at each overtone position (multiplied by (1 - gamma))
    max_picks : int
      Maximum number of local maxima picked (and suppressed) per frame

    Returns
    ----------
    cleaned : Tensor (B x F x T)
      Copy of salience with overtone positions of picked local maxima attenuated
    """

    B, n_bins, T = salience.size()
    device = salience.device

    # Bin offsets corresponding to each overtone
    offsets = [round(bins_per_octave * math.log2(h)) for h in harmonics]

    # Local maxima only (strict comparison, edges padded with zero so edge peaks are counted too),
    # matching timbre_trap.utils.filter_non_peaks
    padded = F.pad(salience, (0, 0, 1, 1))
    is_peak = (padded[:, 1:-1] > padded[:, :-2]) & (padded[:, 1:-1] > padded[:, 2:])
    r = torch.where(is_peak, salience, torch.zeros_like(salience))

    cleaned = salience.clone()
    picked = torch.zeros_like(salience, dtype=torch.bool)

    # Flatten batch and time into a single column dimension; each (batch, frame) column is
    # picked and suppressed independently, as in pick_sequence's per-frame iteration
    r = r.permute(1, 0, 2).reshape(n_bins, B * T)
    cleaned = cleaned.permute(1, 0, 2).reshape(n_bins, B * T)
    picked = picked.permute(1, 0, 2).reshape(n_bins, B * T)
    cols = torch.arange(B * T, device=device)

    for _ in range(max_picks):
        v, p = r.max(dim=0)
        active = v > 0
        if not torch.any(active):
            break

        a_cols, a_p = cols[active], p[active]
        # Mark the picked bin so it is never re-selected, and keeps its picked-time value below
        picked[a_p, a_cols] = True
        r[a_p, a_cols] = 0.0

        for o in offsets:
            for d in range(-tolerance, tolerance + 1):
                q = a_p + o + d
                ok = (q >= 0) & (q < n_bins)
                q_ok, c_ok = q[ok], a_cols[ok]
                # Bins already picked as a fundamental are left at their picked-time value
                keep = ~picked[q_ok, c_ok]
                q_ok, c_ok = q_ok[keep], c_ok[keep]
                r[q_ok, c_ok] *= (1.0 - gamma)
                cleaned[q_ok, c_ok] *= (1.0 - gamma)

    return cleaned.reshape(n_bins, B, T).permute(1, 0, 2)


def clean_salience_by_residual(salience, audio, midi_freqs, sample_rate, hop_length,
                               n_fft=4096, threshold=0.5, chunk_size=256):
    """
    Remove activation peaks whose periodicity is not needed to explain each entry's own audio.

    For the set S of peaks (>= threshold) in a frame, the residual left by cascaded comb filters is
    R(S) = sum_v A(v) prod_{p in S} (1 - cos(2 pi v / f_p)) / sum_v A(v), where A is the STFT magnitude.
    The contribution of a peak is D(q) = 1 - R(S) / R(S without q). The peak with the smallest D is
    removed while that D is <= 0, and each removed peak is set to zero from valley to valley.

    Parameters
    ----------
    salience : Tensor (B x F x T)
      Batch of (sigmoid) pitch salience activations, one source per entry
    audio : Tensor (B x 1 x N)
      Audio of each source
    midi_freqs : ndarray or Tensor (F)
      MIDI pitch of each frequency bin
    sample_rate : int
      Sampling rate of the audio
    hop_length : int
      Number of audio samples between frames
    n_fft : int
      Length of the Fourier transform used for the residual
    threshold : float
      Minimum activation of a peak
    chunk_size : int
      Number of frames processed at once (only affects memory use)

    Returns
    ----------
    cleaned : Tensor (B x F x T)
      Copy of salience with unnecessary peaks removed
    """

    B, n_bins, n_frames = salience.size()
    device = salience.device

    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        window = torch.hann_window(n_fft, device=device)
        magnitude = torch.stft(audio.squeeze(1).float(), n_fft, hop_length, window=window, return_complex=True).abs()
        T = min(n_frames, magnitude.size(-1))

        # Comb filter response of each candidate pitch at each frequency of the spectrum
        spectrum_freqs = torch.fft.rfftfreq(n_fft, 1 / sample_rate, device=device, dtype=torch.float64)
        pitch_freqs = 440.0 * 2 ** ((torch.as_tensor(midi_freqs, device=device, dtype=torch.float64) - 69) / 12)
        comb = (1 - torch.cos(2 * math.pi * spectrum_freqs.unsqueeze(0) / pitch_freqs.unsqueeze(1))).float()

        # Flatten batch and time into a single column dimension
        n_cols = B * T
        y = salience[..., :T].float().permute(0, 2, 1).reshape(n_cols, n_bins)
        amplitude = magnitude[..., :T].permute(0, 2, 1).reshape(n_cols, -1)

        # Local maxima (left strict, right non-strict, so that saturated plateaus keep one peak)
        padded = F.pad(y, (1, 1), value=-1.0)
        is_peak = (padded[:, 1:-1] > padded[:, :-2]) & (padded[:, 1:-1] >= padded[:, 2:]) & (y >= threshold)

        # First and last bin of the mountain around each bin
        bin_idx = torch.arange(n_bins, device=device).expand(n_cols, -1)
        left_stop = torch.ones_like(is_peak)
        left_stop[:, 1:] = y[:, :-1] > y[:, 1:]
        left = torch.where(left_stop, bin_idx, torch.zeros_like(bin_idx)).cummax(dim=1).values
        right_stop = torch.ones_like(is_peak)
        right_stop[:, :-1] = y[:, 1:] > y[:, :-1]
        right = torch.where(right_stop, bin_idx, torch.full_like(bin_idx, n_bins - 1)).flip(1).cummin(dim=1).values.flip(1)

        # Difference array marking the bins to remove
        boundaries = torch.zeros(n_cols * (n_bins + 1), dtype=torch.int32, device=device)

        for chunk in torch.nonzero(is_peak.any(dim=1)).squeeze(1).split(chunk_size):
            if not len(chunk):
                # split() yields a single empty chunk when no column has any peak (nothing to remove)
                continue
            counts = is_peak[chunk].sum(dim=1)
            K = int(counts.max())
            # Peaks of each column in order of decreasing activation
            bins = torch.where(is_peak[chunk], y[chunk], torch.full_like(y[chunk], -1.0)).topk(K, dim=1).indices
            valid = torch.arange(K, device=device).expand(len(chunk), -1) < counts.unsqueeze(1)
            keep = valid.clone()
            responses = comb[bins]
            spectrum = amplitude[chunk].unsqueeze(1)
            total = spectrum.sum(dim=-1).clamp_min(1e-12)
            undecided = keep.any(dim=1)

            while undecided.any():
                idx = torch.nonzero(undecided).squeeze(1)
                factors = torch.where(keep[idx].unsqueeze(-1), responses[idx], torch.ones_like(responses[idx]))
                ones = torch.ones_like(factors[:, :1])
                # Product of the factors before and after each peak (leave-one-out without division)
                before = torch.cat([ones, factors[:, :-1]], dim=1).cumprod(dim=1)
                after = torch.cat([factors[:, 1:], ones], dim=1).flip(1).cumprod(dim=1).flip(1)
                residual_without = (before * after * spectrum[idx]).sum(dim=-1) / total[idx]
                residual_all = ((before[:, -1:] * factors[:, -1:] * spectrum[idx]).sum(dim=-1)) / total[idx]
                contribution = torch.where(residual_without > 1e-12,
                                           1 - residual_all / residual_without.clamp_min(1e-12),
                                           torch.zeros_like(residual_without))
                smallest, q = torch.where(keep[idx], contribution,
                                          torch.full_like(contribution, float('inf'))).min(dim=1)
                remove = smallest <= 0
                keep[idx[remove], q[remove]] = False
                undecided[idx[~remove]] = False
                undecided[idx[remove]] = keep[idx[remove]].any(dim=1)

            row, k = torch.nonzero(valid & ~keep, as_tuple=True)
            if len(row):
                col, b = chunk[row], bins[row, k]
                starts = col * (n_bins + 1) + left[col, b]
                stops = col * (n_bins + 1) + right[col, b] + 1
                boundaries.scatter_add_(0, starts, torch.ones_like(starts, dtype=torch.int32))
                boundaries.scatter_add_(0, stops, -torch.ones_like(stops, dtype=torch.int32))

        mask = boundaries.reshape(n_cols, n_bins + 1)[:, :-1].cumsum(dim=1) > 0
        cleaned = salience.clone()
        cleaned[..., :T] = y.masked_fill(mask, 0.0).reshape(B, T, n_bins).permute(0, 2, 1).to(salience.dtype)

    return cleaned


def compute_mixture_loss(model, audio, embeddings, max_sources=3, max_attenuation=12, max_delay_frac=0,
                         hop_length=None, clean_target=False, ground_truth=None, residual_target=False,
                         sample_rate=None):
    """
    Compute BCE between activations for mixtures of the batch and the
    maximum of the activations produced for the individual sources.

    Parameters
    ----------
    model : SS_MPE
      Model to process mixtures
    audio : Tensor (B x 1 x N)
      Batch of input raw audio
    embeddings : Tensor (B x F x T)
      Batch of logits produced for the original audio
    max_sources : int
      Maximum number of entries to combine in each mixture
    max_attenuation : float
      Maximum attenuation (dB) applied to each additional source
    max_delay_frac : float
      Maximum fraction (of the number of frames) by which each additional
      source may be randomly delayed before being added to the mixture
      (0 to disable, i.e. all sources start at the same time as before)
    hop_length : int or None
      Number of audio samples between frames, required if max_delay_frac > 0
    clean_target : bool
      Whether to attenuate each source's own overtone positions (see clean_salience) before
      combining the individual activations into the mixture target (False reproduces the
      original target exactly)
    ground_truth : Tensor (B x F x T) or None
      Ground-truth activations of each batch entry; if provided, they replace the model's own
      (detached) activations as the per-source targets, so that the mixture target is the union of
      the pitches actually played by the combined sources (None reproduces the original target exactly)
    residual_target : bool
      Whether to remove peaks not needed to explain each source's own audio (see
      clean_salience_by_residual) before combining the sources into the mixture target
      (False reproduces the original target exactly)
    sample_rate : int or None
      Sampling rate of the audio, required if residual_target is True

    Returns
    ----------
    mixture_loss : Tensor (1)
      Disagreement between mixture and combined source activations
    """

    # Determine batch size and appropriate device
    B, device = audio.size(0), audio.device

    # Individual source activations serve as fixed targets
    salience = torch.sigmoid(embeddings).detach()

    if ground_truth is not None:
        # Use the ground-truth activations of each source instead (label-supervised mixture target)
        salience = ground_truth.to(salience.dtype).detach()
    elif clean_target:
        # Attenuate each source's own overtone positions before combining into the mixture target
        salience = clean_salience(salience)
    elif residual_target:
        # Remove peaks not needed to explain each source's own audio before combining into the mixture target
        salience = clean_salience_by_residual(salience, audio, model.hcqt.get_midi_freqs(), sample_rate, hop_length)

    # Determine number of frames spanned by the targets
    n_frames = salience.size(-1)

    # Sample the number of sources to combine
    n_sources = torch.randint(low=2, high=max(2, min(max_sources, B)) + 1, size=(1,)).item()

    # Start with original batch
    mixtures, targets = audio.clone(), salience

    for i in range(1, n_sources):
        # Sample a random attenuation for each additional source
        gains = 10 ** (-max_attenuation * torch.rand(size=(B, 1, 1), device=device) / 20)
        # Roll the batch to obtain another entry to add to each mixture
        source_audio, source_salience = audio.roll(i, 0), salience.roll(i, 0)

        if max_delay_frac > 0:
            # Determine the maximum delay in frames
            max_delay_frames = int(math.floor(max_delay_frac * n_frames))
            # Sample an independent random delay (in frames) for each mixture
            delays_frames = torch.randint(low=0, high=max_delay_frames + 1, size=(B,), device=device)
            # Convert the frame delays to sample delays
            delays_samples = delays_frames * hop_length
            # Delay the additional source's audio, zero-padding the vacated samples
            source_audio = apply_translation(source_audio, delays_samples, axis=-1, val=0)
            # Delay the additional source's target activations by the same amount, zero-padding the vacated frames
            source_salience = apply_translation(source_salience, delays_frames, axis=-1, val=0)

        # Add another (possibly delayed) entry of the batch to each mixture
        mixtures = mixtures + gains * source_audio
        # Any pitch active within a source is active within the mixture
        targets = torch.maximum(targets, source_salience)

    # Process features for mixtures with provided model
    mixture_embeddings = model(extract_features(model, mixtures))[0]

    # Compute mixture loss as BCE of embeddings computed from mixtures with respect to combined activations
    mixture_loss = F.binary_cross_entropy_with_logits(mixture_embeddings, targets, reduction='none')

    # Sum across frequency bins and average across time and batch
    mixture_loss = mixture_loss.sum(-2).mean(-1).mean(-1)

    return mixture_loss


def build_input_mixture(audio, max_sources=3, max_attenuation=12, max_delay_frac=0,
                        hop_length=None, n_frames=None):
    """
    Combine random entries of the batch into mixtures of raw audio, using the same sampling
    scheme (number of sources, per-source attenuation, optional delay) as the audio side of
    compute_mixture_loss, but without computing any per-source salience targets (used to feed
    multi-pitch audio directly into the existing single-source objectives, see
    research/impl/imp40_b3_eqtilt_a47_mixin.md).

    Parameters
    ----------
    audio : Tensor (B x 1 x N)
      Batch of input raw audio
    max_sources : int
      Maximum number of entries to combine in each mixture
    max_attenuation : float
      Maximum attenuation (dB) applied to each additional source
    max_delay_frac : float
      Maximum fraction (of the number of frames) by which each additional source may be
      randomly delayed before being added to the mixture (0 to disable, i.e. all sources start
      at the same time)
    hop_length : int or None
      Number of audio samples between frames, required if max_delay_frac > 0
    n_frames : int or None
      Number of frames spanned by the model output for this batch, required if max_delay_frac > 0

    Returns
    ----------
    mixtures : Tensor (B x 1 x N)
      Batch of mixed audio, same shape as audio
    """

    # Determine batch size and appropriate device
    B, device = audio.size(0), audio.device

    # Sample the number of sources to combine
    n_sources = torch.randint(low=2, high=max(2, min(max_sources, B)) + 1, size=(1,)).item()

    # Start with original batch
    mixtures = audio.clone()

    for i in range(1, n_sources):
        # Sample a random attenuation for each additional source
        gains = 10 ** (-max_attenuation * torch.rand(size=(B, 1, 1), device=device) / 20)
        # Roll the batch to obtain another entry to add to each mixture
        source_audio = audio.roll(i, 0)

        if max_delay_frac > 0:
            # Determine the maximum delay in frames
            max_delay_frames = int(math.floor(max_delay_frac * n_frames))
            # Sample an independent random delay (in frames) for each mixture
            delays_frames = torch.randint(low=0, high=max_delay_frames + 1, size=(B,), device=device)
            # Convert the frame delays to sample delays
            delays_samples = delays_frames * hop_length
            # Delay the additional source's audio, zero-padding the vacated samples
            source_audio = apply_translation(source_audio, delays_samples, axis=-1, val=0)

        # Add another (possibly delayed) entry of the batch to each mixture
        mixtures = mixtures + gains * source_audio

    return mixtures
