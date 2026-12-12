# Author: Frank Cwitkowitz <fcwitkow@ur.rochester.edu>

# My imports
from timbre_trap.datasets.MixedMultiPitch import URMP as URMP_Mixtures, Bach10 as Bach10_Mixtures, TRIOS
from timbre_trap.datasets.SoloMultiPitch import GuitarSet
from timbre_trap.datasets import ComboDataset

from ss_mpe.datasets.SoloMultiPitch import NSynth

from ss_mpe.framework import SS_MPE, TT_Base
from ss_mpe.framework.objectives import *
from timbre_trap.utils import *
from evaluate import evaluate

# Regular imports
from torch.utils.tensorboard import SummaryWriter
from sacred.observers import FileStorageObserver
from torch.utils.data import DataLoader
from sacred import Experiment
from tqdm import tqdm

import numpy as np
import warnings
import librosa
import torch
import math
import os


DEBUG = int(os.environ.get('DEBUG', 0)) # (0 - off | 1 - on)
CONFIG = 0 # (0 - desktop | 1 - lab)

ex = Experiment('Train a model to perform MPE with self-supervised objectives only')


@ex.config
def config():
    # Name of the experiment (e.g., python train.py with ex_name=<name> multipliers.sparsity=2)
    ex_name = '_'.join(['reproduce', 'v0.1.0', 'full'])

    ##############################
    ## TRAINING HYPERPARAMETERS ##
    ##############################

    # Specify a checkpoint from which to resume training (None to disable)
    checkpoint_path = None

    # Maximum number of training iterations to conduct
    max_epochs = 3

    # Number of iterations between checkpoints
    checkpoint_interval = 250

    # Number of checkpoints between validation on datasets other than the criteria set
    validation_stride = 4

    # Number of samples to gather for a batch
    batch_size = 4 if DEBUG else 20

    # Number of seconds of audio per sample
    n_secs = 4

    # Initial learning rate for encoder
    learning_rate_encoder = 1e-4

    # Initial learning rate for decoder
    learning_rate_decoder = learning_rate_encoder

    # Group together both learning rates
    learning_rates = [learning_rate_encoder, learning_rate_decoder]

    # Scaling factors for each loss term
    multipliers = {
        'support' : 1,
        'harmonic' : 1,
        'sparsity' : 1,
        'timbre' : 1,
        'geometric' : 1,
        'supervised' : 0,
        'overtone' : 0,
        'smoothness' : 0,
        'noise' : 0,
        'vibrato' : 0,
        'mixture' : 0,
        'distill' : 0,
        'floor_explain10' : 0,
        'floor_noisy_or10' : 0,
        'floor_noisy_or10_focal' : 0,
        'hpss_explain10' : 0,
        'mix_noisy_or10' : 0,
        'mix3_noisy_or10' : 0,
        'mix_noisy_or_skip2' : 0,
        'mix_octave_noisy_or10' : 0,
        'hpss_noisy_or10' : 0
    }

    # Whether to add multipliers['floor_noisy_or10'] * floor_noisy_or10_loss to the validation
    # loss (loss/total on validation_criteria_set) used for checkpoint selection, learning-rate
    # decay, and early stopping (see research/impl/imp48_own_floornoisyor10.md). Disabled (False)
    # leaves validation loss/total unchanged, as in imp47.
    floor_noisy_or10_in_validation = False

    # Whether to add multipliers['floor_noisy_or10_focal'] * floor_noisy_or10_focal_loss to the
    # validation loss (loss/total on validation_criteria_set) used for checkpoint selection,
    # learning-rate decay, and early stopping (see
    # research/impl/imp50_own_floornoisyor10focal.md). Disabled (False) leaves validation
    # loss/total unchanged, as with floor_noisy_or10_in_validation=False.
    floor_noisy_or10_focal_in_validation = False

    # Whether to add multipliers['mix_noisy_or10'] * mix_noisy_or10_loss to the validation loss
    # (loss/total on validation_criteria_set) used for checkpoint selection, learning-rate decay,
    # and early stopping (see research/impl/imp52_own_mixnoisyor10.md). Disabled (False) leaves
    # validation loss/total unchanged. The mixture used for this validation loss pairs each track
    # with the previous one in iteration order (see evaluate.py), using a fixed-seed generator so
    # the same mixtures are reused across checkpoints.
    mix_noisy_or10_in_validation = False

    # Whether to add multipliers['mix3_noisy_or10'] * mix3_noisy_or10_loss to the validation loss
    # (loss/total on validation_criteria_set) used for checkpoint selection, learning-rate decay,
    # and early stopping (see research/impl/imp53_own_mix3noisyor10.md). Disabled (False) leaves
    # validation loss/total unchanged, as with mix_noisy_or10_in_validation=False. The mixture used
    # for this validation loss pairs each track with the previous one in iteration order (see
    # evaluate.py), using a fixed-seed generator so the same mixtures are reused across checkpoints;
    # the third source is never added (the pairing supplies a batch of 2).
    mix3_noisy_or10_in_validation = False

    # Whether to add multipliers['mix_noisy_or_skip2'] * mix_noisy_or_skip2_loss to the validation
    # loss (loss/total on validation_criteria_set) used for checkpoint selection, learning-rate
    # decay, and early stopping (see research/impl/imp54_own_mixnoisyorskip2.md). Disabled (False)
    # leaves validation loss/total unchanged, as with mix_noisy_or10_in_validation=False. The
    # mixture used for this validation loss pairs each track with the previous one in iteration
    # order (see evaluate.py), using a fixed-seed generator so the same mixtures are reused across
    # checkpoints.
    mix_noisy_or_skip2_in_validation = False

    # Whether to add multipliers['mix_octave_noisy_or10'] * mix_octave_noisy_or10_loss to the
    # validation loss (loss/total on validation_criteria_set) used for checkpoint selection,
    # learning-rate decay, and early stopping (see research/impl/imp55_own_mixoctavenoisyor10.md).
    # Disabled (False) leaves validation loss/total unchanged, as with
    # mix_noisy_or10_in_validation=False. The mixture used for this validation loss pairs each
    # track with the previous one in iteration order (see evaluate.py), using a fixed-seed
    # generator (gain and octave coin flip) so the same mixtures are reused across checkpoints.
    mix_octave_noisy_or10_in_validation = False

    # Whether to add multipliers['hpss_noisy_or10'] * hpss_noisy_or10_loss to the validation loss
    # (loss/total on validation_criteria_set) used for checkpoint selection, learning-rate decay,
    # and early stopping (see research/impl/imp51_own_hpssnoisyor10.md). Disabled (False) leaves
    # validation loss/total unchanged, as with floor_noisy_or10_in_validation=False.
    hpss_noisy_or10_in_validation = False

    # Maximum fraction (of the number of frames) by which each additional source combined into a
    # mixture (multipliers.mixture) may be randomly delayed (0 to disable, i.e. all sources start
    # at the same time, as in the original implementation)
    mixture_shift = 0

    # Whether to add a random linear dB tilt (pivot + slope, clamped to +/- one octave) on top of
    # the existing Gaussian equalization used for the timbre-invariance loss (multipliers.timbre).
    # The slope magnitude is estimated (not tuned) from the NSynth training split before training
    # starts; disabled (False) reproduces the original equalization exactly.
    use_eq_tilt = False

    # Fixed value (dB/octave) to use as the EQ tilt slope magnitude instead of estimating it from
    # the NSynth training split (None to keep estimating it, as imp13 does). Only has an effect
    # when use_eq_tilt is True. Unlike the estimated value, a fixed value is not clamped to
    # EQ_TILT_MAX_CAP_DB (see research/impl/imp16_b3_eqtilt_a47.md).
    eq_tilt_max_db = None

    # Shape of the equalization curve sampled for the timbre-invariance loss (multipliers.timbre):
    # 'gaussian' (default, reproduces the original equalization exactly) or 'parabolic' (uses
    # sample_parabolic_equalization instead; see research/impl/imp23_b3_parabolic_eq.md)
    eq_type = 'gaussian'

    # Opening multiplier ('p' in sample_parabolic_equalization) for the parabolic curve; only
    # has an effect when eq_type is 'parabolic'
    eq_pointiness = 2

    # Whether to attenuate the overtone positions (2nd/3rd/4th harmonic, +/- 1 bin) of each source's
    # own salience before combining individual activations into the mixture target
    # (multipliers.mixture). Disabled (False) reproduces the original target exactly.
    use_clean_target = False

    # Whether the mixture target (multipliers.mixture) is built from the ground-truth activations of
    # each source (the union of the pitches actually played) instead of the model's own activations.
    # This uses pitch labels (NSynth annotations) during training. Disabled (False) reproduces the
    # original self-supervised target exactly. Takes precedence over use_clean_target.
    use_label_mixture = False

    # Whether to remove peaks that are not needed to explain each source's own audio (periodicity
    # residual, see clean_salience_by_residual) before combining sources into the mixture target
    # (multipliers.mixture). Uses no labels. Disabled (False) reproduces the original target exactly.
    use_residual_target = False

    # Paths to frozen teacher model checkpoints for self-distillation (multipliers.distill); their
    # sigmoid outputs are averaged to form the distillation target. None (default) disables
    # distillation entirely, including loading the teachers (see research/impl/imp28_b3_eqtilt_a47_distill.md)
    distill_teacher_paths = None

    # Whether to additionally feed multi-pitch mixtures of batch entries (built the same way as the
    # audio side of the mixture-consistency loss, see build_input_mixture) through the existing
    # five self-supervised objectives (support/harmonic/sparsity/timbre/geometric), using the same
    # multipliers and no mixture-consistency target. Disabled (False) reproduces the original
    # training exactly, with no extra forward pass (see research/impl/imp40_b3_eqtilt_a47_mixin.md)
    use_mixed_input = False

    # Scaling factors used in place of multipliers for the first n_iterations_early iterations, e.g.
    # multipliers.noise=1 multipliers_early.noise=0 n_iterations_early=5000 to start the noise loss late
    # (validation always uses multipliers, so that the checkpoint selection criterion stays the same)
    multipliers_early = dict(multipliers)

    # Number of iterations during which multipliers_early is used (0 to disable)
    n_iterations_early = 0

    # Whether to stop gradients through the targets of the consistency objectives
    detach_targets = False

    # Number of epochs spanning warmup phase (0 to disable)
    n_epochs_warmup = 0

    # Set validation dataset to compare for learning rate decay and early stopping
    validation_criteria_set = NSynth.name()

    # Set validation metric to compare for learning rate decay and early stopping
    validation_criteria_metric = 'loss/total'

    # Select whether the validation criteria should be maximized or minimized
    validation_criteria_maximize = False # (False - minimize | True - maximize)

    # Late starting point (0 to disable)
    n_epochs_late_start = 0

    # Number of epochs without improvement before reducing learning rate (0 to disable)
    n_epochs_decay = 0.5

    # Number of epochs before starting epoch counter for learning rate decay
    n_epochs_cooldown = 0

    # Number of epochs without improvement before early stopping (None to disable)
    n_epochs_early_stop = 1.0

    # IDs of the GPUs to use, if available
    gpu_ids = [0]

    # Random seed for this experiment
    seed = 0

    ########################
    ## FEATURE EXTRACTION ##
    ########################

    # Number of samples per second of audio
    sample_rate = 22050

    # Number of samples between frames
    hop_length = 256

    # First center frequency (MIDI) of geometric progression
    fmin = librosa.note_to_midi('A0')

    # Number of bins in a single octave
    bins_per_octave = 60

    # Number of frequency bins per CQT
    n_bins = 440

    # Harmonics to stack along channel dimension of HCQT
    harmonics = [0.5, 1, 2, 3, 4, 5]

    ############
    ## OTHERS ##
    ############

    # Number of threads to use for data loading
    n_workers = 0 if DEBUG else 8 * len(gpu_ids)

    # Top-level directory under which to save all experiment files
    if CONFIG == 1:
        root_dir = os.path.join('/', 'storage', 'frank', 'self-supervised-pitch', ex_name)
    else:
        root_dir = os.path.join('..', 'generated', 'experiments', ex_name)

    # Create the root directory
    os.makedirs(root_dir, exist_ok=True)

    if DEBUG:
        # Print a warning message indicating debug mode is active
        warnings.warn('Running in DEBUG mode...', RuntimeWarning)

    # Add a file storage observer for the log directory
    ex.observers.append(FileStorageObserver(root_dir))


# Fixed parameters for estimating the EQ tilt slope (use_eq_tilt); not meant to be tuned per
# experiment (see research/impl/imp13_b3_eqtilt.md, "a の決め方"). Chosen before seeing results.
EQ_TILT_N_TRACKS = 1000
EQ_TILT_SEED = 0
EQ_TILT_PERCENTILE = 95
EQ_TILT_MAX_CAP_DB = 40
EQ_TILT_V_THRESH = 0.5
EQ_TILT_BATCH_SIZE = 16
EQ_TILT_APRE_DIR = os.path.join('/', 'workspace', 'logs', 'auto')


def estimate_eq_tilt_max_db(model, dataset, bins_per_octave, device, n_tracks=EQ_TILT_N_TRACKS,
                             seed=EQ_TILT_SEED, percentile=EQ_TILT_PERCENTILE, max_cap_db=EQ_TILT_MAX_CAP_DB,
                             v_thresh=EQ_TILT_V_THRESH, batch_size=EQ_TILT_BATCH_SIZE):
    """
    Estimate the maximum EQ tilt slope (dB per octave, see sample_eq_tilt) from a random (seeded)
    sample of tracks of the provided dataset (intended to be the NSynth training split), using
    only the first-harmonic HCQT channel of the audio (no pitch labels).

    Takes the specified percentile of |dB(k + bins_per_octave) - dB(k)|, over all bins k (and all
    frames) where the rescaled-decibel feature value at k is at least v_thresh, across the tracks.
    """

    # Deterministically sample track indices without replacement (audio only, no pitch labels used)
    rng = np.random.RandomState(seed)
    n_tracks = min(n_tracks, len(dataset.tracks))
    track_idcs = rng.choice(len(dataset.tracks), size=n_tracks, replace=False)

    was_training = model.training
    model.eval()

    diffs = []

    with torch.no_grad():
        for start in range(0, len(track_idcs), batch_size):
            batch_idcs = track_idcs[start:start + batch_size]
            audio = torch.stack([dataset[int(i)][constants.KEY_AUDIO] for i in batch_idcs]).to(device)

            # Extract first-harmonic rescaled-decibel features, as used by the timbre loss
            features_db_1 = model.get_all_features(audio)['db_1']

            # Compare each bin to the bin one octave above it
            v_lo = features_db_1[..., :-bins_per_octave, :]
            v_hi = features_db_1[..., bins_per_octave:, :]

            # Only consider bins with a (rescaled-decibel) value of at least v_thresh
            mask = v_lo >= v_thresh
            if mask.any():
                diff_db = 80.0 * (v_hi - v_lo).abs()
                diffs.append(diff_db[mask].flatten().cpu())

    if was_training:
        model.train()

    if not diffs:
        raise RuntimeError('estimate_eq_tilt_max_db: no bins exceeded the activity threshold')

    diffs = torch.cat(diffs).numpy()
    a_raw = float(np.percentile(diffs, percentile))
    a = min(a_raw, max_cap_db)

    stats = {
        'n_tracks': int(n_tracks),
        'n_bins_sampled': int(diffs.size),
        'percentile': percentile,
        'v_thresh': v_thresh,
        'a_raw_db': a_raw,
        'max_cap_db': max_cap_db,
        'capped': bool(a_raw > max_cap_db),
        'a_db': a,
    }

    return a, stats


def eq_tilt_apre_path(ex_name, dir=EQ_TILT_APRE_DIR):
    return os.path.join(dir, f'{ex_name}_apre.md')


def resolve_eq_tilt_max_db(eq_tilt_max_db, estimate_fn):
    """
    Decide the EQ tilt slope (dB/octave, see sample_eq_tilt) to use. If eq_tilt_max_db is not
    None, use it as-is (estimate_fn is not called, and EQ_TILT_MAX_CAP_DB is not applied, see
    research/impl/imp16_b3_eqtilt_a47.md). Otherwise call estimate_fn() (the NSynth-based
    estimate, as imp13 does). Returns (tilt_max_db, stats), where stats is always a dict suitable
    for write_eq_tilt_apre. estimate_fn is injected so this can be unit-tested
    (scripts/smoke_objectives.py) without running the NSynth-based estimation.
    """
    if eq_tilt_max_db is not None:
        return float(eq_tilt_max_db), {'fixed_a_db': float(eq_tilt_max_db)}
    return estimate_fn()


def select_eq_fn(eq_type, eq_pointiness, bins_per_octave):
    """
    Select the equalization sampling function and keyword arguments used by the
    timbre-invariance loss (multipliers.timbre). eq_type='gaussian' (the default) reproduces the
    original equalization exactly; eq_type='parabolic' uses sample_parabolic_equalization with
    pointiness=eq_pointiness instead (see research/impl/imp23_b3_parabolic_eq.md). Factored out
    so it can be unit-tested (scripts/smoke_objectives.py) without running train_model.
    """
    if eq_type == 'parabolic':
        return sample_parabolic_equalization, {'pointiness': eq_pointiness}

    return sample_gaussian_equalization, {'max_A': 0.375, 'max_std_dev': 2 * bins_per_octave, 'fixed_shape': False}


def compute_mixed_input_losses(model, audio, eq_fn, eq_kwargs, gm_kwargs, mx_kwargs, n_frames,
                               detach_targets=False, use_eq_tilt=False, tilt_max_db=0.0):
    """
    Build multi-pitch mixtures of batch entries (use_mixed_input) and run the five existing
    single-source objectives (support/harmonic/sparsity/timbre/geometric) on them, without any
    per-source salience target (no mixture-consistency loss is computed here). Factored out so it
    can be unit-tested (scripts/smoke_objectives.py) and reused as-is from the training loop (see
    research/impl/imp40_b3_eqtilt_a47_mixin.md).

    Parameters
    ----------
    model : SS_MPE
      Model to process mixtures
    audio : Tensor (B x 1 x N)
      Batch of input raw audio
    eq_fn : function
      Equalization curve sampling function used by the timbre-invariance loss
    eq_kwargs : dict
      Keyword arguments for eq_fn
    gm_kwargs : dict
      Keyword arguments for compute_geometric_loss (max_shift_v / max_shift_h / max_stretch_factor)
    mx_kwargs : dict
      Keyword arguments as set for compute_mixture_loss (only max_sources, max_attenuation,
      max_delay_frac and hop_length are used here)
    n_frames : int
      Number of frames spanned by the model output for this batch (used for max_delay_frac)
    detach_targets : bool
      Whether to stop gradients through the targets of the timbre/geometric objectives
    use_eq_tilt : bool
      Whether to add a random EQ tilt on top of the equalization curve (see sample_eq_tilt)
    tilt_max_db : float
      Maximum EQ tilt slope magnitude (dB/octave), only used when use_eq_tilt is True

    Returns
    ----------
    losses : dict
      {'support', 'harmonic', 'sparsity', 'timbre', 'geometric'} -> Tensor (1)
    """

    # Combine random entries of the batch into multi-pitch mixtures (no per-source target needed)
    mixtures = build_input_mixture(audio, max_sources=mx_kwargs['max_sources'],
                                   max_attenuation=mx_kwargs['max_attenuation'],
                                   max_delay_frac=mx_kwargs['max_delay_frac'],
                                   hop_length=mx_kwargs['hop_length'], n_frames=n_frames)

    # Compute full set of spectral features for the mixtures at full precision, as for the
    # original (single-source) audio
    with torch.autocast(device_type=mixtures.device.type, enabled=False):
        features_mix = model.get_all_features(mixtures)

    features_db_mix, features_db_1_mix, features_db_h_mix = \
        features_mix['db'], features_mix['db_1'], features_mix['db_h']

    # Process mixture features to obtain logits
    logits_mix = model(features_db_mix)[0]
    # Convert to (implicit) pitch salience activations
    estimate_mix = torch.sigmoid(logits_mix)

    losses = {
        'support': compute_support_loss(logits_mix, features_db_1_mix),
        'harmonic': compute_harmonic_loss(logits_mix, features_db_h_mix),
        'sparsity': compute_sparsity_loss(estimate_mix),
        'timbre': compute_timbre_loss(model, features_db_mix, logits_mix, eq_fn, detach=detach_targets,
                                      use_eq_tilt=use_eq_tilt, tilt_max_db=tilt_max_db, **eq_kwargs),
        'geometric': compute_geometric_loss(model, features_db_mix, logits_mix, detach=detach_targets, **gm_kwargs),
    }

    return losses


def write_eq_tilt_apre(stats, path):
    # Record a's computation (before training starts) for research/impl/imp13_b3_eqtilt.md and
    # research/impl/imp16_b3_eqtilt_a47.md; a failure to write this record is non-fatal and
    # should not abort training
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            if 'fixed_a_db' in stats:
                f.write('# EQ tilt slope (a) の計算根拠\n\n')
                f.write(f"- 固定値を使った: {stats['fixed_a_db']:.4f}\n")
            else:
                f.write('# EQ tilt slope (a) の計算根拠\n\n')
                f.write(f"- サンプル数(track数): {stats['n_tracks']}\n")
                f.write(f"- しきい値 v >= {stats['v_thresh']} を満たすビン数: {stats['n_bins_sampled']}\n")
                f.write(f"- {stats['percentile']} パーセンタイル点(生の値): {stats['a_raw_db']:.4f} dB\n")
                f.write(f"- 上限: {stats['max_cap_db']} dB\n")
                f.write(f"- 上限を超えたか: {stats['capped']}\n")
                f.write(f"- 採用した a: {stats['a_db']:.4f} dB\n")
    except OSError as e:
        warnings.warn(f'Failed to write eq tilt a record to {path}: {e}', RuntimeWarning)


@ex.automain
def train_model(ex_name, checkpoint_path, max_epochs, checkpoint_interval, validation_stride, batch_size, n_secs, learning_rates,
                multipliers, floor_noisy_or10_in_validation, floor_noisy_or10_focal_in_validation, mix_noisy_or10_in_validation, mix3_noisy_or10_in_validation, mix_noisy_or_skip2_in_validation, hpss_noisy_or10_in_validation, mix_octave_noisy_or10_in_validation, mixture_shift, use_eq_tilt, eq_tilt_max_db, eq_type, eq_pointiness, use_clean_target, use_label_mixture, use_residual_target, distill_teacher_paths, use_mixed_input, multipliers_early, n_iterations_early, detach_targets, n_epochs_warmup,
                validation_criteria_set, validation_criteria_metric, validation_criteria_maximize, n_epochs_late_start, n_epochs_decay, n_epochs_cooldown,
                n_epochs_early_stop, gpu_ids, seed, sample_rate, hop_length, fmin, bins_per_octave,
                n_bins, harmonics, n_workers, root_dir):
    # Discard read-only types
    learning_rates = list(learning_rates)
    multipliers = dict(multipliers)
    multipliers_early = dict(multipliers_early)
    harmonics = list(harmonics)
    gpu_ids = list(gpu_ids)

    # Seed everything with the same seed
    seed_everything(seed)

    # Initialize the primary PyTorch device
    device = torch.device(f'cuda:{gpu_ids[0]}'
                          if torch.cuda.is_available() else 'cpu')

    ########################
    ## FEATURE EXTRACTION ##
    ########################

    # Create weighting for harmonics (harmonic loss)
    harmonic_weights = 1 / torch.Tensor(harmonics) ** 2
    # Apply zero weight to sub-harmonics (harmonic loss)
    harmonic_weights[harmonic_weights > 1] = 0
    # Normalize the harmonic weights
    harmonic_weights /= torch.sum(harmonic_weights)
    # Add frequency and time dimensions for broadcasting
    harmonic_weights = harmonic_weights.unsqueeze(-1).unsqueeze(-1)
    # Make sure weights are on appropriate device
    harmonic_weights = harmonic_weights.to(device)

    # Pack together HCQT parameters for readability
    hcqt_params = {'sample_rate': sample_rate,
                   'hop_length': hop_length,
                   'fmin': fmin,
                   'bins_per_octave': bins_per_octave,
                   'n_bins': n_bins,
                   'gamma': None,
                   'harmonics': harmonics,
                   'weights' : harmonic_weights}

    # Determine maximum supported MIDI frequency
    fmax = fmin + n_bins / (bins_per_octave / 12)

    ###########
    ## MODEL ##
    ###########

    if checkpoint_path is None:
        # Initialize autoencoder model
        model = TT_Base(hcqt_params,
                        latent_size=128,
                        model_complexity=2,
                        skip_connections=False)
    else:
        # Load weights of the specified model checkpoint
        model = SS_MPE.load(checkpoint_path, device=device)

        for k, v in model.hcqt_params.items():
            # Get HCQT parameter
            p = hcqt_params[k]
            # Check if type is PyTorch Tensor
            isTensor = type(p) is torch.Tensor
            # Check for mismatch between parameters
            if not (v.equal(p) if isTensor else v == p):
                # Warn user of mismatch between specified/loaded parameters
                warnings.warn(f'Selected value for \'{k}\' does not '
                              'match saved value...', RuntimeWarning)

    if len(gpu_ids) > 1:
        # Wrap model for multi-GPU usage
        model = DataParallel(model, device_ids=gpu_ids)

    # Add model to primary device
    model = model.to(device)

    ########################
    ## DISTILLATION SETUP ##
    ########################

    # Load frozen teacher models for self-distillation (multipliers.distill); disabled (None) by
    # default, in which case no teacher is loaded and no extra forward pass occurs during training
    # (see research/impl/imp28_b3_eqtilt_a47_distill.md)
    teacher_models = list()

    if distill_teacher_paths is not None:
        for teacher_path in distill_teacher_paths:
            # Load teacher model and freeze it entirely
            teacher_model = SS_MPE.load(teacher_path, device=device)
            teacher_model = teacher_model.to(device)
            teacher_model.eval()
            teacher_model.requires_grad_(False)
            teacher_models.append(teacher_model)

    ##############
    ## DATASETS ##
    ##############

    # Point to the datasets within the storage drive containing them or use the default location
    nsynth_base_dir    = os.path.join('/', 'storageNVME', 'frank', 'NSynth') if CONFIG else None
    mnet_base_dir      = os.path.join('/', 'storageNVME', 'frank', 'MusicNet') if CONFIG else None
    mydb_base_dir      = os.path.join('/', 'storage', 'frank', 'MedleyDB') if CONFIG else None
    magna_base_dir     = os.path.join('/', 'storageNVME', 'frank', 'MagnaTagATune') if CONFIG else None
    fma_base_dir       = os.path.join('/', 'storageNVME', 'frank', 'FMA') if CONFIG else None
    mydb_ptch_base_dir = os.path.join('/', 'storage', 'frank', 'MedleyDB-Pitch') if CONFIG else None
    urmp_base_dir      = os.path.join('/', 'storage', 'frank', 'URMP') if CONFIG else None
    bch10_base_dir     = os.path.join('/', 'storage', 'frank', 'Bach10') if CONFIG else None
    gset_base_dir      = os.path.join('/', 'storage', 'frank', 'GuitarSet') if CONFIG else None
    mstro_base_dir     = os.path.join('/', 'storage', 'frank', 'MAESTRO') if CONFIG else None
    swd_base_dir       = os.path.join('/', 'storage', 'frank', 'SWD') if CONFIG else None
    trios_base_dir     = os.path.join('/', 'storage', 'frank', 'TRIOS') if CONFIG else None

    # Initialize list to hold all training datasets
    all_train = list()

    if DEBUG:
        # Instantiate NSynth validation split for training
        nsynth_stems_train = NSynth(base_dir=nsynth_base_dir,
                                    splits=['valid'],
                                    n_tracks=200,
                                    midi_range=np.array([fmin, fmax]),
                                    sample_rate=sample_rate,
                                    cqt=model.hcqt,
                                    n_secs=n_secs,
                                    seed=seed)
        all_train.append(nsynth_stems_train)
    else:
        # Instantiate NSynth training split for training
        nsynth_stems_train = NSynth(base_dir=nsynth_base_dir,
                                    splits=['train'],
                                    midi_range=np.array([fmin, fmax]),
                                    sample_rate=sample_rate,
                                    cqt=model.hcqt,
                                    n_secs=n_secs,
                                    seed=seed)
        all_train.append(nsynth_stems_train)

    # Combine all training datasets
    all_train = ComboDataset(all_train)

    # Initialize a PyTorch dataloader
    loader = DataLoader(dataset=all_train,
                        batch_size=batch_size,
                        shuffle=True,
                        num_workers=n_workers,
                        pin_memory=True,
                        drop_last=True)

    # Determine the EQ tilt slope before training starts: eq_tilt_max_db (None by default) fixes
    # it directly, otherwise it is estimated from the NSynth training split (audio only, no pitch
    # labels used). Disabled entirely, including this computation, by default (use_eq_tilt=False).
    if use_eq_tilt:
        tilt_max_db, eq_tilt_stats = resolve_eq_tilt_max_db(
            eq_tilt_max_db,
            estimate_fn=lambda: estimate_eq_tilt_max_db(model, nsynth_stems_train, bins_per_octave, device))
        write_eq_tilt_apre(eq_tilt_stats, path=eq_tilt_apre_path(ex_name))
    else:
        tilt_max_db = 0.0

    # Instantiate NSynth validation split for validation
    nsynth_val = NSynth(base_dir=nsynth_base_dir,
                        splits=['valid'],
                        n_tracks=200,
                        midi_range=np.array([fmin, fmax]),
                        sample_rate=sample_rate,
                        cqt=model.hcqt,
                        seed=seed)

    # NOTE: URMP and Bach10 cannot be downloaded automatically, so they are skipped
    # (with a warning) until placed manually; this does not affect checkpoint selection,
    # which only depends on NSynth validation loss (see validation_criteria_set)
    def dataset_available(dataset_cls, base_dir):
        path = base_dir if base_dir is not None else os.path.join(constants.DEFAULT_LOCATION, dataset_cls.name())
        if not os.path.isdir(path):
            warnings.warn(f'Skipping {dataset_cls.name()} since it was not found at \'{path}\'...', RuntimeWarning)
        return os.path.isdir(path)

    urmp_available = dataset_available(URMP_Mixtures, urmp_base_dir)
    bch10_available = dataset_available(Bach10_Mixtures, bch10_base_dir)

    # Set the URMP validation set as was defined in the MT3 paper
    urmp_val_splits = ['01', '02', '12', '13', '24', '25', '31', '38', '39']
    # Instantiate URMP dataset mixtures for validation
    urmp_val = URMP_Mixtures(base_dir=urmp_base_dir,
                             splits=urmp_val_splits,
                             sample_rate=sample_rate,
                             cqt=model.hcqt,
                             seed=seed) if urmp_available else None

    # Instantiate NSynth testing split for evaluation
    nsynth_test = NSynth(base_dir=nsynth_base_dir,
                         splits=['test'],
                         sample_rate=sample_rate,
                         cqt=model.hcqt,
                         seed=seed)

    # Instantiate Bach10 dataset mixtures for evaluation
    bch10_test = Bach10_Mixtures(base_dir=bch10_base_dir,
                                 splits=None,
                                 sample_rate=sample_rate,
                                 cqt=model.hcqt,
                                 seed=seed) if bch10_available else None

    # Instantiate URMP dataset mixtures for evaluation
    urmp_test = URMP_Mixtures(base_dir=urmp_base_dir,
                              splits=None,
                              sample_rate=sample_rate,
                              cqt=model.hcqt,
                              seed=seed) if urmp_available else None

    # Instantiate TRIOS dataset for evaluation
    trios_test = TRIOS(base_dir=trios_base_dir,
                       splits=None,
                       sample_rate=sample_rate,
                       cqt=model.hcqt,
                       seed=seed)

    # Instantiate GuitarSet dataset for evaluation
    gset_test = GuitarSet(base_dir=gset_base_dir,
                          splits=None,
                          sample_rate=sample_rate,
                          cqt=model.hcqt,
                          seed=seed)

    # Add all validation datasets to a list
    # NOTE: Su excluded because the dataset's only official distribution page
    # (Li Su's Google Site) has required Google sign-in since at least 2022-12
    # and could not be obtained; training is unaffected since the checkpoint
    # selection criterion is NSynth validation loss only (see validation_criteria_set)
    validation_sets = [d for d in [nsynth_val, urmp_val, bch10_test, trios_test] if d is not None]

    # Add all evaluation datasets to a list
    evaluation_sets = [d for d in [nsynth_test, bch10_test, trios_test, urmp_test, gset_test] if d is not None]

    #################
    ## PREPARATION ##
    #################

    # Initialize an optimizer for the model parameters with differential learning rates
    optimizer = torch.optim.AdamW([{'params' : model.encoder_parameters(), 'lr' : learning_rates[0]},
                                   {'params' : model.decoder_parameters(), 'lr' : learning_rates[1]}])

    # Determine amount of batches in one epoch
    epoch_steps = len(loader)

    # Compute number of validation checkpoints corresponding to learning rate decay cooldown and window
    n_checkpoints_cooldown = math.ceil(n_epochs_cooldown * epoch_steps / checkpoint_interval)
    n_checkpoints_decay = math.ceil(n_epochs_decay * epoch_steps / checkpoint_interval)

    if n_epochs_early_stop is not None:
        # Compute number of validation checkpoints corresponding to early stopping window
        n_checkpoints_early_stop = math.ceil(n_epochs_early_stop * epoch_steps / checkpoint_interval)
    else:
        # Early stopping is disabled
        n_checkpoints_early_stop = None

    # Warmup global learning rate over a fixed number of steps according to a cosine function
    warmup_scheduler = CosineWarmup(optimizer, n_steps=n_epochs_warmup * epoch_steps)

    # Decay global learning rate by a factor of 1/2 after validation performance has plateaued
    decay_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                                 mode='max' if validation_criteria_maximize else 'min',
                                                                 factor=0.5,
                                                                 patience=n_checkpoints_decay,
                                                                 threshold=2E-3,
                                                                 cooldown=n_checkpoints_cooldown)

    # Enable anomaly detection to debug any NaNs (can increase overhead)
    #torch.autograd.set_detect_anomaly(True)

    # Enable cuDNN auto-tuner to optimize CUDA kernel (might improve
    # performance, but adds initial overhead to find the best kernel)
    cudnn_benchmarking = False

    if cudnn_benchmarking:
        # Enable benchmarking prior to training
        torch.backends.cudnn.benchmark = True

    # Construct the path to the directory for saving models
    log_dir = os.path.join(root_dir, 'models')

    # Initialize a writer to log results
    writer = SummaryWriter(log_dir)

    # Number of batches that have been processed
    batch_count = 0

    # Keep track of the model with the best validation results
    best_model_checkpoint = None

    # Keep track of the best model's results for comparison
    best_results = None

    # Counter for number of checkpoints since previous best results
    n_checkpoints_elapsed = 0

    # Flag to indicate early stopping criteria has been met
    early_stop_criteria = False

    #################
    ## TIMBRE LOSS ##
    #################

    # Number of random points to sample per octave
    points_per_octave = 2

    # Infer the number of bins per semitone
    bins_per_semitone = bins_per_octave / 12

    # Determine semitone span of frequency support
    semitone_span = model.hcqt.midi_freqs.max() - model.hcqt.midi_freqs.min()

    # Determine how many bins are represented across all harmonics
    n_psuedo_bins = (bins_per_semitone * semitone_span).round()

    # Determine how many octaves have been covered
    n_octaves = int(math.ceil(n_psuedo_bins / bins_per_octave))

    # Calculate number of cut/boost points to sample
    n_points = 1 + points_per_octave * n_octaves

    # Standard deviation of boost/cut
    std_dev = 0.10

    # Set keyword arguments for random equalization
    random_kwargs = {
        'n_points' : n_points,
        'std_dev' : std_dev
    }

    # Set equalization type and corresponding parameter values (eq_type='gaussian', the default,
    # reproduces the original equalization exactly; see research/impl/imp23_b3_parabolic_eq.md)
    eq_fn, eq_kwargs = select_eq_fn(eq_type, eq_pointiness, bins_per_octave)

    ####################
    ## GEOMETRIC LOSS ##
    ####################

    # Determine training sequence length in frames
    n_frames = int(n_secs * sample_rate / hop_length)

    # Define maximum time and frequency shift
    max_shift_v = 2 * bins_per_octave
    max_shift_h = n_frames // 4

    # Maximum rate by which audio can be sped up or slowed down
    max_stretch_factor = 2

    # Set keyword arguments for geometric transformations
    gm_kwargs = {
        'max_shift_v' : max_shift_v,
        'max_shift_h' : max_shift_h,
        'max_stretch_factor' : max_stretch_factor
    }

    ################
    ## NOISE LOSS ##
    ################

    # Set keyword arguments for additive noise (signal-to-noise ratio in dB)
    ns_kwargs = {
        'min_snr' : 10,
        'max_snr' : 40
    }

    ##################
    ## VIBRATO LOSS ##
    ##################

    # Number of frames per second of audio
    frame_rate = sample_rate / hop_length

    # Set keyword arguments for time-varying frequency shifts
    vb_kwargs = {
        # Maximum deviation of half a semitone
        'max_depth' : 0.5 * bins_per_semitone,
        # Modulation rate between 3 and 8 Hz
        'min_rate' : 3 / frame_rate,
        'max_rate' : 8 / frame_rate
    }

    ##################
    ## MIXTURE LOSS ##
    ##################

    # Set keyword arguments for mixtures of batch entries
    mx_kwargs = {
        'max_sources' : 3,
        'max_attenuation' : 12,
        'max_delay_frac' : mixture_shift,
        'hop_length' : hop_length,
        'clean_target' : use_clean_target,
        'residual_target' : use_residual_target,
        'sample_rate' : sample_rate
    }

    ##############################
    ## TRAINING/VALIDATION LOOP ##
    ##############################

    # Loop through epochs
    for i in range(max_epochs):
        # Loop through batches of audio
        for data in tqdm(loader, desc=f'Epoch {i + 1}'):
            # Increment the batch counter
            batch_count += 1

            # Select the scaling factors for the loss terms of this iteration
            active = multipliers_early if batch_count <= n_iterations_early else multipliers

            if warmup_scheduler.is_active():
                # Step the learning rate warmup scheduler
                warmup_scheduler.step()

            # Extract audio and add to appropriate device
            audio = data[constants.KEY_AUDIO].to(device)

            # Log the current learning rates for this batch
            writer.add_scalar('train/loss/learning_rate/encoder', optimizer.param_groups[0]['lr'], batch_count)
            writer.add_scalar('train/loss/learning_rate/decoder', optimizer.param_groups[1]['lr'], batch_count)

            # Compute full set of spectral features
            features = model.get_all_features(audio)

            # Extract relevant feature sets
            features_db   = features['db']
            features_db_1 = features['db_1']
            features_db_h = features['db_h']

            # NOTE (imp48_own_floornoisyor10): support/harmonic/sparsity/timbre/geometric are kept
            # unconditional below even when their multipliers are all 0 (e.g. imp48's own-loss-only
            # run), rather than gated like the optional losses; this keeps the per-batch log scalars
            # identical to existing runs and avoids a second behavioral change beyond the
            # floor_noisy_or10_in_validation flag, at the cost of some wasted compute in that case.
            with torch.autocast(device_type=f'cuda'):
                # Process features to obtain logits
                logits, _, losses = model(features_db)
                # Convert to (implicit) pitch salience activations
                estimate = torch.sigmoid(logits)

                # Compute support loss w.r.t. first harmonic for the batch
                support_loss = compute_support_loss(logits, features_db_1)
                # Log the support loss for this batch
                writer.add_scalar('train/loss/support', support_loss.item(), batch_count)

                # Compute harmonic loss w.r.t. weighted harmonic sum for the batch
                harmonic_loss = compute_harmonic_loss(logits, features_db_h)
                # Log the harmonic loss for this batch
                writer.add_scalar('train/loss/harmonic', harmonic_loss.item(), batch_count)

                # Compute sparsity loss for the batch
                sparsity_loss = compute_sparsity_loss(estimate)
                # Log the sparsity loss for this batch
                writer.add_scalar('train/loss/sparsity', sparsity_loss.item(), batch_count)

                # Compute timbre-invariance loss for the batch
                timbre_loss = compute_timbre_loss(model, features_db, logits, eq_fn, detach=detach_targets,
                                                  use_eq_tilt=use_eq_tilt, tilt_max_db=tilt_max_db, **eq_kwargs)
                # Log the timbre-invariance loss for this batch
                writer.add_scalar('train/loss/timbre', timbre_loss.item(), batch_count)

                # Compute geometric-invariance loss for the batch
                geometric_loss = compute_geometric_loss(model, features_db, logits, detach=detach_targets, **gm_kwargs)
                # Log the geometric-invariance loss for this batch
                writer.add_scalar('train/loss/geometric', geometric_loss.item(), batch_count)

                # Extract ground-truth pitch salience activations
                psuedo_ground_truth = data[constants.KEY_GROUND_TRUTH].to(device)
                # Compute supervised BCE loss for the batch
                supervised_loss = compute_supervised_loss(logits, psuedo_ground_truth)
                # Log the supervised BCE loss for this batch
                writer.add_scalar('train/loss/supervised', supervised_loss.item(), batch_count)

                # Compute the total loss for this batch
                total_loss = active['support'] * support_loss + \
                             active['harmonic'] * harmonic_loss + \
                             active['sparsity'] * sparsity_loss + \
                             active['timbre'] * timbre_loss + \
                             active['geometric'] * geometric_loss + \
                             active['supervised'] * supervised_loss

                if use_mixed_input:
                    # Build multi-pitch mixtures of batch entries and run the five existing
                    # single-source objectives on them too (no mixture-consistency target)
                    mixed_input_losses = compute_mixed_input_losses(model, audio, eq_fn, eq_kwargs, gm_kwargs,
                                                                     mx_kwargs, n_frames, detach_targets=detach_targets,
                                                                     use_eq_tilt=use_eq_tilt, tilt_max_db=tilt_max_db)

                    for loss_name, loss_val in mixed_input_losses.items():
                        # Log each mixture-input loss for this batch
                        writer.add_scalar(f'train/loss/{loss_name}_mix', loss_val.item(), batch_count)

                    # Add the mixture-input losses to the total loss, using the same multipliers as the
                    # single-source objectives (no separate multiplier for the mixture-input losses)
                    total_loss += sum(active[loss_name] * loss_val for loss_name, loss_val in mixed_input_losses.items())

                if active['overtone']:
                    # Compute overtone loss for the batch
                    overtone_loss = compute_overtone_loss(estimate, bins_per_octave)
                    # Log the overtone loss for this batch
                    writer.add_scalar('train/loss/overtone', overtone_loss.item(), batch_count)
                    # Add the overtone loss to the total loss
                    total_loss += active['overtone'] * overtone_loss

                if active['smoothness']:
                    # Compute temporal smoothness loss for the batch
                    smoothness_loss = compute_smoothness_loss(estimate)
                    # Log the temporal smoothness loss for this batch
                    writer.add_scalar('train/loss/smoothness', smoothness_loss.item(), batch_count)
                    # Add the temporal smoothness loss to the total loss
                    total_loss += active['smoothness'] * smoothness_loss

                if active['noise']:
                    # Compute noise-invariance loss for the batch
                    noise_loss = compute_noise_loss(model, audio, logits, detach=detach_targets, **ns_kwargs)
                    # Log the noise-invariance loss for this batch
                    writer.add_scalar('train/loss/noise', noise_loss.item(), batch_count)
                    # Add the noise-invariance loss to the total loss
                    total_loss += active['noise'] * noise_loss

                if active['vibrato']:
                    # Compute vibrato-equivariance loss for the batch
                    vibrato_loss = compute_vibrato_loss(model, features_db, logits, detach=detach_targets, **vb_kwargs)
                    # Log the vibrato-equivariance loss for this batch
                    writer.add_scalar('train/loss/vibrato', vibrato_loss.item(), batch_count)
                    # Add the vibrato-equivariance loss to the total loss
                    total_loss += active['vibrato'] * vibrato_loss

                if active['mixture']:
                    # Compute mixture-consistency loss for the batch
                    mixture_loss = compute_mixture_loss(model, audio, logits,
                                                        ground_truth=psuedo_ground_truth if use_label_mixture else None,
                                                        **mx_kwargs)
                    # Log the mixture-consistency loss for this batch
                    writer.add_scalar('train/loss/mixture', mixture_loss.item(), batch_count)
                    # Add the mixture-consistency loss to the total loss
                    total_loss += active['mixture'] * mixture_loss

                if active['distill'] and len(teacher_models):
                    with torch.no_grad():
                        # Average the (frozen) teachers' sigmoid activations to form the distillation target
                        teacher_target = torch.stack([torch.sigmoid(teacher(features_db)[0])
                                                      for teacher in teacher_models]).mean(dim=0)
                    # Compute self-distillation BCE loss of the student w.r.t. the averaged teacher target
                    distill_loss = compute_supervised_loss(logits, teacher_target)
                    # Log the self-distillation loss for this batch
                    writer.add_scalar('train/loss/distill', distill_loss.item(), batch_count)
                    # Add the self-distillation loss to the total loss
                    total_loss += active['distill'] * distill_loss

                if active['floor_explain10']:
                    # Compute the losslab floor_explain10 loss for the batch (see
                    # research/impl/imp45_b3_eqtilt_a47_floorexplain10.md); not added to the
                    # validation loss used for checkpoint selection (see evaluate.py)
                    floor_explain10_loss = compute_floor_explain10_loss(estimate, features_db_1, bins_per_octave)
                    # Log the floor_explain10 loss for this batch
                    writer.add_scalar('train/loss/floor_explain10', floor_explain10_loss.item(), batch_count)
                    # Add the floor_explain10 loss to the total loss
                    total_loss += active['floor_explain10'] * floor_explain10_loss

                if active['floor_noisy_or10']:
                    # Compute the losslab floor_noisy_or10 loss for the batch (see
                    # research/impl/imp47_b3_eqtilt_a47_floornoisyor10.md); not added to the
                    # validation loss used for checkpoint selection (see evaluate.py)
                    floor_noisy_or10_loss = compute_floor_noisy_or10_loss(estimate, features_db_1, bins_per_octave)
                    # Log the floor_noisy_or10 loss for this batch
                    writer.add_scalar('train/loss/floor_noisy_or10', floor_noisy_or10_loss.item(), batch_count)
                    # Add the floor_noisy_or10 loss to the total loss
                    total_loss += active['floor_noisy_or10'] * floor_noisy_or10_loss

                if active['floor_noisy_or10_focal']:
                    # Compute the losslab floor_noisy_or10_focal loss for the batch (see
                    # research/impl/imp50_own_floornoisyor10focal.md); not added to the
                    # validation loss used for checkpoint selection (see evaluate.py)
                    floor_noisy_or10_focal_loss = compute_floor_noisy_or10_focal_loss(estimate, features_db_1, bins_per_octave)
                    # Log the floor_noisy_or10_focal loss for this batch
                    writer.add_scalar('train/loss/floor_noisy_or10_focal', floor_noisy_or10_focal_loss.item(), batch_count)
                    # Add the floor_noisy_or10_focal loss to the total loss
                    total_loss += active['floor_noisy_or10_focal'] * floor_noisy_or10_focal_loss

                if active['hpss_explain10']:
                    # Compute the losslab hpss_explain10 loss for the batch (see
                    # research/impl/imp49_b3_eqtilt_a47_hpssexplain10.md); not added to the
                    # validation loss used for checkpoint selection (see evaluate.py)
                    hpss_explain10_loss = compute_hpss_explain10_loss(estimate, features_db_1, bins_per_octave)
                    # Log the hpss_explain10 loss for this batch
                    writer.add_scalar('train/loss/hpss_explain10', hpss_explain10_loss.item(), batch_count)
                    # Add the hpss_explain10 loss to the total loss
                    total_loss += active['hpss_explain10'] * hpss_explain10_loss

                if active['mix_noisy_or10']:
                    # Compute the losslab mix_noisy_or10 loss for the batch (see
                    # research/impl/imp52_own_mixnoisyor10.md); checkpoint selection is handled
                    # separately in evaluate.py (mix_noisy_or10_in_validation)
                    mix_noisy_or10_loss = compute_mix_noisy_or10_loss(model, audio, bins_per_octave)
                    # Log the mix_noisy_or10 loss for this batch
                    writer.add_scalar('train/loss/mix_noisy_or10', mix_noisy_or10_loss.item(), batch_count)
                    # Add the mix_noisy_or10 loss to the total loss
                    total_loss += active['mix_noisy_or10'] * mix_noisy_or10_loss

                if active['mix3_noisy_or10']:
                    # Compute the losslab mix3_noisy_or10 loss for the batch (see
                    # research/impl/imp53_own_mix3noisyor10.md); checkpoint selection is handled
                    # separately in evaluate.py (mix3_noisy_or10_in_validation)
                    mix3_noisy_or10_loss = compute_mix3_noisy_or10_loss(model, audio, bins_per_octave)
                    # Log the mix3_noisy_or10 loss for this batch
                    writer.add_scalar('train/loss/mix3_noisy_or10', mix3_noisy_or10_loss.item(), batch_count)
                    # Add the mix3_noisy_or10 loss to the total loss
                    total_loss += active['mix3_noisy_or10'] * mix3_noisy_or10_loss

                if active['mix_noisy_or_skip2']:
                    # Compute the losslab mix_noisy_or_skip2 loss for the batch (see
                    # research/impl/imp54_own_mixnoisyorskip2.md); checkpoint selection is handled
                    # separately in evaluate.py (mix_noisy_or_skip2_in_validation)
                    mix_noisy_or_skip2_loss = compute_mix_noisy_or_skip2_loss(model, audio, bins_per_octave)
                    # Log the mix_noisy_or_skip2 loss for this batch
                    writer.add_scalar('train/loss/mix_noisy_or_skip2', mix_noisy_or_skip2_loss.item(), batch_count)
                    # Add the mix_noisy_or_skip2 loss to the total loss
                    total_loss += active['mix_noisy_or_skip2'] * mix_noisy_or_skip2_loss

                if active['mix_octave_noisy_or10']:
                    # Compute the losslab mix_octave_noisy_or10 loss for the batch (see
                    # research/impl/imp55_own_mixoctavenoisyor10.md); checkpoint selection is
                    # handled separately in evaluate.py (mix_octave_noisy_or10_in_validation)
                    mix_octave_noisy_or10_loss = compute_mix_octave_noisy_or10_loss(model, audio, bins_per_octave)
                    # Log the mix_octave_noisy_or10 loss for this batch
                    writer.add_scalar('train/loss/mix_octave_noisy_or10', mix_octave_noisy_or10_loss.item(), batch_count)
                    # Add the mix_octave_noisy_or10 loss to the total loss
                    total_loss += active['mix_octave_noisy_or10'] * mix_octave_noisy_or10_loss

                if active['hpss_noisy_or10']:
                    # Compute the losslab hpss_noisy_or10 loss for the batch (see
                    # research/impl/imp51_own_hpssnoisyor10.md); checkpoint selection is handled
                    # separately in evaluate.py (hpss_noisy_or10_in_validation)
                    hpss_noisy_or10_loss = compute_hpss_noisy_or10_loss(estimate, features_db_1, bins_per_octave)
                    # Log the hpss_noisy_or10 loss for this batch
                    writer.add_scalar('train/loss/hpss_noisy_or10', hpss_noisy_or10_loss.item(), batch_count)
                    # Add the hpss_noisy_or10 loss to the total loss
                    total_loss += active['hpss_noisy_or10'] * hpss_noisy_or10_loss

                for key_loss, val_loss in losses.items():
                    # Log the model loss for this batch
                    writer.add_scalar(f'train/loss/{key_loss}', val_loss.item(), batch_count)
                    # Add the model loss to the total loss
                    total_loss += active.get(key_loss, 1) * val_loss

                # Log the total loss for this batch
                writer.add_scalar('train/loss/total', total_loss.item(), batch_count)

                # Zero the accumulated gradients
                optimizer.zero_grad()
                # Compute gradients using total loss
                total_loss.backward()

                # Compute the average gradient norm across the encoder
                avg_norm_encoder = average_gradient_norms(model.encoder)
                # Log the average gradient norm of the encoder for this batch
                writer.add_scalar('train/avg_norm/encoder', avg_norm_encoder, batch_count)
                # Determine the maximum gradient norm across encoder
                max_norm_encoder = get_max_gradient_norm(model.encoder)
                # Log the maximum gradient norm of the encoder for this batch
                writer.add_scalar('train/max_norm/encoder', max_norm_encoder, batch_count)

                # Compute the average gradient norm across the decoder
                avg_norm_decoder = average_gradient_norms(model.decoder)
                # Log the average gradient norm of the decoder for this batch
                writer.add_scalar('train/avg_norm/decoder', avg_norm_decoder, batch_count)
                # Determine the maximum gradient norm across decoder
                max_norm_decoder = get_max_gradient_norm(model.decoder)
                # Log the maximum gradient norm of the decoder for this batch
                writer.add_scalar('train/max_norm/decoder', max_norm_decoder, batch_count)

                # Apply gradient clipping for training stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10)

                # Perform an optimization step
                optimizer.step()

            if batch_count % checkpoint_interval == 0:
                # Construct a path to save the model checkpoint
                model_path = os.path.join(log_dir, f'model-{batch_count}.pt')
                # Save model checkpoint
                model.save(model_path)

                if cudnn_benchmarking:
                    # Disable benchmarking prior to validation
                    torch.backends.cudnn.benchmark = False

                # Initialize dictionary to hold all validation results
                validation_results = dict()

                for val_set in validation_sets:
                    if val_set.name() != validation_criteria_set and \
                            batch_count % (validation_stride * checkpoint_interval):
                        # Only validate on criteria set for this checkpoint
                        continue

                    # Validate the model checkpoint on each validation dataset
                    validation_results[val_set.name()] = evaluate(model=model,
                                                                  eval_set=val_set,
                                                                  multipliers=multipliers,
                                                                  writer=writer,
                                                                  i=batch_count,
                                                                  device=device,
                                                                  eq_fn=eq_fn,
                                                                  eq_kwargs=eq_kwargs,
                                                                  gm_kwargs=gm_kwargs,
                                                                  ns_kwargs=ns_kwargs,
                                                                  vb_kwargs=vb_kwargs,
                                                                  floor_noisy_or10_in_validation=floor_noisy_or10_in_validation,
                                                                  floor_noisy_or10_focal_in_validation=floor_noisy_or10_focal_in_validation,
                                                                  mix_noisy_or10_in_validation=mix_noisy_or10_in_validation,
                                                                  mix3_noisy_or10_in_validation=mix3_noisy_or10_in_validation,
                                                                  mix_noisy_or_skip2_in_validation=mix_noisy_or_skip2_in_validation,
                                                                  mix_octave_noisy_or10_in_validation=mix_octave_noisy_or10_in_validation,
                                                                  hpss_noisy_or10_in_validation=hpss_noisy_or10_in_validation)

                # Make sure model is on correct device and switch to training mode
                model = model.to(device)
                model.train()

                if cudnn_benchmarking:
                    # Re-enable benchmarking after validation
                    torch.backends.cudnn.benchmark = True

                if decay_scheduler.patience and not warmup_scheduler.is_active() and i >= n_epochs_late_start:
                    # Step the learning rate decay scheduler by logging the validation metric for the checkpoint
                    decay_scheduler.step(validation_results[validation_criteria_set][validation_criteria_metric])

                # Extract the result on the specified metric from the validation results for comparison
                current_score = validation_results[validation_criteria_set][validation_criteria_metric]

                if best_results is not None:
                    # Extract the currently tracked best result on the specified metric for comparison
                    best_score = best_results[validation_criteria_set][validation_criteria_metric]

                if best_results is None or \
                        (validation_criteria_maximize and current_score > best_score) or \
                        (not validation_criteria_maximize and current_score < best_score):
                    print(f'New best at {batch_count} iterations...')

                    # Set current checkpoint as best
                    best_model_checkpoint = batch_count
                    # Update best results
                    best_results = validation_results
                    # Reset number of checkpoints
                    n_checkpoints_elapsed = 0
                else:
                    # Increment number of checkpoints
                    n_checkpoints_elapsed += 1

                if n_checkpoints_early_stop is not None and n_checkpoints_elapsed >= n_checkpoints_early_stop:
                    # Early stop criteria has been reached
                    early_stop_criteria = True

                    break

        if early_stop_criteria:
            # Stop training
            break

    print(f'Achieved best results at {best_model_checkpoint} iterations...')

    for val_set in validation_sets:
        if val_set.name() not in best_results:
            # Dataset was not validated at the best checkpoint
            continue

        # Log the results at the best checkpoint for each validation dataset in metrics.json
        ex.log_scalar(f'Validation Results ({val_set.name()})', best_results[val_set.name()], best_model_checkpoint)

    ################
    ## EVALUATION ##
    ################

    # Construct a path to the best model checkpoint
    best_model_path = os.path.join(log_dir, f'model-{best_model_checkpoint}.pt')
    # Load best model and make sure it is in evaluation mode
    best_model = SS_MPE.load(best_model_path, device=device)
    best_model.eval()

    if cudnn_benchmarking:
        # Disable benchmarking prior to evaluation
        torch.backends.cudnn.benchmark = False

    for eval_set in evaluation_sets:
        # Evaluate the model using testing split
        final_results = evaluate(model=best_model,
                                 eval_set=eval_set,
                                 multipliers=multipliers,
                                 device=device,
                                 eq_fn=eq_fn,
                                 eq_kwargs=eq_kwargs,
                                 gm_kwargs=gm_kwargs,
                                 ns_kwargs=ns_kwargs,
                                 vb_kwargs=vb_kwargs,
                                 floor_noisy_or10_in_validation=floor_noisy_or10_in_validation,
                                 floor_noisy_or10_focal_in_validation=floor_noisy_or10_focal_in_validation,
                                 mix_noisy_or10_in_validation=mix_noisy_or10_in_validation,
                                 mix3_noisy_or10_in_validation=mix3_noisy_or10_in_validation,
                                 mix_noisy_or_skip2_in_validation=mix_noisy_or_skip2_in_validation,
                                 mix_octave_noisy_or10_in_validation=mix_octave_noisy_or10_in_validation,
                                 hpss_noisy_or10_in_validation=hpss_noisy_or10_in_validation)

        # Log the evaluation results for this dataset in metrics.json
        ex.log_scalar(f'Evaluation Results ({eval_set.name()})', final_results, best_model_checkpoint)
