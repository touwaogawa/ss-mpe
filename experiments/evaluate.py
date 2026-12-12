# Author: Frank Cwitkowitz <fcwitkow@ur.rochester.edu>

# My imports
from timbre_trap.datasets import NoteDataset
from ss_mpe.framework.objectives import *
from timbre_trap.utils import *

# Regular imports
import librosa
import torch

# Fixed seed for the mix_noisy_or10_in_validation mixture gain generator (see
# research/impl/imp52_own_mixnoisyor10.md), so the same mixtures are reused across checkpoints
MIX_NOISY_OR10_VAL_SEED = 52

# Fixed seed for the mix3_noisy_or10_in_validation mixture gain/third-source generator (see
# research/impl/imp53_own_mix3noisyor10.md), so the same mixtures are reused across checkpoints
MIX3_NOISY_OR10_VAL_SEED = 53

# Fixed seed for the mix_noisy_or_skip2_in_validation mixture gain generator (see
# research/impl/imp54_own_mixnoisyorskip2.md), so the same mixtures are reused across checkpoints
MIX_NOISY_OR_SKIP2_VAL_SEED = 54

# Fixed seed for the mix_octave_noisy_or10_in_validation mixture gain/octave-coin generator (see
# research/impl/imp55_own_mixoctavenoisyor10.md), so the same mixtures are reused across checkpoints
MIX_OCTAVE_NOISY_OR10_VAL_SEED = 55


def evaluate(model, eval_set, multipliers, writer=None, i=0, device='cpu', eq_fn=None, eq_kwargs={}, gm_kwargs={},
             ns_kwargs={}, vb_kwargs={}, floor_noisy_or10_in_validation=False, floor_noisy_or10_focal_in_validation=False,
             mix_noisy_or10_in_validation=False, mix3_noisy_or10_in_validation=False, mix_noisy_or_skip2_in_validation=False,
             hpss_noisy_or10_in_validation=False, mix_octave_noisy_or10_in_validation=False):
    # Initialize a new evaluator for the dataset
    evaluator = MultipitchEvaluator()

    # Add model to selected device and switch to evaluation mode
    model = model.to(device)
    model.eval()

    # Previous track's audio, paired with the current track's audio to form the two-source mixture
    # for mix_noisy_or10 (a single track cannot be mixed with itself); fixed-seed generator so the
    # same pairing/gain is reused across checkpoints
    prev_audio = None
    mix_noisy_or10_gen = torch.Generator().manual_seed(MIX_NOISY_OR10_VAL_SEED)

    # Fixed-seed generator for mix3_noisy_or10 (reuses the same prev_audio pairing as
    # mix_noisy_or10 above; the batch of 2 is below the minimum of 3 entries needed for a third
    # source, so this always evaluates the two-source case), so the same mixtures are reused across
    # checkpoints
    mix3_noisy_or10_gen = torch.Generator().manual_seed(MIX3_NOISY_OR10_VAL_SEED)

    # Fixed-seed generator for mix_noisy_or_skip2 (reuses the same prev_audio pairing as
    # mix_noisy_or10 above), so the same mixtures are reused across checkpoints
    mix_noisy_or_skip2_gen = torch.Generator().manual_seed(MIX_NOISY_OR_SKIP2_VAL_SEED)

    # Fixed-seed generator for mix_octave_noisy_or10 (reuses the same prev_audio pairing as
    # mix_noisy_or10 above), so the same mixtures are reused across checkpoints
    mix_octave_noisy_or10_gen = torch.Generator().manual_seed(MIX_OCTAVE_NOISY_OR10_VAL_SEED)

    with torch.no_grad():
        # Loop through tracks
        for data in eval_set:
            # Determine which track is being processed
            track = data[constants.KEY_TRACK]
            # Extract audio and add to the appropriate device
            audio = data[constants.KEY_AUDIO].to(device).unsqueeze(0)
            # Extract ground-truth targets as a Tensor
            ground_truth = torch.Tensor(data[constants.KEY_GROUND_TRUTH])

            if isinstance(eval_set, NoteDataset):
                # Extract frame times of ground-truth targets as reference
                times_ref = data[constants.KEY_TIMES]
                # Obtain the ground-truth note annotations
                pitches, intervals = eval_set.get_ground_truth(track)
                # Convert note pitches to Hertz
                pitches = librosa.midi_to_hz(pitches)
                # Convert the note annotations to multi-pitch annotations
                multi_pitch_ref = eval_set.notes_to_multi_pitch(pitches, intervals, times_ref)
            else:
                # Obtain the ground-truth multi-pitch annotations
                times_ref, multi_pitch_ref = eval_set.get_ground_truth(track)

            # Compute full set of spectral features
            features = model.get_all_features(audio)

            # Extract relevant feature sets
            features_db   = features['db']
            features_db_1 = features['db_1']
            features_db_h = features['db_h']

            # Process features to obtain logits
            logits, _, losses = model(features_db)
            # Convert to (implicit) pitch salience activations
            transcription = torch.sigmoid(logits)

            # Determine the times associated with predictions
            times_est = model.hcqt.get_times(model.hcqt.get_expected_frames(audio.size(-1)))
            # Perform peak-picking and thresholding on the activations
            activations = threshold(filter_non_peaks(to_array(transcription)), 0.5).squeeze(0)

            # Convert the activations to frame-level multi-pitch estimates
            multi_pitch_est = eval_set.activations_to_multi_pitch(activations, model.hcqt.get_midi_freqs())

            # Compute results for this track using mir_eval multi-pitch metrics
            results = evaluator.evaluate(times_est, multi_pitch_est, times_ref, multi_pitch_ref)
            # Store the computed results
            evaluator.append_results(results)

            # Compute support loss w.r.t. first harmonic for the track
            support_loss = compute_support_loss(logits, features_db_1)
            # Compute harmonic loss w.r.t. weighted harmonic sum for the track
            harmonic_loss = compute_harmonic_loss(logits, features_db_h)
            # Compute sparsity loss for the track
            sparsity_loss = compute_sparsity_loss(transcription)
            # Compute supervised BCE loss for the batch
            supervised_loss = compute_supervised_loss(logits, ground_truth.to(device).unsqueeze(0))

            # Compute the total loss for the track
            total_loss = multipliers['support'] * support_loss + \
                         multipliers['harmonic'] * harmonic_loss + \
                         multipliers['sparsity'] * sparsity_loss + \
                         multipliers['supervised'] * supervised_loss

            if eq_fn is not None:
                # Compute timbre loss for the track using specified equalization
                timbre_loss = compute_timbre_loss(model, features_db, logits, eq_fn, **eq_kwargs)
                # Store the timbre loss for the track
                evaluator.append_results({'loss/timbre' : timbre_loss.item()})
                # Add the timbre loss to the total loss
                total_loss += multipliers['timbre'] * timbre_loss

            # Compute geometric loss for the track
            geometric_loss = compute_geometric_loss(model, features_db, logits, **gm_kwargs)
            # Store the geometric loss for the track
            evaluator.append_results({'loss/geometric' : geometric_loss.item()})
            # Add the geometric loss to the total loss
            total_loss += multipliers['geometric'] * geometric_loss

            # Compute the losslab floor_noisy_or10 loss for the track (see
            # research/impl/imp48_own_floornoisyor10.md); always recorded, but only added to the
            # validation loss used for checkpoint selection when floor_noisy_or10_in_validation is True
            floor_noisy_or10_loss = compute_floor_noisy_or10_loss(transcription, features_db_1, model.hcqt.bins_per_octave)
            # Store the floor_noisy_or10 loss for the track
            evaluator.append_results({'loss/floor_noisy_or10' : floor_noisy_or10_loss.item()})

            if floor_noisy_or10_in_validation:
                # Add the floor_noisy_or10 loss to the validation loss used for checkpoint selection
                total_loss += multipliers.get('floor_noisy_or10', 0) * floor_noisy_or10_loss

            # Compute the losslab floor_noisy_or10_focal loss for the track (see
            # research/impl/imp50_own_floornoisyor10focal.md); always recorded, but only added to
            # the validation loss used for checkpoint selection when
            # floor_noisy_or10_focal_in_validation is True
            floor_noisy_or10_focal_loss = compute_floor_noisy_or10_focal_loss(transcription, features_db_1, model.hcqt.bins_per_octave)
            # Store the floor_noisy_or10_focal loss for the track
            evaluator.append_results({'loss/floor_noisy_or10_focal' : floor_noisy_or10_focal_loss.item()})

            if floor_noisy_or10_focal_in_validation:
                # Add the floor_noisy_or10_focal loss to the validation loss used for checkpoint selection
                total_loss += multipliers.get('floor_noisy_or10_focal', 0) * floor_noisy_or10_focal_loss

            # Compute the losslab hpss_noisy_or10 loss for the track (see
            # research/impl/imp51_own_hpssnoisyor10.md); always recorded, but only added to the
            # validation loss used for checkpoint selection when hpss_noisy_or10_in_validation is True
            hpss_noisy_or10_loss = compute_hpss_noisy_or10_loss(transcription, features_db_1, model.hcqt.bins_per_octave)
            # Store the hpss_noisy_or10 loss for the track
            evaluator.append_results({'loss/hpss_noisy_or10' : hpss_noisy_or10_loss.item()})

            if hpss_noisy_or10_in_validation:
                # Add the hpss_noisy_or10 loss to the validation loss used for checkpoint selection
                total_loss += multipliers.get('hpss_noisy_or10', 0) * hpss_noisy_or10_loss

            # NOTE: mixture loss requires multiple tracks, so it is not represented in the validation loss

            if prev_audio is not None and prev_audio.shape == audio.shape:
                # Compute the losslab mix_noisy_or10 loss for the track, paired with the previous
                # track's (same-shape) audio to form a two-source mixture (see
                # research/impl/imp52_own_mixnoisyor10.md); always recorded when a same-shape pair
                # is available, but only added to the validation loss used for checkpoint selection
                # when mix_noisy_or10_in_validation is True. Datasets whose tracks have a fixed
                # duration (e.g. NSynth) pair on (almost) every track; tracks of differing duration
                # (e.g. full-length evaluation sets) are simply skipped for this loss.
                mix_noisy_or10_loss = compute_mix_noisy_or10_loss(model, torch.cat([prev_audio, audio], dim=0),
                                                                  model.hcqt.bins_per_octave, generator=mix_noisy_or10_gen)
                # Store the mix_noisy_or10 loss for the track
                evaluator.append_results({'loss/mix_noisy_or10' : mix_noisy_or10_loss.item()})

                if mix_noisy_or10_in_validation:
                    # Add the mix_noisy_or10 loss to the validation loss used for checkpoint selection
                    total_loss += multipliers.get('mix_noisy_or10', 0) * mix_noisy_or10_loss

                # Compute the losslab mix3_noisy_or10 loss for the track, paired with the previous
                # track's (same-shape) audio to form a two-source mixture (see
                # research/impl/imp53_own_mix3noisyor10.md); always recorded when a same-shape pair
                # is available, but only added to the validation loss used for checkpoint selection
                # when mix3_noisy_or10_in_validation is True. The batch of 2 never reaches the
                # minimum of 3 entries needed for a third source, so this always evaluates the
                # two-source case.
                mix3_noisy_or10_loss = compute_mix3_noisy_or10_loss(model, torch.cat([prev_audio, audio], dim=0),
                                                                    model.hcqt.bins_per_octave, generator=mix3_noisy_or10_gen)
                # Store the mix3_noisy_or10 loss for the track
                evaluator.append_results({'loss/mix3_noisy_or10' : mix3_noisy_or10_loss.item()})

                if mix3_noisy_or10_in_validation:
                    # Add the mix3_noisy_or10 loss to the validation loss used for checkpoint selection
                    total_loss += multipliers.get('mix3_noisy_or10', 0) * mix3_noisy_or10_loss

                # Compute the losslab mix_noisy_or_skip2 loss for the track, paired with the
                # previous track's (same-shape) audio to form a two-source mixture (see
                # research/impl/imp54_own_mixnoisyorskip2.md); always recorded when a same-shape
                # pair is available, but only added to the validation loss used for checkpoint
                # selection when mix_noisy_or_skip2_in_validation is True.
                mix_noisy_or_skip2_loss = compute_mix_noisy_or_skip2_loss(model, torch.cat([prev_audio, audio], dim=0),
                                                                          model.hcqt.bins_per_octave, generator=mix_noisy_or_skip2_gen)
                # Store the mix_noisy_or_skip2 loss for the track
                evaluator.append_results({'loss/mix_noisy_or_skip2' : mix_noisy_or_skip2_loss.item()})

                if mix_noisy_or_skip2_in_validation:
                    # Add the mix_noisy_or_skip2 loss to the validation loss used for checkpoint selection
                    total_loss += multipliers.get('mix_noisy_or_skip2', 0) * mix_noisy_or_skip2_loss

                # Compute the losslab mix_octave_noisy_or10 loss for the track, paired with the
                # previous track's (same-shape) audio (the partner is either that audio or the
                # track itself one octave up, drawn from the fixed-seed generator; see
                # research/impl/imp55_own_mixoctavenoisyor10.md); always recorded when a same-shape
                # pair is available, but only added to the validation loss used for checkpoint
                # selection when mix_octave_noisy_or10_in_validation is True.
                mix_octave_noisy_or10_loss = compute_mix_octave_noisy_or10_loss(model, torch.cat([prev_audio, audio], dim=0),
                                                                                model.hcqt.bins_per_octave, generator=mix_octave_noisy_or10_gen)
                # Store the mix_octave_noisy_or10 loss for the track
                evaluator.append_results({'loss/mix_octave_noisy_or10' : mix_octave_noisy_or10_loss.item()})

                if mix_octave_noisy_or10_in_validation:
                    # Add the mix_octave_noisy_or10 loss to the validation loss used for checkpoint selection
                    total_loss += multipliers.get('mix_octave_noisy_or10', 0) * mix_octave_noisy_or10_loss

            # Remember this track's audio to pair with the next track's audio
            prev_audio = audio

            if multipliers.get('overtone', 0):
                # Compute overtone loss for the track
                overtone_loss = compute_overtone_loss(transcription, model.hcqt.bins_per_octave)
                # Store the overtone loss for the track
                evaluator.append_results({'loss/overtone' : overtone_loss.item()})
                # Add the overtone loss to the total loss
                total_loss += multipliers['overtone'] * overtone_loss

            if multipliers.get('smoothness', 0):
                # Compute temporal smoothness loss for the track
                smoothness_loss = compute_smoothness_loss(transcription)
                # Store the temporal smoothness loss for the track
                evaluator.append_results({'loss/smoothness' : smoothness_loss.item()})
                # Add the temporal smoothness loss to the total loss
                total_loss += multipliers['smoothness'] * smoothness_loss

            if multipliers.get('noise', 0):
                # Compute noise-invariance loss for the track
                noise_loss = compute_noise_loss(model, audio, logits, **ns_kwargs)
                # Store the noise-invariance loss for the track
                evaluator.append_results({'loss/noise' : noise_loss.item()})
                # Add the noise-invariance loss to the total loss
                total_loss += multipliers['noise'] * noise_loss

            if multipliers.get('vibrato', 0):
                # Compute vibrato-equivariance loss for the track
                vibrato_loss = compute_vibrato_loss(model, features_db, logits, **vb_kwargs)
                # Store the vibrato-equivariance loss for the track
                evaluator.append_results({'loss/vibrato' : vibrato_loss.item()})
                # Add the vibrato-equivariance loss to the total loss
                total_loss += multipliers['vibrato'] * vibrato_loss

            for key_loss, val_loss in losses.items():
                # Store the model loss for the track
                evaluator.append_results({f'loss/{key_loss}' : val_loss.item()})
                # Add the model loss to the total loss
                total_loss += multipliers.get(key_loss, 1) * val_loss

            # Store all losses for the track
            evaluator.append_results({'loss/support' : support_loss.item(),
                                      'loss/harmonic' : harmonic_loss.item(),
                                      'loss/sparsity' : sparsity_loss.item(),
                                      'loss/supervised' : supervised_loss.item(),
                                      'loss/total' : total_loss.item()})

        # Compute the average for all scores
        average_results, _ = evaluator.average_results()

        if writer is not None:
            # Loop through all computed scores
            for key in average_results.keys():
                # Log the average score for this dataset
                writer.add_scalar(f'{eval_set.name()}/{key}', average_results[key], i)

            # Add channel dimension to input/outputs
            ground_truth = ground_truth.unsqueeze(-3)
            transcription = transcription.unsqueeze(-3)
            features_log_1 = features_db_1.unsqueeze(-3)
            features_log_h = features_db_h.unsqueeze(-3)

            # Remove batch dimension from inputs
            transcription = transcription.squeeze(0)
            features_log_1 = features_log_1.squeeze(0)
            features_log_h = features_log_h.squeeze(0)

            # Visualize predictions for the final sample of the evaluation dataset
            writer.add_image(f'{eval_set.name()}/ground-truth', ground_truth.flip(-2), i)
            writer.add_image(f'{eval_set.name()}/transcription', transcription.flip(-2), i)
            writer.add_image(f'{eval_set.name()}/CQT (dB)', features_log_1.flip(-2), i)
            writer.add_image(f'{eval_set.name()}/W.Avg. HCQT', features_log_h.flip(-2), i)

    return average_results
