import os
import warnings
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

import MDE.globals as gl

# raw force data: <baseDir>/Raw/force/session<N>/
RAW_DIR = os.path.join(gl.baseDir, 'Raw', gl.forceDir)

# columns of the .mov file (DexterCode, projects/MultiDirectionEnslavement)
FORCE_COLS = [f'fx{f}' for f in range(1, 6)] + [f'fy{f}' for f in range(1, 6)]
MOV_COLS = ['trialNum', 'state', 'timeReal', 'time', 'deviceTime', 'timeEMG'] + FORCE_COLS + ['enslavement']

# columns of the .dat file copied to the force table
DESCRIPTORS = ['BN', 'TN', 'hand', 'finger', 'direction', 'angle', 'forceLevel', 'tolerance',
               'RT', 'ET', 'execDuration', 'maxHold', 'trialPoint', 'meanForce', 'meanEnslavement']

# columns that define a condition (also the sort order of the saved table)
COND_COLS = ['forceLevel', 'finger', 'direction']


def load_mov(filename):
    """
    load .mov file of one block

    :return:
    """

    try:
        with open(filename, 'rt') as fid:
            trial = 0
            A = []
            for line in fid:
                if line.startswith('Trial'):
                    #print(f'load_mov...reading trial: {trial}')
                    trial_number = int(line.split(' ')[1])
                    trial += 1
                    if trial_number != trial:
                        warnings.warn('Trials out of sequence')
                        trial = trial_number
                    A.append([])
                else:
                    # Convert line to a numpy array of floats and append to the last trial's list
                    data = np.fromstring(line, sep=' ')
                    if A:
                        A[-1].append(data)
                    else:
                        # This handles the case where a data line appears before any 'Trial' line
                        warnings.warn('Data without trial heading detected')
                        A.append([data])

            # Convert all sublists to numpy arrays
            mov = [np.array(trial_data) for trial_data in A]

    except IOError as e:
        raise IOError(f"Could not open {filename}") from e

    return np.concatenate(mov, axis=0)


def session_dir(session, path=RAW_DIR):
    """Folder of one session, e.g. <path>/session1."""
    return os.path.join(path, f'session{int(session)}')


def dat_filename(subj, session, path=RAW_DIR):
    """Path of the .dat file of one participant in one session, e.g. session1/mde_101.dat."""
    return os.path.join(session_dir(session, path), f'mde_{subj}.dat')


def mov_filename(subj, session, block, path=RAW_DIR):
    """Path of the .mov file of one block of one session, e.g. session1/mde_101_01.mov."""
    return os.path.join(session_dir(session, path), f'mde_{subj}_{int(block):02d}.mov')


def find_sessions(subj, path=RAW_DIR):
    """Sessions (sorted) whose folder holds the .dat file of `subj`."""
    sessions = [int(d[len('session'):]) for d in os.listdir(path)
                if d.startswith('session') and d[len('session'):].isdigit()]
    return sorted(s for s in sessions if os.path.isfile(dat_filename(subj, s, path)))


def split_trials(mov):
    """Split the output of load_mov into {trial number: samples of that trial}."""
    tn = mov[:, MOV_COLS.index('trialNum')].astype(int)
    return {t: mov[tn == t] for t in np.unique(tn)}


def get_state_window(trial, state=3, win=600):
    """
    Samples of one trial in the last `win` ms of `state` (column 2 of the .mov,
    3 = execution), timed by the `time` column (ms since trial start).

    Returns an empty array if the trial never reached `state`.
    """
    trial = trial[trial[:, MOV_COLS.index('state')] == state]
    if trial.shape[0] == 0:
        return trial
    time = trial[:, MOV_COLS.index('time')]
    return trial[time > time[-1] - win]


def calc_ET(trial, state=3):
    """
    Duration (ms) of `state` in one trial: from its first sample to the first
    sample after it (or to its last sample if the trial ends in `state`).

    Returns NaN if the trial never reached `state`.
    """
    idx = np.where(trial[:, MOV_COLS.index('state')] == state)[0]
    if idx.size == 0:
        return np.nan
    time = trial[:, MOV_COLS.index('time')]
    end = min(idx[-1] + 1, len(trial) - 1)
    return (time[end] - time[idx[0]]) / 1000


def mean_finger_force(samples):
    """Average Fx and Fy of each finger (dict fx1..fx5, fy1..fy5; NaN if no samples)."""
    cols = FORCE_COLS
    idx = [MOV_COLS.index(c) for c in cols]
    if samples.shape[0] == 0:
        return dict.fromkeys(cols, np.nan)
    return dict(zip(cols, samples[:, idx].mean(axis=0)))


def finger_force(samples, finger):
    """Fx and Fy of one finger (1-5, thumb-pinky): array (n_samples, 2)."""
    return samples[:, [MOV_COLS.index(f'fx{finger}'), MOV_COLS.index(f'fy{finger}')]]


def lowpass(x, cutoff=10, fs=gl.FS, order=4):
    """Zero-phase Butterworth low-pass filter along the first axis."""
    b, a = butter(order, cutoff, btype='low', fs=fs)
    return filtfilt(b, a, x, axis=0)


def calc_peak_deriv(trial, finger, state=3, cutoff=10):
    """
    Row of `trial` where the force of the instructed finger rises fastest in `state`.

    Fx and Fy of `finger` are low-pass filtered over the whole trial, then the
    norm of the filtered components is differentiated over time; the peak of
    the derivative is searched among the samples of `state`.

    Returns None if the trial never reached `state`.
    """
    in_state = trial[:, MOV_COLS.index('state')] == state
    if not in_state.any():
        return None
    norm = np.linalg.norm(lowpass(finger_force(trial, finger), cutoff), axis=1)
    deriv = np.gradient(norm, trial[:, MOV_COLS.index('time')])
    return np.flatnonzero(in_state)[np.argmax(deriv[in_state])]


def get_peak_window(trial, peak, peak_win=300):
    """Samples of `trial` from -`peak_win` to +`peak_win` ms around row `peak` (timed by the `time` column)."""
    time = trial[:, MOV_COLS.index('time')]
    return trial[np.abs(time - time[peak]) <= peak_win]


def calc_peak_force(trial, finger, state=3, cutoff=10, peak_win=300):
    """
    Force pattern around the peak force derivative of the instructed finger:
    mean Fx and Fy of each finger from -`peak_win` to +`peak_win` ms around
    the peak (calc_peak_deriv).

    :return: dict fx1Peak..fx5Peak, fy1Peak..fy5Peak (N; NaN if the trial never reached `state`)
    """
    peak = calc_peak_deriv(trial, finger, state, cutoff)
    around = trial[:0] if peak is None else get_peak_window(trial, peak, peak_win)
    return {f'{c}Peak': v for c, v in mean_finger_force(around).items()}


def mean_enslavement(samples):
    """Mean of the .mov enslavement column (L2 norm of the uninstructed fingers' Fx/Fy, N); NaN if no samples."""
    if samples.shape[0] == 0:
        return np.nan
    return samples[:, MOV_COLS.index('enslavement')].mean()


def calc_peak_enslavement(trial, finger, state=3, win=600, cutoff=10, peak_win=300):
    """
    Enslavement around the peak force derivative of the instructed finger and in the hold.

    :return: dict with
        tPeakDeriv           time of the peak derivative of the instructed finger's
                             filtered force norm (calc_peak_deriv), ms from the start of `state`
        enslavementPeakDeriv mean enslavement from -`peak_win` to +`peak_win` ms around tPeakDeriv, N
        enslavementHold      mean enslavement in the last `win` ms of `state`, N
        (all NaN if the trial never reached `state`)
    """
    out = dict(enslavementHold=mean_enslavement(get_state_window(trial, state, win)))
    peak = calc_peak_deriv(trial, finger, state, cutoff)
    if peak is None:
        return dict(tPeakDeriv=np.nan, enslavementPeakDeriv=np.nan, **out)
    time = trial[:, MOV_COLS.index('time')]
    start = time[trial[:, MOV_COLS.index('state')] == state][0]
    around = get_peak_window(trial, peak, peak_win)
    return dict(tPeakDeriv=time[peak] - start, enslavementPeakDeriv=mean_enslavement(around), **out)


def analyse_trial(trial, finger, state=3, win=600, cutoff=10, peak_win=300):
    """
    For one trial, with `finger` the instructed finger:
        fx1Hold..fy5Hold  mean force of each finger in the last `win` ms of `state`
        nSamples          samples in that window
        executionTime     duration of `state` minus `win` (the hold time), ms
        tPeakDeriv, enslavementPeakDeriv, enslavementHold    see calc_peak_enslavement
        fx1Peak..fy5Peak  mean force of each finger from -`peak_win` to +`peak_win` ms
                          around tPeakDeriv (calc_peak_force)
    """
    samples = get_state_window(trial, state, win)
    
    out = {f'{c}Hold': v for c, v in mean_finger_force(samples).items()}
    out['nSamples'] = samples.shape[0]
    out['executionTime'] = calc_ET(trial, state) - win

    out.update(calc_peak_enslavement(trial, finger, state, win, cutoff, peak_win))
    out.update(calc_peak_force(trial, finger, state, cutoff, peak_win))

    return out


def add_individuation(df, epochs=('Hold', 'Peak')):
    """
    Individuation index of each trial, as in Xu et al. 2017, in each epoch:

        individuation<epoch> = -log10(mean over the 4 uninstructed fingers of their force / instructed finger's force)

    with the force of a finger the norm of its mean Fx/Fy in the epoch (fx<f><epoch>, fy<f><epoch>). The ratio
    is the single-trial slope of a regression of the average uninstructed force on instructed force through the
    origin; -log10 gives how many orders of magnitude the average uninstructed finger pushes less than the
    instructed one: 0 = as hard, 1 = 10x less; negative = harder. Higher = better individuation.
    Caveats:
    - direction-blind: forces along, against or across the target direction all count
    - Peak: the instructed force is still low (~0.6 N at the 1.5 N level), so Peak is lower than Hold
    - an offset that does not scale with force (resting pressure) lowers the index at the lower force level

    :param df: force table, one row per trial (columns finger, fx1<epoch>..fy5<epoch>)
    :return: copy of `df` with individuation<epoch> for each of `epochs`
    """
    df = df.copy()
    rows = np.arange(len(df))
    instr = df['finger'].to_numpy().astype(int) - 1  # instructed finger, 0-4 (thumb-pinky)
    uninstr = np.arange(5) != instr[:, None]         # (trials, 5) mask of the uninstructed fingers
    for epoch in epochs:
        force = np.hypot(df[[f'fx{f}{epoch}' for f in range(1, 6)]].to_numpy(),
                         df[[f'fy{f}{epoch}' for f in range(1, 6)]].to_numpy())  # (trials, 5) force of each finger
        df[f'individuation{epoch}'] = -np.log10(force[uninstr].reshape(-1, 4).mean(axis=1) / force[rows, instr])
    return df


def analyse_block(subj, session, block, fingers, path=RAW_DIR, state=3, win=600, cutoff=10):
    """
    Run analyse_trial on every trial of one block: DataFrame with BN, TN and its output.

    :param fingers: {TN: instructed finger} of the block
    """
    mov    = load_mov(mov_filename(subj, session, block, path))
    trials = split_trials(mov)
    rows   = [{'BN': int(block), 'TN': tn, **analyse_trial(trial, fingers[tn], state, win, cutoff)}
              for tn, trial in trials.items()]
    return pd.DataFrame(rows)


def analyse_session(subj, session, path=RAW_DIR, state=3, win=600, cutoff=10, descriptors=DESCRIPTORS):
    """
    Mean force of each finger in the last `win` ms of `state` (default: the
    last 600 ms of execution) for every trial of one participant in one session.

    :param subj: participant code as in the file names (e.g. 101 for mde_101.dat)
    :param session: session number (folder session<N> in `path`)
    :param path: folder with the session folders
    :param cutoff: low-pass cutoff (Hz) for finding the peak force derivative
    :param descriptors: .dat columns to add to each trial
    :return: DataFrame, one row per trial: subj, session, the descriptors and
             the output of analyse_trial
    """
    dat   = pd.read_csv(dat_filename(subj, session, path), sep='\t')
    n     = len(dat)
    dat   = dat.drop_duplicates(subset=['BN', 'TN'], keep='last')   # restarted block: the .mov holds only the last run
    if len(dat) < n:
        warnings.warn(f'subj {subj}, session {session}: dropped {n - len(dat)} trials of restarted blocks')
    force = pd.concat([analyse_block(subj, session, bn, dict(zip(d['TN'], d['finger'])), path, state, win, cutoff)
                       for bn, d in dat.groupby('BN')], ignore_index=True)
    df    = dat[descriptors].merge(force, on=['BN', 'TN'], how='left', validate='one_to_one')
    df    = add_individuation(df)
    missing = df['nSamples'].isna().sum()
    if missing:
        warnings.warn(f'subj {subj}, session {session}: {missing} trials of the .dat are not in the .mov files')
    df.insert(0, 'subj', subj)
    df.insert(1, 'session', int(session))
    return df


def add_partitions(df, cond_cols=COND_COLS):
    """
    Add partition and condition labels to a force table, for RSA/PCM.

        part_vec    k for the k-th repetition of each condition, in time order (BN, TN):
                    each partition holds one trial per condition
        cond_vec    condition label: the `cond_cols` values joined by commas, e.g. '1.5,1,0'

    :return: copy of `df` with part_vec and cond_vec, sorted by `cond_cols`, then part_vec
    """
    df = df.sort_values(['BN', 'TN']).copy()
    df['part_vec'] = df.groupby(cond_cols).cumcount() + 1
    df['cond_vec'] = df[cond_cols].astype(str).agg(','.join, axis=1)
    if df.groupby('part_vec').size().nunique() > 1:
        warnings.warn('conditions are not repeated equally often: partitions have different sizes')
    return df.sort_values(cond_cols + ['part_vec']).reset_index(drop=True)
