'''
Script to preprocess and plot the skin conductance level from the GSR data from the MBB-AVR dataset.

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 27.08.2026
Last update: 27.08.2026
'''
def preprocess_gsr_scl(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
                       data_dir = "F:/AffectiveVR/avr_physio/data",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       debug = False):
    """
    Preprocess the GSR data of the MBB-AVR dataset, and save the preprocessed SCL signal for all subjects in a single dataframe.

    Parameters
    ----------
    subjects : list of str, optional
        List of subject IDs to process. Default is all subjects.
    data_dir : str, optional
        Path to the directory containing the BIDS dataset. Default is "F:/AffectiveVR/avr_physio/data".
    results_dir : str, optional
        Path to the directory where results will be saved. Default is "F:/AffectiveVR/avr_physio/results".
    debug : bool, optional
        If True, only process the first subject. Default is False.

    Returns
    -------
    scl_df : pandas.DataFrame
        DataFrame containing the preprocessed SCL signal for each subject.
    """
    #%% Import necessary libraries
    import numpy as np
    import pandas as pd
    import os, json
    from pathlib import Path
    import neurokit2 as nk

    #%% Set global vars & paths
    task = "avr"  # Task name 

    # Debug mode: Only process the one subject
    if debug:
        subjects = [subjects[0]]
        print(f"Debug mode is ON. Only processing subject {subjects[0]}.")

    # Path setup
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    derivatives_dir = data_dir / 'derivatives'

    # Preprocessing options for GSR signal
    options = {
        'gsr': {
            'filter': True, # whether to apply a lowpass filter to the GSR signal before quality assessment
            'filter_method': 'neurokit', # method for filtering the GSR signal ['neurokit', 'biosppy']
            'decompose': True, # whether to decompose the GSR signal into phasic and tonic components
            'decompose_method': 'highpass', # method for decomposing the GSR signal ["cvxEDA", "smoothmedian", "highpass"]
            'artefact_correction': False, # whether to correct artefacts in the GSR signal before quality assessment
            'artefact_threshold': 0.05, # threshold for detecting artefacts in the GSR signal (in microsiemens); 0.05 uS per 500 ms (McCall et al. (2015); Hildebrandt et al. (2016)); 10 uS per 1 s (Kleckner  et al. (2018))
            'artefact_window': 0.5, # window size for artefact detection in seconds; 0.05 uS per 500 ms (McCall et al. (2015); Hildebrandt et al. (2016)); 10 uS per 1 s (Kleckner  et al. (2018))
        },
    }

    #%% Loop over subjects

    # Collect per-subject SCL rows, then concatenate into one long dataframe.
    scl_rows = []

    for subject in subjects:
        print(f"Processing subject {subject}...")

        # Define paths
        beh_path = data_dir / subject / 'beh'
        physio_path = data_dir / subject / 'eeg'

        # Load event data (in tsv format)
        events_file = beh_path / f"{subject}_task-{task}_events.tsv"
        events_df = pd.read_csv(events_file, sep='\t')
        # Extract the beginning and end of the video sequences from the events data (first start_spaceship and last end_spaceship)
        start_time = events_df[events_df['trial_type'] == 'start_spaceship']['onset'].min()
        end_time = events_df[events_df['trial_type'] == 'end_spaceship']['onset'].max()
        if pd.isna(start_time) or pd.isna(end_time):
            print(f"Start or end time of the video sequence not found in the events data for subject {subject}.")
            break

        # Load the physio data (in tsv format)
        physio_data_file = physio_path / f"{subject}_task-{task}_physio.tsv.gz"
        # check if physio data file exists
        if not physio_data_file.exists():
            print(f"Physio data file not found for subject {subject}. Skipping this subject.")
            continue

        physio_df = pd.read_csv(physio_data_file, sep='\t', compression='gzip')

        # Load the physio metadata (in json format)
        physio_metadata_file = physio_path / f"{subject}_task-{task}_physio.json"
        with open(physio_metadata_file, 'r') as f:
            physio_metadata = json.load(f)

        # Get column names from the metadata
        physio_columns = physio_metadata['Columns']
        # Add column names as a header to the physio_df dataframe
        physio_df.columns = physio_columns

        # Extract the physio data during the video sequence (between start_time and end_time)
        physio_df = physio_df[(physio_df['timestamp'] >= start_time) & (physio_df['timestamp'] <= end_time)]

        # Get the sampling frequency of the physio data from the metadata
        physio_sfreq = physio_metadata['SamplingFrequency']

        #%% GSR Preprocessing
        gsr_arr = physio_df['gsr'].values

        # gsr filtering
        if options['gsr']['filter']:
            print(f"Applying lowpass filter to the GSR signal for subject {subject}...")
            gsr_clean = nk.eda_clean(gsr_arr, sampling_rate=physio_sfreq, method=options['gsr']['filter_method'])
        else:
            gsr_clean = gsr_arr

        # gsr decomposition
        if options['gsr']['decompose']:
            print(f"Decomposing the GSR signal for subject {subject}...")
            gsr_decomposed = nk.eda_phasic(gsr_clean, sampling_rate=physio_sfreq, method=options['gsr']['decompose_method'])
            gsr_phasic = gsr_decomposed['EDA_Phasic'].values
            gsr_tonic = gsr_decomposed['EDA_Tonic'].values
        else:
            gsr_tonic = gsr_clean.copy()

        # gsr artefact detection
        print(f"Detecting GSR artefacts for subject {subject}...")
        artifact_mask = detect_gsr_artifacts(gsr_tonic, threshold=options['gsr']['artefact_threshold'], window_size=options['gsr']['artefact_window'], sampling_rate=physio_sfreq)
        n_artifacts = int(np.sum(artifact_mask))

        # gsr artefact correction
        if options['gsr']['artefact_correction']:
            print(f"Correcting GSR artefacts for subject {subject}...")
            gsr_corrected, artifacts, corrections = correct_gsr_artifacts(gsr_tonic, artifact_mask)
        else:
            gsr_corrected = gsr_tonic.copy()

        #%% Save the preprocessed SCL signal for this subject
        scl_df = pd.DataFrame({
            'subject': subject,
            'timestamp': physio_df['timestamp'].values,
            'scl': gsr_corrected
        })

        # Append the subject's SCL data to the list of rows
        scl_rows.append(scl_df)

    #%% Save the preprocessed SCL signal for all subjects in a single dataframe
    # Concatenate all subjects' SCL data into a single dataframe
    scl_df = pd.concat(scl_rows, ignore_index=True)

    derivatives_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving preprocessed SCL signal for all subjects to {derivatives_dir / 'allsjs_scl_data.csv'}...")
    scl_df.to_csv(derivatives_dir / 'allsjs_scl_data.csv', index=False)
    print(f"Saved preprocessed SCL signal for all subjects.")

    return scl_df

#%% Main function for plotting the SCL signal for each subject and the mean SCL signal across subjects
def plot_gsr_scl(derivatives_dir = "F:/AffectiveVR/avr_physio/data/derivatives",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False, # whether to show the plots for visual inspection
                       debug = False):
    """
    Plot the SCL signal of the MBB-AVR dataset, for each subject and the mean SCL signal across subjects.

    Parameters
    ----------
    subjects : list of str, optional
        List of subject IDs to process. Default is all subjects.
    data_dir : str, optional
        Path to the directory containing the BIDS dataset. Default is "F:/AffectiveVR/avr_physio/data".
    results_dir : str, optional
        Path to the directory where results will be saved. Default is "F:/AffectiveVR/avr_physio/results".
    show_plots : bool, optional
        Whether to show the plots for visual inspection. Default is False.
    debug : bool, optional
        If True, only process the first subject. Default is False.

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Plotly figure object containing the SCL signal for each subject and the mean SCL signal across subjects.
    """

    #%% Import necessary libraries
    import pandas as pd
    from pathlib import Path
    import plotly.express as px

    #%% Set global vars & paths
    task = "avr"  # Task name 

    # Path setup
    derivatives_path = Path(derivatives_dir)
    results_path = Path(results_dir)

    # Videos dictionary
    videos = {
        'videos': {
            'spaceship': {
                    'events': {'start': [0, 5*60+47, 13*60+51, 21*60+46], 'end': [90, 7*60+17, 15*60+21, 23*60+16]},
                    'duration': 90,
            },
                'invasion': {
                    'events': {'start': [92], 'end': [5*60+45]},
                    'duration': 253
            },
                'asteroids': {
                    'events': {'start': [7*60+19], 'end': [13*60+49]},
                    'duration': 390
            },
                'underwood': {
                    'events': {'start': [15*60+23], 'end': [21*60+44]},
                    'duration': 381
            },
        },
            'black_transition': {
                'events': {'start': [90, 5*60+45, 7*60+17, 13*60+49, 15*60+21, 21*60+44], 'end': [92, 5*60+47, 7*60+19, 13*60+51, 15*60+23, 21*60+46]},
                'duration': 2
            },
            'video_sequence': ['spaceship', 'black_transition', 'invasion', 'black_transition', 'spaceship', 'black_transition', 'asteroids', 'black_transition', 'spaceship', 'black_transition', 'underwood', 'black_transition', 'spaceship']
    }

    # Create results directory if it doesn't exist
    derivatives_path.mkdir(parents=True, exist_ok=True)

    #%% Load the GSR data
    print(f"Loading GSR data from {derivatives_path}...")
    scl_df = pd.read_csv(derivatives_path / 'allsjs_scl_data.csv')

    # For each subject, set the first timestamp to 0, and set the following timestamps to be relative to the first timestamp
    scl_df['timestamp'] = scl_df.groupby('subject')['timestamp'].transform(lambda x: x - x.min())
    # Downsample the GSR data to 1 Hz for plotting
    scl_df = (
        scl_df.assign(timestamp=scl_df['timestamp'].astype(int))
        .groupby(['subject', 'timestamp'], as_index=False, observed=True)['scl']
        .mean()
    )
    # Z-score the GSR data for each subject, to make the SCL signal comparable across subjects
    scl_df['scl'] = scl_df.groupby('subject')['scl'].transform(lambda x: (x - x.mean()) / x.std())


    #%% Plotting
    print(f"Plotting SCL signal for each subject and the mean SCL signal across subjects...")
    # Plot the SCL signal for each subject, and the mean SCL signal across subjects
    fig = px.line(scl_df, x='timestamp', y='scl', color='subject', title='Skin Conductance Level (SCL) Across Subjects', labels={'timestamp': 'Timestamp (s)', 'scl': 'SCL (z-score)'}, line_shape='linear')
    fig.update_traces(line=dict(width=1), opacity=0.5, showlegend=False)
    # Add vertical lines for the start and end of each video
    for video in videos['videos'].keys():
        for start_time, end_time in zip(videos['videos'][video]['events']['start'], videos['videos'][video]['events']['end']):
            fig.add_vline(x=start_time, line=dict(color='red', width=1, dash='dash'))
            fig.add_vline(x=end_time, line=dict(color='blue', width=1, dash='dash'))
            if video != 'black_transition':
                fig.add_annotation(x=(start_time + end_time) / 2, y=1.02, yref='paper', text=video, showarrow=False)
    # Add a line for the mean SCL signal across subjects
    mean_scl_df = scl_df.groupby('timestamp', as_index=False)['scl'].mean().rename(columns={'scl': 'mean_scl'})
    fig.add_scattergl(x=mean_scl_df['timestamp'], y=mean_scl_df['mean_scl'], mode='lines', name='Mean SCL', line=dict(color='black', width=4))
    # set the x-axis range to be from 0 to the maximum timestamp in the data
    fig.update_xaxes(range=[0, scl_df['timestamp'].max()])
    # white background and black grid lines and tight layout
    fig.update_layout(
        plot_bgcolor='white',
        xaxis=dict(showgrid=True, gridcolor='lightgrey', showline=True, linecolor='black', linewidth=1),
        yaxis=dict(showgrid=True, gridcolor='lightgrey', showline=True, linecolor='black', linewidth=1),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    # set the y-axis range to be from -4 to 4 (z-score range)
    fig.update_yaxes(range=[-4, 4])
    # save the plot as an PNG file
    fig.write_image(results_path / 'scl_plot.png', scale=2, width=1200, height=800)
    #fig.write_html(group_results_dir / 'scl_plot.html')
    print(f"Saved SCL plot to {results_path / 'scl_plot.png'}.")
    # Show the plot if requested
    if show_plots:
        fig.show()

    return fig



# %% Helpers

def detect_gsr_artifacts(signal, threshold=0.05, window_size=0.5, sampling_rate=500):
    """
    Detect abrupt SCL jump artifacts in GSR data.

    Artifacts are spontaneous, immediate jumps of the SCL to a higher or lower level. 
    Check with a moving window of size `window_size` seconds whether the last sample in the window exceeds the first one by more than the threshold.
    Move the window by one sample and repeat the check until the end of the signal is reached.

    Parameters
    ----------
    signal : array-like, shape (1, N) or (N,)
        GSR signal in microsiemens.
    threshold : float, default 0.05
        Jump threshold in microsiemens, defined per window_size ms sample interval.
    window_size : float, default 0.5
        Window size for artefact detection in seconds.
    sampling_rate : float, default 500.0
        Sampling rate of `signal` in Hz.

    Returns
    -------
    artifact_mask : ndarray of bool, shape (N,)
        True where an artifact jump was detected (index i = transition
        between sample i-1 and i).
    """
    import numpy as np

    signal = np.asarray(signal, dtype=float).flatten()
    if signal.ndim != 1:
        raise ValueError("Input signal must be 1D or shape (1, N).")

    window_samples = int(window_size * sampling_rate)
    artifact_mask = np.zeros_like(signal, dtype=bool)

    for i in range(window_samples, len(signal)):
        if abs(signal[i] - signal[i - window_samples]) > threshold:
            artifact_mask[i] = True

    return artifact_mask

def detect_gsr_artifacts2(signal, threshold=0.05, window_size=0.5, sampling_rate=500):
    """
    Detect abrupt SCL jump artifacts in GSR data.

    Artifacts are spontaneous, immediate jumps of the SCL to a higher or
    lower level. The algorithm scans the absolute sample-by-sample
    differences and flags those exceeding `threshold` microsiemens per
    sample interval of window_size ms. If the sampling rate is different from 1/window_size, the threshold is scaled accordingly.

    Parameters
    ----------
    signal : array-like, shape (1, N) or (N,)
        GSR signal in microsiemens.
    threshold : float, default 0.05
        Jump threshold in microsiemens, defined per window_size ms sample interval.
    window_size : float, default 0.5
        Window size for artefact detection in seconds.
    sampling_rate : float, default 500.0
        Sampling rate of `signal` in Hz.

    Returns
    -------
    artifact_mask : ndarray of bool, shape (N,)
        True where an artifact jump was detected (index i = transition
        between sample i-1 and i).
    diffs : ndarray, shape (N,)
        Absolute sample-by-sample differences (first element is 0).
    scaled_threshold : float
        Threshold actually applied, after scaling for the true sampling rate.
    """
    import numpy as np

    signal = np.asarray(signal, dtype=float).flatten()
    if signal.ndim != 1:
        raise ValueError("Input signal must be 1D or shape (1, N).")

    dt = 1.0 / sampling_rate
    scaled_threshold = threshold * (dt / window_size)

    diffs = np.zeros_like(signal)
    diffs[1:] = np.abs(np.diff(signal))

    artifact_mask = diffs > scaled_threshold

    return artifact_mask


def correct_gsr_artifacts(signal, artifact_mask):
    """
    Correct abrupt SCL jump artifacts in GSR data by baseline shifting.

    For each detected artifact, the algorithm computes the change in skin
    conductance between the sample immediately before and immediately
    after the jump, then subtracts this difference from all samples
    starting at the artifact sample through the end of the recording.
    This removes the step discontinuity while preserving the shape of
    the signal on either side of the jump.

    This version expects artifact detection to have already been run
    (e.g. via detect_gsr_artifacts) and takes its outputs as inputs,
    rather than running detection internally.

    Parameters
    ----------
    signal : array-like, shape (1, N) or (N,)
        GSR signal in microsiemens (raw, uncorrected).
    artifact_mask : array-like of bool, shape (N,)
        Boolean mask from detect_gsr_artifacts, True at sample indices
        where an artifact jump was detected (index i = transition
        between sample i-1 and i).

    Returns
    -------
    corrected : ndarray, shape (N,)
        The corrected GSR signal.
    artifact_indices : ndarray
        Sample indices where artifacts were corrected (index i = the
        sample right after the jump, i.e. the "after" sample).
    corrections : ndarray
        The magnitude (signed) subtracted at each detected artifact.
    """
    import numpy as np

    signal = np.asarray(signal, dtype=float).flatten()
    artifact_mask = np.asarray(artifact_mask, dtype=bool).flatten()

    if signal.shape[0] != artifact_mask.shape[0]:
        raise ValueError("signal and artifact_mask must have the same length.")

    artifact_indices = np.where(artifact_mask)[0]
    artifact_indices = artifact_indices[artifact_indices > 0]  # need a valid "before" sample

    corrected = signal.copy()
    corrections = np.zeros(len(artifact_indices))

    for k, i in enumerate(artifact_indices):
        jump = corrected[i] - corrected[i - 1]
        corrections[k] = jump
        corrected[i:] -= jump

    return corrected, artifact_indices, corrections

# %% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
if __name__ == "__main__":
    preprocess_gsr_scl()
    plot_gsr_scl()
