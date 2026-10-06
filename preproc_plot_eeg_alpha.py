'''
Script to preprocess and plot the EEG alpha power from the EEG data from the MBB-AVR dataset.

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 28.08.2026
Last update: 08.09.2026
'''
def preprocess_eeg_alpha(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
                       data_dir = "F:/AffectiveVR/avr_physio/data",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False,
                       debug = False):
    """
    Preprocess the EEG data of the MBB-AVR dataset, and save the preprocessed EEG alpha power for all subjects in a single dataframe.

    Parameters
    ----------
    subjects : list of str, optional
        List of subject IDs to process. Default is all subjects.
    data_dir : str, optional
        Path to the directory containing the BIDS dataset. Default is "F:/AffectiveVR/avr_physio/data".
    results_dir : str, optional
        Path to the directory where results will be saved. Default is "F:/AffectiveVR/avr_physio/results".
    show_plots : bool, optional
        If True, show the plots for visual inspection. Default is False.
    debug : bool, optional
        If True, only process the first subject. Default is False.

    Returns
    -------
    alpha_df : pandas.DataFrame
        DataFrame containing the preprocessed EEG alpha power for each subject.
    """
    #%% Import necessary libraries
    import numpy as np
    import pandas as pd
    import os, json
    from pathlib import Path
    import mne
    import autoreject
    from pyprep import NoisyChannels

    #%% Set global vars & paths
    task = "avr"  # Task name 

    # Debug mode: Only process the one subject
    if debug:
        subjects = [subjects[43]]
        print(f"Debug mode is ON. Only processing subject {subjects[0]}.")

    # Path setup
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    derivatives_dir = data_dir / 'derivatives'

    # Preprocessing options for ECG signal
    options = {
        'eeg': {
            'filter': True, # whether to apply a bandpass filter to the EEG signal
            'lowcut': 1.0, # low cut-off frequency for the bandpass filter
            'highcut': 100.0, # high cut-off frequency for the bandpass filter
            'notch': 50.0, # frequency of the notch filter
            'detect_bad_channels': True, # whether to detect and interpolate bad channels
            'ica': True, # whether to apply ICA for artifact removal
            'ica_n_components': 0.99, # number of ICA components to retain (variance explained ratio)
            'ica_method': 'fastica', # method for ICA
            'ROI_alpha': [ # In NeVRo2.0 (32ch): Pz, P3, P4, P7, P8, O1, O2, and Oz
                #'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6',   # centro-parietal
                'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8',  # parietal
                'PO7', 'PO3', 'POz', 'PO4', 'PO8',                 # parieto-occipital
                'O1', 'Oz', 'O2'                                    # occipital
        ]
        },
    }

    #%% Loop over subjects

    # Collect per-subject alpha rows, then concatenate into one long dataframe.
    alpha_rows = []

    for subject in subjects:
        print(f"Processing subject {subject}...")

        # Define paths
        beh_path = data_dir / subject / 'beh'
        eeg_path = data_dir / subject / 'eeg'

        # Load event data (in tsv format)
        events_file = beh_path / f"{subject}_task-{task}_events.tsv"
        events_df = pd.read_csv(events_file, sep='\t')
        # Extract the beginning and end of the video sequences from the events data (first start_spaceship and last end_spaceship)
        start_time = events_df[events_df['trial_type'] == 'start_spaceship']['onset'].min()
        end_time = events_df[events_df['trial_type'] == 'end_spaceship']['onset'].max()
        if pd.isna(start_time) or pd.isna(end_time):
            print(f"Start or end time of the video sequence not found in the events data for subject {subject}.")
            break

        # Load the eeg data (in edf format)
        eeg_data_file = eeg_path / f"{subject}_task-{task}_eeg.edf"
        # check if eeg data file exists
        if not eeg_data_file.exists():
            print(f"EEG data file not found for subject {subject}. Skipping this subject.")
            continue

        eeg_data = mne.io.read_raw_edf(eeg_data_file, preload=True, eog=['VEOG_up', 'HEOG_left', 'HEOG_right', 'VEOG_down'])

        # Load the EEG channel info (tsv file) to get the units of the EEG
        eeg_channel_info_file = eeg_path / f"{subject}_task-{task}_channels.tsv"
        eeg_channel_info = pd.read_csv(eeg_channel_info_file, sep='\t')
        eeg_units = eeg_channel_info.set_index('name')['units'].to_dict()
        # check all units are the same
        if len(set(eeg_units.values())) > 1:
            print(f"Warning: EEG channel units are not the same for subject {subject}: {set(eeg_units.values())}")
        else:
            eeg_unit=list(set(eeg_units.values()))[0]

        # Load the eeg metadata (in json format)
        eeg_metadata_file = eeg_path / f"{subject}_task-{task}_eeg.json"
        with open(eeg_metadata_file, 'r') as f:
            eeg_metadata = json.load(f)

        # get the montage from the metadata
        eeg_montage = eeg_metadata['EEGPlacementScheme']
        # if the montage name contains "10-20", use the standard_1020 montage from MNE
        if '10-20' in eeg_montage:
            dig_montage = mne.channels.make_standard_montage('standard_1020')
        else:
            dig_montage = mne.channels.make_standard_montage(eeg_montage)
        eeg_data.set_montage(dig_montage)

        # Robustly reference the signal to an estimated "true" average reference
        eeg_data.set_eeg_reference(ref_channels='average', projection=True)

        # Crop the EEG data to the video sequence (between start_time and end_time)
        eeg_data.crop(tmin=start_time, tmax=end_time)

        # Get the sampling frequency of the eeg data from the metadata
        eeg_sfreq = eeg_metadata['SamplingFrequency']

        #%% EEG Preprocessing

        # Detect and interpolate bad channels
        if options['eeg']['detect_bad_channels']:
            print(f"Detecting and interpolating bad channels in the EEG data for subject {subject}...")
            nd = NoisyChannels(eeg_data, random_state=42)
            # 1. Bad-by-deviation: channels with abnormal amplitude (robust z-score vs. median)
            nd.find_bad_by_deviation()
            print("bad by deviation:", nd.bad_by_deviation)
            # 2. Bad-by-correlation: channels poorly correlated with their neighbors
            nd.find_bad_by_correlation()
            print("bad by correlation:", nd.bad_by_correlation)
            # 3. RANSAC last: excludes channels already flagged above from its prediction pool,
            # which avoids noisy channels "voting" on other channels' predicted signal
            nd.find_bad_by_ransac(channel_wise=True)  # channel_wise=True is more memory-efficient
            print("bad by ransac:", nd.bad_by_ransac)

            # aggregates the union of all bad_by_* results computed so far
            bads = nd.get_bads()
            print("all bads:", bads)

            eeg_data.info['bads'] = bads
            eeg_data.interpolate_bads(reset_bads=True)

        # EEG filtering
        if options['eeg']['filter']:
            print(f"Applying bandpass filter to the EEG data for subject {subject}...")
            eeg_data.filter(l_freq=options['eeg']['lowcut'], h_freq=options['eeg']['highcut'])
            eeg_data.notch_filter(freqs=options['eeg']['notch'])

        # Independent Component Analysis (ICA)
        if options['eeg']['ica']:
            print(f"Running ICA for artifact removal for subject {subject}...")
            ica = mne.preprocessing.ICA(n_components=options['eeg']['ica_n_components'], random_state=97, max_iter='auto', method=options['eeg']['ica_method'])
            # catch runtime error if ICA fails to converge, and skip ICA for this subject
            try:
                ica.fit(eeg_data)
                # Find the ICA components that correlate with the EOG channels
                eog_indices, eog_scores = ica.find_bads_eog(eeg_data)
                # Find bad muscle components
                muscle_indices, muscle_scores = ica.find_bads_muscle(eeg_data)
                # Combine the indices of the bad components
                ica.exclude = eog_indices + muscle_indices
                eeg_clean_ica = ica.apply(eeg_data) 
            except RuntimeError as e:
                print(f"ICA failed. Skipping ICA for subject {subject}. Error: {e}")
                eeg_clean_ica = eeg_data.copy()
        else:
            eeg_clean_ica = eeg_data.copy()

        # plot before and after ICA for visual inspection
        if show_plots:
            ica.plot_components(picks=ica.exclude, show=True)
            ica.plot_scores(eog_scores, show=True)
            ica.plot_scores(muscle_scores, show=True)
            eeg_data.plot(n_channels=30, title='EEG before ICA', show=True)
            eeg_clean_ica.plot(n_channels=30, title='EEG after ICA', show=True)

        # Compute the alpha power from the EEG data
        print(f"Computing alpha power from the EEG data for subject {subject}...")
        # Compute the time-frequency representation of the EEG data using Morlet wavelets
        frequencies = np.arange(8, 13, 1)  # alpha band frequencies
        n_cycles = frequencies * 2  # number of cycles for each frequency
        tfr = eeg_clean_ica.compute_tfr(method='morlet', freqs=frequencies, n_cycles=n_cycles, n_jobs=8, picks=options['eeg']['ROI_alpha'])
        # Extract the alpha power from the time-frequency representation
        alpha_values = tfr.data.mean(axis=(0, 1))  # average across frequencies and channels

        #%% Save the alpha power for this subject
        alpha_df = pd.DataFrame({
            'subject': subject,
            'timestamp': eeg_clean_ica.times,
            'alpha_power': alpha_values
        })

        # Append the subject's alpha power data to the list of rows
        alpha_rows.append(alpha_df)

    #%% Save the preprocessed alpha power for all subjects in a single dataframe
    # Concatenate all subjects' alpha power data into a single dataframe
    alpha_df = pd.concat(alpha_rows, ignore_index=True)

    derivatives_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving preprocessed alpha power data for all subjects to {derivatives_dir / 'allsjs_eeg_alpha_data.csv'}...")
    alpha_df.to_csv(derivatives_dir / 'allsjs_eeg_alpha_data.csv', index=False)
    print(f"Saved preprocessed alpha power data for all subjects.")

    return alpha_df

#%% Main function for plotting the alpha power for each subject and the mean alpha power across subjects
def plot_eeg_alpha(derivatives_dir = "F:/AffectiveVR/avr_physio/data/derivatives",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False, # whether to show the plots for visual inspection
                       debug = False):
    """
    Plot the alpha power of the MBB-AVR dataset, for each subject and the mean alpha power across subjects.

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
        Plotly figure object containing the alpha power for each subject and the mean alpha power across subjects.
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

    #%% Load the EEG/alpha data
    print(f"Loading EEG/alpha data from {derivatives_path}...")
    alpha_df = pd.read_csv(derivatives_path / 'allsjs_eeg_alpha_data.csv')

    # For each subject, set the first timestamp to 0, and set the following timestamps to be relative to the first timestamp
    alpha_df['timestamp'] = alpha_df.groupby('subject')['timestamp'].transform(lambda x: x - x.min())
    # Downsample the EEG/alpha data to 1 Hz for plotting
    alpha_df = (
        alpha_df.assign(timestamp=alpha_df['timestamp'].astype(int))
        .groupby(['subject', 'timestamp'], as_index=False, observed=True)['alpha_power']
        .mean()
    )
    # Z-score the EEG/alpha data for each subject, to make the alpha power signal comparable across subjects
    alpha_df['alpha_power'] = alpha_df.groupby('subject')['alpha_power'].transform(lambda x: (x - x.mean()) / x.std())


    #%% Plotting
    print(f"Plotting alpha power for each subject and the mean alpha power across subjects...")
    # Plot the alpha power for each subject, and the mean alpha power across subjects
    fig = px.line(alpha_df, x='timestamp', y='alpha_power', color='subject', title='Parieto-occipital EEG Alpha Power Across Subjects', labels={'timestamp': 'Timestamp (s)', 'alpha_power': 'Alpha Power (z-score)'}, line_shape='linear')
    fig.update_traces(line=dict(width=1), opacity=0.5, showlegend=False)
    # Add vertical lines for the start and end of each video
    for video in videos['videos'].keys():
        for start_time, end_time in zip(videos['videos'][video]['events']['start'], videos['videos'][video]['events']['end']):
            fig.add_vline(x=start_time, line=dict(color='red', width=1, dash='dash'))
            fig.add_vline(x=end_time, line=dict(color='blue', width=1, dash='dash'))
            if video != 'black_transition':
                fig.add_annotation(x=(start_time + end_time) / 2, y=1.02, yref='paper', text=video, showarrow=False)
    # Add a line for the mean alpha power across subjects
    mean_alpha_df = alpha_df.groupby('timestamp', as_index=False)['alpha_power'].mean().rename(columns={'alpha_power': 'mean_alpha_power'})
    fig.add_scattergl(x=mean_alpha_df['timestamp'], y=mean_alpha_df['mean_alpha_power'], mode='lines', name='Mean Alpha Power', line=dict(color='black', width=4))
    # set the x-axis range to be from 0 to the maximum timestamp in the data
    fig.update_xaxes(range=[0, alpha_df['timestamp'].max()])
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
    fig.write_image(results_path / 'eeg_alpha_plot.png', scale=2, width=1200, height=800)
    #fig.write_html(group_results_dir / 'eeg_alpha_plot.html')
    print(f"Saved alpha power plot to {results_path / 'eeg_alpha_plot.png'}.")
    # Show the plot if requested
    if show_plots:
        fig.show()

    return fig



# %% Helpers


# %% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
if __name__ == "__main__":
    preprocess_eeg_alpha()
    plot_eeg_alpha()
