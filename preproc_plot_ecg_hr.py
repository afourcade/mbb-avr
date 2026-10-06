'''
Script to preprocess and plot the heart rate from the ECG data from the MBB-AVR dataset.

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 28.08.2026
Last update: 08.09.2026
'''
def preprocess_ecg_hr(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
                       data_dir = "F:/AffectiveVR/avr_physio/data",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False,
                       debug = False):
    """
    Preprocess the ECG data of the MBB-AVR dataset, and save the preprocessed heart rate signal for all subjects in a single dataframe.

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
    hr_df : pandas.DataFrame
        DataFrame containing the preprocessed heart rate signal for each subject.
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

    # Preprocessing options for ECG signal
    options = {
        'ecg': {
            'flip': True, # whether to flip the ECG signal (if R-peaks are detected as troughs)
            'filter': True, # whether to apply a bandpass filter to the ECG signal before peak detection
            'outlier_correction': True, # whether to apply outlier correction to the detected R-peaks
            'outlier_correction_method': 'Kubios', # method for outlier correction of the HR signal ('Kubios' or 'neurokit')
        },
    }

    #%% Loop over subjects

    # Collect per-subject HR rows, then concatenate into one long dataframe.
    hr_rows = []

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

        #%% ECG Preprocessing

        # Check if ECG signal is present in the data
        if 'cardiac' not in physio_df.columns:
            print(f"ECG signal not found in the data for subject {subject}. Skipping this subject.")
            continue

        # ECG rescaling
        # Neurokit expects the ECG signal to be in millivolts (mV). If the signal is in a different unit (e.g., microvolts), it needs to be rescaled to mV before applying the ECG processing functions.
        if physio_metadata['cardiac']['Units'] == 'V':
            print(f"ECG signal is in volts (V) for subject {subject}. Rescaling to millivolts (mV)...")
            ecg_df = physio_df['cardiac'].copy() * 1000 # scale and save ECG df (one data sample per row)
        else:
            ecg_df = physio_df['cardiac'].copy() # save ECG df (one data sample per row)                   
        ecg_arr = ecg_df.values # save array with ECG data samples
        
        # ECG flipping
        # Warning: might return a MemoryError if file is too long! 
        if options['ecg']['flip']:
            # Flip the ECG signal if inverted - set force to "False" checks whether the signal is inverted and, if so, flips it 
            # If `force` is set to `True`, inversion of the signal is applied regardless of whether it is detected as inverted.
            # If `show` is set to `True`, a plot of the original and inverted ECG signal is shown
            ecg_inverted, is_inverted = nk.ecg_invert(ecg_arr, sampling_rate=physio_sfreq, show=show_plots, force=False) 
            if is_inverted:
                ecg_arr = ecg_inverted.copy() 
                print(f"The original ECG signal for {subject} was inverted and has been now corrected.")

        # ECG filtering
        if options['ecg']['filter']:
            # Apply filtering to the ECG signal: 50 Hz powerline filter, 
            # 0.5 Hz 4th Butterworth high-pass filter, 30 Hz 4th Butterworth low-pass filter
            print(f"Applying bandpass filter to the ECG signal for subject {subject}...")
            ecg_clean = nk.signal_filter(ecg_arr, sampling_rate=physio_sfreq, lowcut=0.5, highcut=30, 
                                        method='butterworth', order=4, powerline=50, show=show_plots)
        else:
            ecg_clean = ecg_arr.copy()

        # R-peak detection
        print(f"Detecting R-peaks in the ECG signal for subject {subject}...")
        rpeaks_dict = detect_rpeaks(signal=ecg_clean, sfreq=physio_sfreq, correct_artifacts=True)

        if options['ecg']['outlier_correction']:
            # Apply outlier correction to the detected R-peaks
            print(f"Applying outlier correction ({options['ecg']['outlier_correction_method']} method) to the detected R-peaks for subject {subject}...")
            info, rpeaks_corrected = nk.signal_fixpeaks(rpeaks_dict['rpeaks_idx'], sampling_rate=physio_sfreq, method=options['ecg']['outlier_correction_method'], show=show_plots)
            rpeaks_dict['rpeaks_idx'] = rpeaks_corrected

        # Calculate heart rate from the detected R-peaks
        print(f"Calculating heart rate from the detected R-peaks for subject {subject}...")
        hr_values = nk.ecg_rate(rpeaks_dict['rpeaks_idx'], sampling_rate=physio_sfreq, desired_length=len(ecg_clean), interpolation_method='monotone_cubic')

        #%% Save the HR signal for this subject
        hr_df = pd.DataFrame({
            'subject': subject,
            'timestamp': physio_df['timestamp'].values,
            'hr': hr_values
        })


        # Append the subject's HR data to the list of rows
        hr_rows.append(hr_df)

    #%% Save the preprocessed HR signal for all subjects in a single dataframe
    # Concatenate all subjects' HR data into a single dataframe
    hr_df = pd.concat(hr_rows, ignore_index=True)

    derivatives_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving preprocessed HR signal for all subjects to {derivatives_dir / 'allsjs_ecg_hr_data.csv'}...")
    hr_df.to_csv(derivatives_dir / 'allsjs_ecg_hr_data.csv', index=False)
    print(f"Saved preprocessed HR signal for all subjects.")

    return hr_df

#%% Main function for plotting the HR signal for each subject and the mean SCL signal across subjects
def plot_ecg_hr(derivatives_dir = "F:/AffectiveVR/avr_physio/data/derivatives",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False, # whether to show the plots for visual inspection
                       debug = False):
    """
    Plot the HR signal of the MBB-AVR dataset, for each subject and the mean HR signal across subjects.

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
        Plotly figure object containing the HR signal for each subject and the mean HR signal across subjects.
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


    #%% Load the ECG/HR data
    print(f"Loading ECG/HR data from {derivatives_path}...")
    hr_df = pd.read_csv(derivatives_path / 'allsjs_ecg_hr_data.csv')

    # For each subject, set the first timestamp to 0, and set the following timestamps to be relative to the first timestamp
    hr_df['timestamp'] = hr_df.groupby('subject')['timestamp'].transform(lambda x: x - x.min())
    # Downsample the ECG/HR data to 1 Hz for plotting
    hr_df = (
        hr_df.assign(timestamp=hr_df['timestamp'].astype(int))
        .groupby(['subject', 'timestamp'], as_index=False, observed=True)['hr']
        .mean()
    )
    # Z-score the ECG/HR data for each subject, to make the HR signal comparable across subjects
    hr_df['hr'] = hr_df.groupby('subject')['hr'].transform(lambda x: (x - x.mean()) / x.std())


    #%% Plotting
    print(f"Plotting HR signal for each subject and the mean HR signal across subjects...")
    # Plot the HR signal for each subject, and the mean HR signal across subjects
    fig = px.line(hr_df, x='timestamp', y='hr', color='subject', title='ECG Heart Rate (HR) Across Subjects', labels={'timestamp': 'Timestamp (s)', 'hr': 'HR (z-score)'}, line_shape='linear')
    fig.update_traces(line=dict(width=1), opacity=0.5, showlegend=False)
    # Add vertical lines for the start and end of each video
    for video in videos['videos'].keys():
        for start_time, end_time in zip(videos['videos'][video]['events']['start'], videos['videos'][video]['events']['end']):
            fig.add_vline(x=start_time, line=dict(color='red', width=1, dash='dash'))
            fig.add_vline(x=end_time, line=dict(color='blue', width=1, dash='dash'))
            if video != 'black_transition':
                fig.add_annotation(x=(start_time + end_time) / 2, y=1.02, yref='paper', text=video, showarrow=False)
    # Add a line for the mean HR signal across subjects
    mean_hr_df = hr_df.groupby('timestamp', as_index=False)['hr'].mean().rename(columns={'hr': 'mean_hr'})
    fig.add_scattergl(x=mean_hr_df['timestamp'], y=mean_hr_df['mean_hr'], mode='lines', name='Mean HR', line=dict(color='black', width=4))
    # set the x-axis range to be from 0 to the maximum timestamp in the data
    fig.update_xaxes(range=[0, hr_df['timestamp'].max()])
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
    fig.write_image(results_path / 'ecg_hr_plot.png', scale=2, width=1200, height=800)
    #fig.write_html(group_results_dir / 'ecg_hr_plot.html')
    print(f"Saved HR plot to {results_path / 'ecg_hr_plot.png'}.")
    # Show the plot if requested
    if show_plots:
        fig.show()

    return fig



# %% Helpers

def detect_rpeaks(signal, sfreq, method='sleepecg', correct_artifacts=True):
    """ Detect R-peaks in ECG signal using specified method ('sleepecg' from Systole or 'neurokit' NeuroKit2) with (optional) automated R-peak correction methods.

        Parameters:
        -----------
        signal : array-like
            The ECG signal (e.g., 'ecg_clean' if filtered, or 'ecg_arr' if raw)
        sfreq : float
            The sampling frequency of the ECG signal.
        method : {'sleepecg', 'neurokit'}, optional
            The method used for R-peak detection. Default is 'sleepecg'.
        correct_artifacts : bool, optional
            Whether to implemented automated artifacts correction in the R-peaks detection. Default is True.

        Returns:
        --------
        dict:
            - 'rpeaks_idx' (array): indices of the detected R-peaks.
            - 'rpeaks_bool' (array): boolean array indicating the presence of R-peaks, of the same length as the input signal.
            - 'info' (dict): additional info about the detection and correction methods. If 'neurokit', it corresponds to the default info dictionary returned by nk.ecg_peaks().
                - 'method_peaks': method used for R-peak detection
                - 'ECG_R_Peaks' (array): peak indices
                - 'ECG_R_Peaks_Uncorrected' (array): uncorrected R-peak indices (only if correct_artifacts=True)
                - 'ectopic_idx_uncorr', 'long_idx_uncorr', 'short_idx_uncorr', 'extra_idx_uncorr', 'missed_idx_uncorr' (arrays): indices of artifacts types before correction. Only if 'sleepecg' is used.
                - 'info_correction' (dict): number of extra and missed peaks corrected. Only if 'sleepecg' is used.

        Raises:
        -------
        ValueError: 
            If an unsupported method other than 'sleepecg' or 'neurokit' is specified.

        Examples:
        ---------
        >>> # Using default method 'sleepecg' for R-peak detection with artifacts correction
        >>> detect_rpeaks(ecg_signal, sfreq, method='sleepecg')
        {'rpeaks_idx': array([ 567,  1307,  2046, ...]),
        'rpeaks_bool': array([False, False, False, ...]),
        'info': {'method_peaks': 'sleepecg',
                'ECG_R_Peaks_Uncorrected': array([ 567,  1310,  2046, ...]
                'ECG_R_Peaks': array([ 567,  1307,  2046, ...]),
                'ectopic_idx_uncorr': array([ 24,  85, 225, ...]),
                'long_idx_uncorr': array([ 194,  201,  251, ...]),
                'short_idx_uncorr': array([ 16,   84,  207, ...]),
                'extra_idx_uncorr': array([ 92,  171,  226, ...]),
                'missed_idx_uncorr': array([ 209,  1264,  2692, ...]),
                'info_correction': {'extra': 2,
                                    'missed': 27}}}
    """
    import neurokit2 as nk
    from systole.detection import ecg_peaks, rr_artefacts
    from systole.utils import input_conversion
    from systole.correction import correct_peaks 

    if method == 'sleepecg': # use Systole ecg_peaks(method='sleepecg')

        # Detect R-peaks
        signal, rpeaks_bool = ecg_peaks(signal=signal, method=method, sfreq=sfreq, new_sfreq=sfreq)

        # Convert from boolean peaks array to peaks indices
        rpeaks = input_conversion(rpeaks_bool, input_type="peaks", output_type="peaks_idx", sfreq=sfreq)

        # Initialize info dict with used method and R-peak indices
        info = {'method_peaks': method,
                'automated_correction': str(correct_artifacts), 
                'ECG_R_Peaks': rpeaks}

        if correct_artifacts: # check if automated artifacts correction is requested

            # Save uncorrected R-peak indices in info dict
            info['ECG_R_Peaks_Uncorrected'] = rpeaks

        # Detect artifacts in RR series (ectopic, long, short, missed, extra)
        artefacts = rr_artefacts(rpeaks_bool, input_type="peaks")

        # Extract idx of each artifacts type before applying correction
        artefacts_types = ['ectopic', 'long', 'short', 'extra', 'missed']
        for artefact in artefacts_types:
            idx = input_conversion(artefacts[artefact], input_type="peaks", output_type="peaks_idx", sfreq=sfreq)

            info[f'{artefact}_idx_uncorr'] = idx

        # Apply automated artifacts correction using Sytole correct_peaks()
        info_correction = correct_peaks(rpeaks_bool)
        rpeaks_bool = info_correction['clean_peaks']
        rpeaks = input_conversion(info_correction['clean_peaks'], input_type="peaks", output_type="peaks_idx", sfreq=sfreq)

        # Save corrected R-peak indices, extra and missed peaks in info dict
        info['ECG_R_Peaks'] = rpeaks
        info['info_correction'] = {
            'extra': info_correction['extra'],
            'missed': info_correction['missed']
        }

        return {'rpeaks_idx': rpeaks,
                'rpeaks_bool': rpeaks_bool,
                'info': info}


    elif method == 'neurokit': # use NeuroKit2 nk.ecg_peaks(method='neurokit')

        # Detect R-peaks
        rpeaks_bin, info = nk.ecg_peaks(signal, sampling_rate=sfreq, method=method,
                                        correct_artifacts=correct_artifacts)

        # Save R-peak indices (corrected or uncorrected, depending on selected option)
        # and boolean vector in info dict
        rpeaks = info['ECG_R_Peaks']
        rpeaks_bool = rpeaks_bin['ECG_R_Peaks'].astype('bool').values

        # Add field for whether automated artifacts correction was performed
        info['automated_correction'] = str(correct_artifacts)

        return {'rpeaks_idx': rpeaks,
                'rpeaks_bool': rpeaks_bool,
                'info': info}

    else:
        raise ValueError("Wrong method! R-peak detection method should be either 'sleepecg' or 'neurokit'")

# %% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
if __name__ == "__main__":
    preprocess_ecg_hr()
    plot_ecg_hr()
