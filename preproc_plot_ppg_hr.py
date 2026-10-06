'''
Script to preprocess and plot the heart rate from the PPG data from the MBB-AVR dataset.

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 28.08.2026
Last update: 08.09.2026
'''
def preprocess_ppg_hr(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
                       data_dir = "F:/AffectiveVR/avr_physio/data",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False,
                       debug = False):
    """
    Preprocess the PPG data of the MBB-AVR dataset, and save the preprocessed heart rate signal for all subjects in a single dataframe.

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
    from systole.detection import find_clipping, interpolate_clipping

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
        'ppg': {
            'normalize': True, # whether to normalize the PPG signal (e.g., z-score normalization) before quality assessment
            'filter': True, # whether to apply a bandpass filter to the PPG signal before quality assessment
            'filter_method': 'elgendi', # method for filtering the PPG signal ['elgendi', 'langevin2021', 'goda2024']
            'clip_artifacts_correct': True, # PPG clipping artifacts detection and interpolation
            'correct_artifacts_nk': True, # whether to apply NeuroKit2's automated artifacts correction to the detected PPG peaks
            'correct_artifacts_sys': True, # whether to apply Systole's automated artifacts correction to the detected PPG peaks
            'n_iterations': 1 # number of detection-correction iterations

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

        #%% PPG Preprocessing

        # Check if PPG signal is present in the data
        if 'ppg' not in physio_df.columns:
            print(f"PPG signal not found in the data for subject {subject}. Skipping this subject.")
            continue

        ppg_arr = physio_df['ppg'].values

        # PPG normalization
        if options['ppg']['normalize']:
            print(f"Normalizing the PPG signal for subject {subject}...")
            # Get min and max values from PPG signal
            ppg_min = np.min(ppg_arr)
            ppg_max = np.max(ppg_arr)
            # Perform the normalization between -1 and 1
            ppg_arr = 2 * ((ppg_arr - ppg_min) / (ppg_max - ppg_min)) - 1
        
        # PPG filtering
        if options['ppg']['filter']:
            print(f"Applying bandpass filter to the PPG signal for subject {subject}...")
            ppg_clean = nk.ppg_clean(ppg_arr, sampling_rate=physio_sfreq, method=options['ppg']['filter_method'])
            # If more aggressive filtering is needed, use the method 'langevin2021' instead
        else:
            ppg_clean = ppg_arr.copy()    

        # Correcting PPG clipping artifacts
        if options['ppg']['clip_artifacts_correct']:
            # Find max and/or min threshold of clipping artifacts, if present, otherwise return None
            min_threshold, max_threshold = find_clipping(signal=ppg_clean)
            # Clean PPG signal from clipping artifacts filling missing segments via interpolation (default = 'cubic')
            ppg_clip_clean = interpolate_clipping(signal=ppg_clean, 
                                                min_threshold=min_threshold, 
                                                max_threshold=max_threshold)
        else:
            ppg_clip_clean = ppg_clean.copy() 

        # PPG peak detection
        print(f"Detecting PPG peaks for subject {subject}...")
        # Call the function for PPG peak detection and (optionally) artifact correction
        ppg_peaks_result = detect_ppg_peaks(signal=ppg_clip_clean, sfreq=physio_sfreq, method='elgendi', 
                                                correct_artifacts_nk=options['ppg']['correct_artifacts_nk'], 
                                                correct_artifacts_sys=options['ppg']['correct_artifacts_sys'], n_iterations=options['ppg']['n_iterations'])

        # Extract the values
        peaks_idx = ppg_peaks_result['ppg_peaks_idx']
        peaks_bool = ppg_peaks_result['ppg_peaks_bool']
        info = ppg_peaks_result['ppg_peaks_info']

        # Calculate heart rate from the detected PPG peaks
        print(f"Calculating heart rate from the detected PPG peaks for subject {subject}...")
        hr_values = nk.signal_rate(peaks_idx, sampling_rate=physio_sfreq, desired_length=len(ppg_clip_clean))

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
    print(f"Saving preprocessed HR signal for all subjects to {derivatives_dir / 'allsjs_ppg_hr_data.csv'}...")
    hr_df.to_csv(derivatives_dir / 'allsjs_ppg_hr_data.csv', index=False)
    print(f"Saved preprocessed HR signal for all subjects.")

    return hr_df

#%% Main function for plotting the HR signal for each subject and the mean HR signal across subjects
def plot_ppg_hr(derivatives_dir = "F:/AffectiveVR/avr_physio/data/derivatives",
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
    hr_df = pd.read_csv(derivatives_path / 'allsjs_ppg_hr_data.csv')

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
    fig = px.line(hr_df, x='timestamp', y='hr', color='subject', title='PPG Heart Rate (HR) Across Subjects', labels={'timestamp': 'Timestamp (s)', 'hr': 'HR (z-score)'}, line_shape='linear')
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
    fig.write_image(results_path / 'ppg_hr_plot.png', scale=2, width=1200, height=800)
    #fig.write_html(group_results_dir / 'ppg_hr_plot.html')
    print(f"Saved HR plot to {results_path / 'ppg_hr_plot.png'}.")
    # Show the plot if requested
    if show_plots:
        fig.show()

    return fig



# %% Helpers

# Define a custom function for PPG peak detection:
# using NeuroKit2 ppg_peaks(method='elgendi') as default, with automated artifact correction, 
# plus (optional) additional step of peak correction using Systole's correct_peaks()

def detect_ppg_peaks(signal, sfreq, method='elgendi', correct_artifacts_nk=True, 
                      correct_artifacts_sys=True, n_iterations=1):
    """
    Detect pulse peaks in PPG signal using the specified method with optional artifact correction.

    Parameters:
    -----------
    signal : array-like
        The PPG signal (e.g., 'ppg_clean' if filtered, or 'ppg_raw' if raw).
    sfreq : float
        The sampling frequency of the PPG signal.
    method : {'elgendi', 'bishop'}, optional
        The method used for pulse peak detection. Default is 'elgendi'.
    correct_artifacts_nk : bool, optional
        Whether to apply automated artifacts correction in the PPG peak detection, 
        using NeuroKit2 method by Lipponen & Tarvainen (2019). Default is True.
    correct_artifacts_sys : bool, optional
        Whether to apply PPG peak correction using Systole's correct_peaks(). Default is True.
    n_iterations : int, optional
        If correct_artifacts_sys is True, specify how many iterations to perform. Default is 1.

    Returns:
    --------
    dict containing:
        - 'ppg_peaks_idx' (array): Indices of the detected pulse peaks.
        - 'ppg_peaks_bool' (array): Boolean array indicating the presence of pulse peaks.
        - 'ppg_peaks_info' (dict): Additional info about the detection and correction methods, artifacts, corrected artifacts, and uncorrected peaks.
    """
    import numpy as np
    import neurokit2 as nk
    from systole.detection import rr_artefacts
    from systole.utils import input_conversion
    from systole.correction import correct_peaks

    # Initialize info dict with detection method
    info = {
        'method_peaks': method,
        'peaks_correction_neurokit': str(correct_artifacts_nk),
        'peaks_correction_systole': str(correct_artifacts_sys)
    }

    # Detect PPG peaks without any automated peaks correction
    uncorr_peaks_df, uncorr_peaks_info = nk.ppg_peaks(signal, sampling_rate=sfreq, 
                                                      method=method, correct_artifacts=False)
    info['PPG_Peaks_Uncorrected'] = uncorr_peaks_info['PPG_Peaks']
    uncorr_peaks_bool = np.array(uncorr_peaks_df['PPG_Peaks'])

    # Temporary saving boolean and idx of uncorrected peaks
    peaks_bool_tmp = uncorr_peaks_bool
    peaks_idx_tmp = uncorr_peaks_info['PPG_Peaks']

    # Detect artifacts in RR series (ectopic, long, short, missed, extra)
    artifacts = rr_artefacts(peaks_bool_tmp, input_type='peaks')

    # Convert each artifact type from bool to idx before applying correction
    artifact_types = ['ectopic', 'long', 'short', 'extra', 'missed']
    for artifact in artifact_types:
        idx = input_conversion(artifacts[artifact], input_type='peaks', output_type='peaks_idx', sfreq=sfreq)
        info[f'{artifact}_idx_uncorr'] = idx

    # Optional: apply PPG peak detection using NeuroKit2's automated artifacts correction
    # if correct_artifacts_nk is set to True (default)
    if correct_artifacts_nk:
        peaks_nk_df, peaks_nk_info = nk.ppg_peaks(signal, sampling_rate=sfreq, method=method, 
                                                  correct_artifacts=correct_artifacts_nk)   
        peaks_nk_bool = np.array(peaks_nk_df['PPG_Peaks'])
        peaks_nk_idx = peaks_nk_info['PPG_Peaks']

        # Temporary saving boolean and idx of NeuroKit corrected peaks
        peaks_bool_tmp = peaks_nk_bool
        peaks_idx_tmp = peaks_nk_idx

    # Optional: apply artifacts correction using Systole correct_peaks() function, 
    # if correct_artifacts_sys is set to True (default)
    if correct_artifacts_sys:
        
        # Check if automated artifacts correction using NeuroKit2 was previously performed
        peaks_bool = peaks_nk_bool if correct_artifacts_nk else uncorr_peaks_bool
        
        # Correct artifacts using Systole’s correct_peaks() function
        info_correction = correct_peaks(peaks_bool, n_iterations=n_iterations) # add verbose=False to stop from printing steps
        peaks_sys_bool = info_correction['clean_peaks']
        peaks_sys_idx = input_conversion(peaks_sys_bool, input_type='peaks', output_type='peaks_idx', sfreq=sfreq)
        
        # Add correction details to the info dictionary
        info['info_correction_systole'] = {
            'extra': info_correction['extra'],
            'missed': info_correction['missed']
        }
        
        # Temporary saving boolean and idx of Systole corrected peaks
        peaks_bool_tmp = peaks_sys_bool
        peaks_idx_tmp = peaks_sys_idx
    
    return {'ppg_peaks_idx': peaks_idx_tmp, 
            'ppg_peaks_bool': peaks_bool_tmp, 
            'ppg_peaks_info': info}

# %% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
if __name__ == "__main__":
    preprocess_ppg_hr()
    plot_ppg_hr()
