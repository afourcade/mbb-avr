'''
Script to preprocess and plot an index of head rotational movement (quaternion angular velocity) from the head motion data from the MBB-AVR dataset.

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 02.09.2026
Last update: 08.09.2026
'''
def preprocess_motion_rotmov(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
                       data_dir = "F:/AffectiveVR/avr_physio/data",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False,
                       debug = False):
    """
    Preprocess the head motion data of the MBB-AVR dataset, and save the preprocessed rotational movement index for all subjects in a single dataframe.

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
    rotmov_df : pandas.DataFrame
        DataFrame containing the preprocessed rotational movement index for each subject.
    """
    #%% Import necessary libraries
    import numpy as np
    import pandas as pd
    import os, json
    from pathlib import Path
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    from scipy.signal import butter, filtfilt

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

    # Preprocessing options for MOTION signal
    options = {
        'motion': {
            'filter': True,  # Whether to apply a low-pass filter to the motion data
            'filter_cutoff': 8,  # Cutoff frequency for the low-pass filter (Hz)
        },
    }

    #%% Loop over subjects

    # Collect per-subject rotational movement rows, then concatenate into one long dataframe.
    rotmov_rows = []

    for subject in subjects:
        print(f"Processing subject {subject}...")

        # Define paths
        beh_path = data_dir / subject / 'beh'
        motion_path = data_dir / subject / 'motion'

        # Load event data (in tsv format)
        events_file = beh_path / f"{subject}_task-{task}_events.tsv"
        events_df = pd.read_csv(events_file, sep='\t')
        # Extract the beginning and end of the video sequences from the events data (first start_spaceship and last end_spaceship)
        start_time = events_df[events_df['trial_type'] == 'start_spaceship']['onset'].min()
        end_time = events_df[events_df['trial_type'] == 'end_spaceship']['onset'].max()
        if pd.isna(start_time) or pd.isna(end_time):
            print(f"Start or end time of the video sequence not found in the events data for subject {subject}.")
            break

        # Load the motion data (in tsv format)
        motion_data_file = motion_path / f"{subject}_task-{task}_tracksys-headmovement_motion.tsv.gz"
        # check if motion data file exists
        if not motion_data_file.exists():
            print(f"Motion data file not found for subject {subject}. Skipping this subject.")
            continue

        motion_df = pd.read_csv(motion_data_file, sep='\t', compression='gzip')

        # Load the motion metadata (in json format)
        motion_metadata_file = motion_path / f"{subject}_task-{task}_tracksys-headmovement_motion.json"
        with open(motion_metadata_file, 'r') as f:
            motion_metadata = json.load(f)

        # Load the motion channel tsv data (in tsv format)
        motion_channel_data_file = motion_path / f"{subject}_task-{task}_tracksys-headmovement_channels.tsv"
        motion_channel_df = pd.read_csv(motion_channel_data_file, sep='\t')
        # keep only the rows corresponding to the rotation channels (Roll, Pitch, Yaw)
        motion_channel_df = motion_channel_df[motion_channel_df['name'].isin(['Roll', 'Pitch', 'Yaw'])]

        # Load the motion channel metadata (in json format)
        motion_channel_metadata_file = motion_path / f"{subject}_task-{task}_tracksys-headmovement_channels.json"
        with open(motion_channel_metadata_file, 'r') as f:
            motion_channel_metadata = json.load(f)

        # Get column names from the metadata
        motion_columns = motion_metadata['Columns']
        # Add column names as a header to the motion_df dataframe
        motion_df.columns = motion_columns

        # Extract the motion data during the video sequence (between start_time and end_time)
        motion_df = motion_df[(motion_df['timestamp'] >= start_time) & (motion_df['timestamp'] <= end_time)]

        # Get the sampling frequency of the motion data from the metadata
        motion_sfreq = motion_metadata['SamplingFrequency']

        # Get the rotation order from the motion channel metadata
        rotation_order = motion_channel_metadata['reference_frame']['Levels']['global']['RotationOrder'].lower()  # convert to lowercase for consistency

        # Get the components of the rotation order (e.g., 'x', 'y', 'z')
        rotation_components = list(rotation_order)
        # In the motion_channel_df, get the list of names of the rotation channels (e.g., 'Roll', 'Pitch', 'Yaw') in the order of rotation_components
        rotation_channel_names = [motion_channel_df[motion_channel_df['component'] == comp]['name'].values[0] for comp in rotation_components]

        #%% MOTION Preprocessing

        # Check if MOTION rotation (Pitch, Roll, Yaw) is present in the data
        if not all(col in motion_df.columns for col in rotation_channel_names):
            print(f"MOTION head rotation signal not found in the data for subject {subject}. Skipping this subject.")
            continue

        # Extract the rotation channels from the motion_df dataframe, in the order of rotation_channel_names
        rotmov_df = motion_df[rotation_channel_names].copy()
        rotmov_arr = rotmov_df.values
        
        # MOTION filtering
        if options['motion']['filter']:
            # Apply a low-pass filter to the motion data
            print(f"Applying low-pass filter to the motion data for subject {subject} (cutoff frequency: {options['motion']['filter_cutoff']} Hz).")
            rotmov_arr_unwrapped = np.unwrap(rotmov_arr, period=360, axis=0)
            low_filter = butter(4, options['motion']['filter_cutoff'], fs=motion_sfreq, btype='lowpass', analog=False)
            rotmov_arr = filtfilt(low_filter[0], low_filter[1], rotmov_arr_unwrapped, axis=0)

        # Compute the rotational movement index (ROTMOV) as the angular velocity between consecutive quaternions
        print(f"Computing the rotational movement index (quaternion angular velocity) for subject {subject}...")
        dt = 1 / motion_sfreq  # time step in seconds
        rots = R.from_euler(rotation_order, rotmov_arr, degrees=True)   # order matches the rotation_order
        dtheta_deg = np.zeros(len(rots))
        rel = rots[:-1].inv() * rots[1:]
        dtheta_deg[1:] = np.degrees(rel.magnitude())
        angular_velocity_deg_s = dtheta_deg / dt  

        #%% Save the MOTION rotational movement signal for this subject
        rotmov_df = pd.DataFrame({
            'subject': subject,
            'timestamp': motion_df['timestamp'].values,
            'rotmov': angular_velocity_deg_s
        })

        # Append the subject's MOTION data to the list of rows
        rotmov_rows.append(rotmov_df)

    #%% Save the preprocessed MOTION signal for all subjects in a single dataframe
    # Concatenate all subjects' MOTION data into a single dataframe
    rotmov_df = pd.concat(rotmov_rows, ignore_index=True)

    derivatives_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving preprocessed MOTION signal for all subjects to {derivatives_dir / 'allsjs_rotmov_data.csv'}...")
    rotmov_df.to_csv(derivatives_dir / 'allsjs_rotmov_data.csv', index=False)
    print(f"Saved preprocessed MOTION signal for all subjects.")

    return rotmov_df


#%% Main function for plotting the MOTION signal for each subject and the mean MOTION signal across subjects
def plot_motion_rotmov(derivatives_dir = "F:/AffectiveVR/avr_physio/data/derivatives",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False, # whether to show the plots for visual inspection
                       debug = False):
    """
    Plot the MOTION signal of the MBB-AVR dataset, for each subject and the mean MOTION signal across subjects.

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
        Plotly figure object containing the MOTION head rotation signal for each subject and the mean MOTION signal across subjects.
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

    #%% Load the MOTION/ROTMOV data
    print(f"Loading MOTION data from {derivatives_path}...")
    rotmov_df = pd.read_csv(derivatives_path / 'allsjs_rotmov_data.csv')

    # For each subject, set the first timestamp to 0, and set the following timestamps to be relative to the first timestamp
    rotmov_df['timestamp'] = rotmov_df.groupby('subject')['timestamp'].transform(lambda x: x - x.min())
    # Downsample the MOTION/ROTMOV data to 1 Hz for plotting
    rotmov_df = (
        rotmov_df.assign(timestamp=rotmov_df['timestamp'].astype(int))
        .groupby(['subject', 'timestamp'], as_index=False, observed=True)['rotmov']
        .mean()
    )
    # Z-score the MOTION/ROTMOV data for each subject, to make the rotational movement signal comparable across subjects
    rotmov_df['rotmov'] = rotmov_df.groupby('subject')['rotmov'].transform(lambda x: (x - x.mean()) / x.std())


    #%% Plotting
    print(f"Plotting MOTION signal for each subject and the mean MOTION signal across subjects...")
    # Plot the MOTION signal for each subject, and the mean MOTION signal across subjects
    fig = px.line(rotmov_df, x='timestamp', y='rotmov', color='subject', title='Rotational Angular Velocity Across Subjects', labels={'timestamp': 'Timestamp (s)', 'rotmov': 'Rotational Angular Velocity (z-score)'}, line_shape='linear')
    fig.update_traces(line=dict(width=1), opacity=0.5, showlegend=False)
    # Add vertical lines for the start and end of each video
    for video in videos['videos'].keys():
        for start_time, end_time in zip(videos['videos'][video]['events']['start'], videos['videos'][video]['events']['end']):
            fig.add_vline(x=start_time, line=dict(color='red', width=1, dash='dash'))
            fig.add_vline(x=end_time, line=dict(color='blue', width=1, dash='dash'))
            if video != 'black_transition':
                fig.add_annotation(x=(start_time + end_time) / 2, y=1.02, yref='paper', text=video, showarrow=False)
    # Add a line for the mean MOTION signal across subjects
    mean_rotmov_df = rotmov_df.groupby('timestamp', as_index=False)['rotmov'].mean().rename(columns={'rotmov': 'mean_rotmov'})
    fig.add_scattergl(x=mean_rotmov_df['timestamp'], y=mean_rotmov_df['mean_rotmov'], mode='lines', name='Mean Angular Velocity', line=dict(color='black', width=4))
    # set the x-axis range to be from 0 to the maximum timestamp in the data
    fig.update_xaxes(range=[0, rotmov_df['timestamp'].max()])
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
    fig.write_image(results_path / 'rotmov_plot.png', scale=2, width=1200, height=800)
    #fig.write_html(group_results_dir / 'rotmov_plot.html')
    print(f"Saved MOTION plot to {results_path / 'rotmov_plot.png'}.")
    # Show the plot if requested
    if show_plots:
        fig.show()

    return fig



# %% Helpers



# %% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
if __name__ == "__main__":
    preprocess_motion_rotmov()
    plot_motion_rotmov()