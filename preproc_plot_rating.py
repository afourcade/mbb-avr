'''
Script to preprocess and plot the affective ratings from the ECG data from the MBB-AVR dataset.

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 28.08.2026
Last update: 28.08.2026
'''
def preprocess_rating(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
                       data_dir = "F:/AffectiveVR/avr_physio/data",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False,
                       debug = False):
    """
    Preprocess the affective ratings of the MBB-AVR dataset, and save the preprocessed ratings for all subjects in a single dataframe.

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
    rating_df : pandas.DataFrame
        DataFrame containing the preprocessed affective ratings for each subject.
    """
    #%% Import necessary libraries
    import numpy as np
    import pandas as pd
    import os, json
    from pathlib import Path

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

    # Preprocessing options for affective ratings
    options = {
        'rating': {
        },
    }

    #%% Loop over subjects

    # Collect per-subject rating rows, then concatenate into one long dataframe.
    rating_rows = []

    for subject in subjects:
        print(f"Processing subject {subject}...")

        # Define paths
        beh_path = data_dir / subject / 'beh'

        # Load event data (in tsv format)
        events_file = beh_path / f"{subject}_task-{task}_events.tsv"
        events_df = pd.read_csv(events_file, sep='\t')
        # Extract the beginning and end of the video sequences from the events data (first start_spaceship and last end_spaceship)
        start_time = events_df[events_df['trial_type'] == 'start_spaceship']['onset'].min()
        end_time = events_df[events_df['trial_type'] == 'end_spaceship']['onset'].max()
        if pd.isna(start_time) or pd.isna(end_time):
            print(f"Start or end time of the video sequence not found in the events data for subject {subject}.")
            break

        # Load the rating data (in tsv format)
        rating_data_file = beh_path / f"{subject}_task-{task}_beh.tsv.gz"
        # check if rating data file exists
        if not rating_data_file.exists():
            print(f"Rating data file not found for subject {subject}. Skipping this subject.")
            continue

        rating_df = pd.read_csv(rating_data_file, sep='\t', compression='gzip')

        # Load the rating metadata (in json format)
        rating_metadata_file = beh_path / f"{subject}_task-{task}_beh.json"
        with open(rating_metadata_file, 'r') as f:
            rating_metadata = json.load(f)

        # Get column names from the metadata
        rating_columns = rating_metadata['Columns']
        # Add column names as a header to the rating_df dataframe
        rating_df.columns = rating_columns

        # Extract the rating data during the video sequence (between start_time and end_time)
        rating_df = rating_df[(rating_df['timestamp'] >= start_time) & (rating_df['timestamp'] <= end_time)]

        #%% Rating Preprocessing
        # None
        #%% Save the rating data for this subject
        rating_df = pd.DataFrame({
            'subject': subject,
            'timestamp': rating_df['timestamp'].values,
            'valence': rating_df['valence'].values,
            'arousal': rating_df['arousal'].values,
        })

        # Append the subject's rating data to the list of rows
        rating_rows.append(rating_df)

    #%% Save the preprocessed rating data for all subjects in a single dataframe
    # Concatenate all subjects' rating data into a single dataframe
    rating_df = pd.concat(rating_rows, ignore_index=True)

    derivatives_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving preprocessed rating data for all subjects to {derivatives_dir / 'allsjs_rating_data.csv'}...")
    rating_df.to_csv(derivatives_dir / 'allsjs_rating_data.csv', index=False)
    print(f"Saved preprocessed rating data for all subjects.")

    return rating_df


#%% Main function for plotting the rating data for each subject and the mean rating data across subjects
def plot_rating(derivatives_dir = "F:/AffectiveVR/avr_physio/data/derivatives",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False, # whether to show the plots for visual inspection
                       debug = False):
    """
    Plot the affective ratings of the MBB-AVR dataset, for each subject and the mean rating data across subjects.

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
        Plotly figure object containing the affective ratings for each subject and the mean rating data across subjects.
    """

    #%% Import necessary libraries
    import pandas as pd
    from pathlib import Path
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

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
    results_path.mkdir(parents=True, exist_ok=True)



    #%% Load the affective rating data
    print(f"Loading affective rating data from {derivatives_path}...")
    rating_df = pd.read_csv(derivatives_path / 'allsjs_rating_data.csv')

    # For each subject, set the first timestamp to 0, and set the following timestamps to be relative to the first timestamp
    rating_df['timestamp'] = rating_df.groupby('subject')['timestamp'].transform(lambda x: x - x.min())
    # Downsample the affective rating data to 1 Hz for plotting
    rating_df = (
        rating_df.assign(timestamp=rating_df['timestamp'].astype(int))
        .groupby(['subject', 'timestamp'], as_index=False, observed=True)[['valence', 'arousal']]
        .mean()
    )
    # Z-score both rating dimensions for each subject, to make them comparable across subjects.
    for rating_type in ['valence', 'arousal']:
        rating_df[rating_type] = rating_df.groupby('subject')[rating_type].transform(
            lambda values: (values - values.mean()) / values.std()
        )


    #%% Plotting
    print(f"Plotting rating data for each subject and the mean rating data across subjects...")
    # Plot the rating data for each subject, and the mean rating data across subjects. One subplot for valence and one subplot for arousal.
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=('Valence', 'Arousal'),
    )
    for subject in rating_df['subject'].unique():
        subject_rating_df = rating_df[rating_df['subject'] == subject]
        for row, rating_type in enumerate(['valence', 'arousal'], start=1):
            fig.add_trace(
                go.Scattergl(
                    x=subject_rating_df['timestamp'],
                    y=subject_rating_df[rating_type],
                    mode='lines',
                    name=subject,
                    showlegend=False,
                    line=dict(width=1),
                    opacity=0.5,
                ),
                row=row,
                col=1,
            )
    # Add vertical lines for the start and end of each video
    for video in videos['videos'].keys():
        for start_time, end_time in zip(videos['videos'][video]['events']['start'], videos['videos'][video]['events']['end']):
            fig.add_vline(x=start_time, row='all', col=1, line=dict(color='red', width=1, dash='dash'))
            fig.add_vline(x=end_time, row='all', col=1, line=dict(color='blue', width=1, dash='dash'))
            if video != 'black_transition':
                fig.add_annotation(
                    x=(start_time + end_time) / 2,
                    y=1.02,
                    yref='paper',
                    text=video,
                    showarrow=False,
                )
    # Add a line for the mean rating data across subjects
    mean_rating_df = rating_df.groupby('timestamp', as_index=False)[['valence', 'arousal']].mean()
    for row, rating_type in enumerate(['valence', 'arousal'], start=1):
        fig.add_trace(
            go.Scattergl(
                x=mean_rating_df['timestamp'],
                y=mean_rating_df[rating_type],
                mode='lines',
                name='Mean Rating',
                showlegend=row == 1,
                line=dict(color='black', width=4),
            ),
            row=row,
            col=1,
        )
    # set the x-axis range to be from 0 to the maximum timestamp in the data
    fig.update_xaxes(range=[0, rating_df['timestamp'].max()], title_text='Timestamp (s)', row=2, col=1)
    fig.update_yaxes(title_text='Valence (z-score)', row=1, col=1)
    fig.update_yaxes(title_text='Arousal (z-score)', row=2, col=1)
    # white background and black grid lines and tight layout
    fig.update_layout(
        plot_bgcolor='white',
        xaxis=dict(showgrid=True, gridcolor='lightgrey', showline=True, linecolor='black', linewidth=1),
        xaxis2=dict(showgrid=True, gridcolor='lightgrey', showline=True, linecolor='black', linewidth=1),
        yaxis=dict(showgrid=True, gridcolor='lightgrey', showline=True, linecolor='black', linewidth=1),
        yaxis2=dict(showgrid=True, gridcolor='lightgrey', showline=True, linecolor='black', linewidth=1),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    # set the y-axis range to be from -4 to 4 (z-score range)
    fig.update_yaxes(range=[-4, 4], row=1, col=1)
    fig.update_yaxes(range=[-4, 4], row=2, col=1)
    # save the plot as an PNG file
    fig.write_image(results_path / 'rating_plot.png', scale=2, width=1200, height=800)
    #fig.write_html(group_results_dir / 'rating_plot.html')
    print(f"Saved rating plot to {results_path / 'rating_plot.png'}.")
    # Show the plot if requested
    if show_plots:
        fig.show()

    return fig



# %% Helpers


# %% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
if __name__ == "__main__":
    #preprocess_rating()
    plot_rating()
