'''
Script to preprocess and plot the pupil diameter from the pupillometry data from the MBB-AVR dataset.

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 27.08.2026
Last update: 08.09.2026
'''
def preprocess_pupil_diameter(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
                              data_dir = "F:/AffectiveVR/avr_physio/data",
                              results_dir = "F:/AffectiveVR/avr_physio/results",
                              debug = False):
    """
    Preprocess the pupil diameter data of the MBB-AVR dataset, and save the preprocessed signal for all subjects in a single dataframe.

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
    pupil_df : pandas.DataFrame
        DataFrame containing the preprocessed pupil diameter signal for each subject.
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

    # Preprocessing options for pupil diameter signal
    options = {
            'pupil': {
                'eye': 1, # which eye to use for the pupil data (1 = left eye, 2 = right eye, 3 = both eyes)
                'flag_invalid': True, # whether to flag value indicating invalid pupil diameter data
                'invalid_range': (1.5, 9.0), # plausible pupil diameter in mm;
                'blink_margin_ms': 100.0, # ms nulled on both sides of every missing/invalid run, to remove eyelid opening/closing distortion around blinks.
                'outlier_rejection': True, # whether to reject outliers based on pupil speed
                'outlier_n_mad': 4, # number of median absolute deviations to use
                'interpolate_missing': True, # whether to interpolate missing values
                'interpolate_max_gap_ms': 750.0, # maximum gap to interpolate in ms
                'smooth': True, # whether to smooth the pupil diameter signal
                'smooth_cutoff_hz': 4.0, # cutoff frequency for the low-pass filter in Hz
            }
        }  

    
    #%% Loop over subjects

    # Collect per-subject pupil diameter rows, then concatenate into one long dataframe.
    pupil_rows = []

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

        # Load the eye-tracking data (in tsv format)
        eyetrack_data_file = beh_path / f"{subject}_task-{task}_recording-eye{options['pupil']['eye']}_physio.tsv.gz"
        # check if physio data file exists
        if not eyetrack_data_file.exists():
            print(f"Eye-tracking data file not found for subject {subject}. Skipping this subject.")
            continue

        eyetrack_df = pd.read_csv(eyetrack_data_file, sep='\t', compression='gzip')

        # Load the pupil metadata (in json format)
        eyetrack_metadata_file = beh_path / f"{subject}_task-{task}_recording-eye{options['pupil']['eye']}_physio.json"
        with open(eyetrack_metadata_file, 'r') as f:
            eyetrack_metadata = json.load(f)

        # Get column names from the metadata
        eyetrack_columns = eyetrack_metadata['Columns']
        # Add column names as a header to the eyetrack_df dataframe
        eyetrack_df.columns = eyetrack_columns

        # Extract the physio data during the video sequence (between start_time and end_time)
        eyetrack_df = eyetrack_df[(eyetrack_df['timestamp'] >= start_time) & (eyetrack_df['timestamp'] <= end_time)]

        #%% Pupil Diameter Preprocessing
        pupil_df = eyetrack_df[['timestamp', 'pupil_size']].copy()

        # flag invalid values (non-finite, non-positive, or out-of-physiological-range) 
        # and extend a safety margin around every contiguous missing run
        if options['pupil']['flag_invalid']:
            print(f"Applying invalid value flagging for subject {subject}...")
            pupil_df, fs = mark_invalid_and_blinks(pupil_df, time_col='timestamp', pupil_col='pupil_size',
                                                      valid_range=options['pupil']['invalid_range'],
                                                        blink_margin_ms=options['pupil']['blink_margin_ms'])

        # Reject outliers based on pupil speed (instantaneous rate of change)    
        if options['pupil']['outlier_rejection']:
            print(f"Applying outlier rejection for subject {subject}...")
            pupil_df = mad_speed_outlier_rejection(pupil_df, time_col='timestamp', pupil_col='pupil_size',
                                                    n_mad=options['pupil']['outlier_n_mad'])

        # Interpolate missing values
        if options['pupil']['interpolate_missing']:
            print(f"Interpolating missing values for subject {subject}...")
            pupil_df = interpolate_missing(pupil_df, time_col='timestamp', pupil_col='pupil_size',
                                            max_gap_ms=options['pupil']['interpolate_max_gap_ms'], fs=fs)

        # Smoothing
        if options['pupil']['smooth']:
            print(f"Smoothing pupil diameter signal for subject {subject}...")
            pupil_df = smooth_pupil(pupil_df, pupil_col='pupil_size', fs=fs, cutoff_hz=options['pupil']['smooth_cutoff_hz'])


        #%% Save the preprocessed pupil diameter signal for this subject
        pupil_df = pd.DataFrame({
            'subject': subject,
            'timestamp': pupil_df['timestamp'].values,
            'pupil_diameter': pupil_df['pupil_size'].values
        })

        # Append the subject's pupil diameter data to the list of rows
        pupil_rows.append(pupil_df)

    #%% Save the preprocessed pupil diameter signal for all subjects in a single dataframe
    # Concatenate all subjects' pupil diameter data into a single dataframe
    pupil_df = pd.concat(pupil_rows, ignore_index=True)

    derivatives_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving preprocessed pupil diameter signal for all subjects to {derivatives_dir / 'allsjs_pupil_data.csv'}...")
    pupil_df.to_csv(derivatives_dir / 'allsjs_pupil_data.csv', index=False)
    print(f"Saved preprocessed pupil diameter signal for all subjects.")

    return pupil_df

#%% Main function for plotting the pupil diameter signal for each subject and the mean pupil diameter signal across subjects
def plot_pupil_diameter(derivatives_dir = "F:/AffectiveVR/avr_physio/data/derivatives",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False, # whether to show the plots for visual inspection
                       debug = False):
    """
    Plot the pupil diameter signal of the MBB-AVR dataset, for each subject and the mean pupil diameter signal across subjects.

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
        Plotly figure object containing the pupil diameter signal for each subject and the mean pupil diameter signal across subjects.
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

    #%% Load the pupil diameter data
    print(f"Loading pupil diameter data from {derivatives_path}...")
    pupil_df = pd.read_csv(derivatives_path / 'allsjs_pupil_data.csv')

    # For each subject, set the first timestamp to 0, and set the following timestamps to be relative to the first timestamp
    pupil_df['timestamp'] = pupil_df.groupby('subject')['timestamp'].transform(lambda x: x - x.min())
    # Downsample the pupil diameter data to 1 Hz for plotting
    pupil_df = (
        pupil_df.assign(timestamp=pupil_df['timestamp'].astype(int))
        .groupby(['subject', 'timestamp'], as_index=False, observed=True)['pupil_diameter']
        .mean()
    )
    # Z-score the pupil diameter data for each subject, to make the signal comparable across subjects
    pupil_df['pupil_diameter'] = pupil_df.groupby('subject')['pupil_diameter'].transform(lambda x: (x - x.mean()) / x.std())


    #%% Plotting
    print(f"Plotting pupil diameter signal for each subject and the mean pupil diameter signal across subjects...")
    # Plot the pupil diameter signal for each subject, and the mean pupil diameter signal across subjects
    fig = px.line(pupil_df, x='timestamp', y='pupil_diameter', color='subject', title='Pupil Diameter Across Subjects', labels={'timestamp': 'Timestamp (s)', 'pupil_diameter': 'Pupil Diameter (z-score)'}, line_shape='linear')
    fig.update_traces(line=dict(width=1), opacity=0.5, showlegend=False)
    # Add vertical lines for the start and end of each video
    for video in videos['videos'].keys():
        for start_time, end_time in zip(videos['videos'][video]['events']['start'], videos['videos'][video]['events']['end']):
            fig.add_vline(x=start_time, line=dict(color='red', width=1, dash='dash'))
            fig.add_vline(x=end_time, line=dict(color='blue', width=1, dash='dash'))
            if video != 'black_transition':
                fig.add_annotation(x=(start_time + end_time) / 2, y=1.02, yref='paper', text=video, showarrow=False)
    # Add the mean after the event markers so it remains visually prominent.
    mean_pupil_df = pupil_df.groupby('timestamp', as_index=False)['pupil_diameter'].mean().rename(columns={'pupil_diameter': 'mean_pupil_diameter'})
    fig.add_scattergl(x=mean_pupil_df['timestamp'], y=mean_pupil_df['mean_pupil_diameter'], mode='lines', name='Mean Pupil Diameter', line=dict(color='black', width=4), showlegend=True)
    # set the x-axis range to be from 0 to the maximum timestamp in the data
    fig.update_xaxes(range=[0, pupil_df['timestamp'].max()])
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
    fig.write_image(results_path / 'pupil_plot.png', scale=2, width=1200, height=800)
    #fig.write_html(group_results_dir / 'pupil_plot.html')
    print(f"Saved pupil diameter plot to {results_path / 'pupil_plot.png'}.")
    # Show the plot if requested
    if show_plots:
        fig.show()

    return fig


# %% Helpers

def mark_invalid_and_blinks(df, time_col='timestamp', pupil_col='pupil_size',
                             valid_range=(1.5, 9.0), blink_margin_ms=100.0):
    """
    valid_range      : plausible pupil diameter in mm; adjust to your sample/lighting.
    blink_margin_ms   : ms nulled on both sides of every missing/invalid run,
                        to remove eyelid opening/closing distortion around blinks.
    Returns (df_with_nans, inferred_sampling_rate_hz).
    """
    import numpy as np
    
    df = df.copy()
    t = df[time_col].to_numpy(dtype=float)
    fs = 1.0 / np.median(np.diff(t))
    margin_samples = int(round((blink_margin_ms / 1000.0) * fs))

    pupil = df[pupil_col].to_numpy(dtype=float, copy=True)

    # Non-finite, non-positive, or out-of-physiological-range -> missing
    invalid = (~np.isfinite(pupil)) | (pupil <= 0) | (pupil < valid_range[0]) | (pupil > valid_range[1])
    pupil[invalid] = np.nan

    # Extend a safety margin around every contiguous missing run
    is_missing = np.isnan(pupil)
    idx = np.where(is_missing)[0]
    if idx.size:
        run_breaks = np.where(np.diff(idx) > 1)[0]
        run_starts = np.concatenate(([idx[0]], idx[run_breaks + 1]))
        run_ends = np.concatenate((idx[run_breaks], [idx[-1]]))
        for s, e in zip(run_starts, run_ends):
            lo = max(0, s - margin_samples)
            hi = min(len(pupil) - 1, e + margin_samples)
            pupil[lo:hi + 1] = np.nan

    df[pupil_col] = pupil
    return df, fs

def mad_speed_outlier_rejection(df, time_col='timestamp', pupil_col='pupil_size', n_mad=4):
    """
    Flags samples whose instantaneous rate of change ("pupil speed",
    mm/s) exceeds median + n_mad * MAD of the session's speed distribution.
    Catches sharp, physiologically implausible jumps missed by range checks.
    """
    import numpy as np
    df = df.copy()
    t = df[time_col].to_numpy(dtype=float, copy=True)
    p = df[pupil_col].to_numpy(dtype=float, copy=True)

    dt = np.diff(t)
    dp = np.diff(p)
    with np.errstate(invalid='ignore', divide='ignore'):
        speed = np.abs(dp) / dt
    speed = np.concatenate(([np.nan], speed))

    valid_speed = speed[np.isfinite(speed)]
    med = np.nanmedian(valid_speed)
    mad = np.nanmedian(np.abs(valid_speed - med))
    threshold = med + n_mad * mad

    outlier = speed > threshold
    p[outlier] = np.nan
    df[pupil_col] = p
    return df

def interpolate_missing(df, time_col='timestamp', pupil_col='pupil_size',
                         max_gap_ms=750.0, fs=None):
    """
    Interpolates NaN runs shorter than max_gap_ms via cubic spline.
    Longer gaps (genuine, extended data loss) are left as NaN and should
    be excluded from downstream trial/window-level analyses.
    """
    import numpy as np
    from scipy.interpolate import CubicSpline

    df = df.copy()
    t = df[time_col].to_numpy(dtype=float, copy=True)
    p = df[pupil_col].to_numpy(dtype=float, copy=True)
    if fs is None:
        fs = 1.0 / np.median(np.diff(t))
    max_gap_samples = int(round((max_gap_ms / 1000.0) * fs))

    valid_mask = np.isfinite(p)
    if valid_mask.sum() < 4:
        raise ValueError("Not enough valid samples to interpolate.")

    cs = CubicSpline(t[valid_mask], p[valid_mask], extrapolate=False)
    p_interp = p.copy()

    nan_idx = np.where(~valid_mask)[0]
    if nan_idx.size:
        run_breaks = np.where(np.diff(nan_idx) > 1)[0]
        run_starts = np.concatenate(([nan_idx[0]], nan_idx[run_breaks + 1]))
        run_ends = np.concatenate((nan_idx[run_breaks], [nan_idx[-1]]))
        for s, e in zip(run_starts, run_ends):
            if (e - s + 1) <= max_gap_samples:
                p_interp[s:e + 1] = cs(t[s:e + 1])
            # else: leave NaN -> long, unrecoverable gap

    df[pupil_col] = p_interp
    return df

def smooth_pupil(df, pupil_col='pupil_size', fs=120.0, cutoff_hz=4.0, order=3):
    """
    Zero-phase low-pass filter to remove high-frequency tracker noise while
    preserving slow pupillary dynamics. Applied per contiguous finite run so
    NaN gaps are not bridged accidentally.
    """
    import numpy as np
    from scipy.signal import butter, filtfilt

    df = df.copy()
    p = df[pupil_col].to_numpy(dtype=float, copy=True)
    finite = np.isfinite(p)

    b, a = butter(order, cutoff_hz / (fs / 2.0), btype='low')
    p_smooth = p.copy()

    idx = np.where(finite)[0]
    if idx.size:
        run_breaks = np.where(np.diff(idx) > 1)[0]
        run_starts = np.concatenate(([idx[0]], idx[run_breaks + 1]))
        run_ends = np.concatenate((idx[run_breaks], [idx[-1]]))
        for s, e in zip(run_starts, run_ends):
            seg = p[s:e + 1]
            if len(seg) > 3 * max(len(a), len(b)):
                p_smooth[s:e + 1] = filtfilt(b, a, seg)
    df[pupil_col] = p_smooth
    return df

def resample_pupil(df, time_col='timestamp', pupil_col='pupil_size', target_hz=120.0):
    """
    Resamples the cleaned/smoothed series onto an evenly spaced time grid
    at target_hz. Original NaN gaps remain NaN in the resampled output
    (they are not silently filled by interpolation across a gap).
    """
    import numpy as np
    import pandas as pd

    t = df[time_col].to_numpy(dtype=float, copy=True)
    p = df[pupil_col].to_numpy(dtype=float, copy=True)

    t_uniform = np.arange(t[0], t[-1], 1.0 / target_hz)
    finite = np.isfinite(p)

    p_uniform = np.full_like(t_uniform, np.nan, dtype=float)
    if finite.sum() >= 2:
        p_interp_valid = np.interp(t_uniform, t[finite], p[finite], left=np.nan, right=np.nan)
        gap_lookup = np.interp(t_uniform, t, finite.astype(float))
        p_uniform = np.where(gap_lookup >= 0.999, p_interp_valid, np.nan)

    return pd.DataFrame({time_col: t_uniform, pupil_col: p_uniform})

# %% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
if __name__ == "__main__":
    preprocess_pupil_diameter()
    plot_pupil_diameter()
