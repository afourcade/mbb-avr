'''
Script to preprocess and plot the respiration rate from the respiration data from the MBB-AVR dataset.

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 02.09.2026
Last update: 08.09.2026
'''
def preprocess_resp_rr(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
                       data_dir = "F:/AffectiveVR/avr_physio/data",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False,
                       debug = False):
    """
    Preprocess the RESP data of the MBB-AVR dataset, and save the preprocessed respiration rate signal for all subjects in a single dataframe.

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
    respr_df : pandas.DataFrame
        DataFrame containing the preprocessed respiration rate signal for each subject.
    """
    #%% Import necessary libraries
    import numpy as np
    import pandas as pd
    import os, json
    from pathlib import Path
    import neurokit2 as nk
    from scipy.signal import find_peaks
    from scipy.stats import zscore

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

    # Preprocessing options for RESP signal
    options = {
        'resp': {
            'flip': True, # whether to flip the respiration signal (if inhalation peaks are detected as troughs)
            'smooth': True, # whether to apply a smoothing filter to the respiration signal before quality assessment
            'smooth_window': 0.4, # smoothing window size in seconds (for moving average smoothing)
            'z-score': True, # whether to apply z-score normalization to the respiration signal before quality assessment

        },
    }

    #%% Loop over subjects

    # Collect per-subject respiration rate rows, then concatenate into one long dataframe.
    respr_rows = []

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

        #%% RESP Preprocessing

        # Check if RESP signal is present in the data
        if 'respiratory' not in physio_df.columns:
            print(f"RESP signal not found in the data for subject {subject}. Skipping this subject.")
            continue

        resp_df = physio_df['respiratory'].copy()    
        resp_arr = resp_df.values
        
        # RESP flipping
        if options['resp']['flip']:
            # Check if signal is inverted by checking the slope asimmetry of the ascending and descending phases
            # Ideally, inspiration should correspond to the steeper ascending slope, while expiration should correspond to the descending slope
            slope = np.gradient(resp_arr)
            ascending_slope = np.mean(slope[slope > 0])     # ascending slope
            descending_slope = np.mean(slope[slope < 0])    # descending slope

            # If the descending slope is greater than the ascending one, the signal is likely inverted
            is_inverted = abs(descending_slope) > abs(ascending_slope)

            # If True, invert the signal to have inspiration onset as troughs, expiration onset as peaks
            if is_inverted:
                resp_arr = -resp_arr
                print(f"The original respiration signal for {subject} was inverted and has been now corrected.")

        # RESP Smoothing
        if options['resp']['smooth']:
            # Moving window average (based on Engelen et al., 2024)
            # Choose moving window size (in sec and samples)
            window_size_s = options['resp']['smooth_window']  # e.g., 0.4 seconds
            window_size = int(window_size_s * physio_sfreq)
            # Smoothing with window moving average (e.g., 600 ms window, depending on worst participant)
            resp_smooth = np.convolve(resp_arr, np.ones(window_size)/window_size, mode='same')
            # Alternatively, use NeuroKit2's rsp_clean function for cleaning (Charlton et al., 2021)
            # resp_smooth = nk.rsp_clean(resp_arr, sampling_rate=physio_sfreq, method='charlton2021')
        else:
            resp_smooth = resp_arr.copy()
        
        # RESP z-score normalization
        if options['resp']['z-score']:
            # Normalize the smoothed respiration signal using z-score
            resp_smooth_zscore = zscore(resp_smooth, nan_policy='omit')
        else:
            resp_smooth_zscore = resp_smooth.copy()

        # Find expiration onsets (peaks) (min distance = 1 sec, mean peak prominence = see above)
        min_peak_distance = 1000    # 1 sec in samples
        min_peak_prom = calculate_min_peak_prominence(resp_smooth_zscore, sd_threshold=3)

        # Find expiration onsets (peaks) (min distance = 1 sec, mean peak prominence = see above)
        exp_onsets, _ = find_peaks(resp_smooth_zscore, prominence=min_peak_prom, distance=min_peak_distance)

        # Calculate the first derivative and smooth it 
        resp_1stder = np.diff(resp_smooth_zscore)
        resp_1stder_smooth = pd.Series(resp_1stder).rolling(
            window=window_size, center=True, min_periods=1).mean().to_numpy()

        # Find inspiration onsets (troughs) using an adapted trapezoid area algorithm (Vazquez-Seisdedos et al., 2011)
        insp_onsets_eng = find_insp_onsets(exp_onsets=exp_onsets,
                                    resp_1stder_smooth=resp_1stder_smooth,
                                    resp_smooth_zscore=resp_smooth_zscore)

        # Detect inspiration onsets (troughs) - Kluger's method (Kluger et al., 2021)
        insp_onsets_klu = []

        for k in range(1, len(exp_onsets)):  

            # Use the current peak and the previous one
            start = exp_onsets[k-1]
            end = exp_onsets[k]  
            #print('Bounds: ', start, end)
            tmp = resp_smooth_zscore[start:end+1]  
            inds = np.arange(start, end+1)
            troughinds = inds[tmp == tmp.min()]
            insp_onsets_klu.append(troughinds[0])
            #print('Trough: ', troughinds[0])

        # Convert to Numpy array
        insp_onsets_klu = np.array(insp_onsets_klu)

        # Build respiratory cycle structure 
        # Store uncorrected expiration and inspiration onsets in a dict
        resp_preproc_data = {
            'exp_onsets': {'Uncorr': exp_onsets}, 
            'insp_onsets_Kluger': {'Uncorr': insp_onsets_klu},  # alternative inspiration onset using local minima
            'insp_onsets': {'Uncorr': insp_onsets_eng}, 
            'resp_cycles': {}}

        # Build respiratory cycle structure (from one expiration peak to the next one, encompassing one inspiration trough)
        resp_cycles = []

        for irespcycles in range(len(exp_onsets) - 1):
            cur_exp_onset = exp_onsets[irespcycles]
            next_exp_onset = exp_onsets[irespcycles + 1]
            
            # Find expiration sample between current and next inspiration (using Engelen's method)
            cur_insp_onset_Kluger = insp_onsets_klu[(insp_onsets_klu > cur_exp_onset) & (insp_onsets_klu < next_exp_onset)]
            cur_insp_onset = insp_onsets_eng[(insp_onsets_eng > cur_exp_onset) & (insp_onsets_eng < next_exp_onset)]
            if len(cur_insp_onset_Kluger) == 1 & len(cur_insp_onset) == 1:
                if not (np.isnan(cur_exp_onset) or np.isnan(next_exp_onset) or np.isnan(cur_insp_onset) or np.isnan(cur_insp_onset_Kluger)):
                    resp_cycles.append({
                        'resp_onset': cur_exp_onset,
                        'insp_onset_Kluger': cur_insp_onset_Kluger[0],
                        'insp_onset': cur_insp_onset[0],
                        'resp_end': next_exp_onset - 1
                    })

        resp_preproc_data['resp_cycles']['Uncorr'] = resp_cycles

        # Calculate respiratory cycle durations in seconds
        total_exp_lengths = np.array([cycle['insp_onset'] - cycle['resp_onset'] for cycle in resp_cycles]) / physio_sfreq
        exp_lengths = np.array([cycle['insp_onset_Kluger'] - cycle['resp_onset'] for cycle in resp_cycles]) / physio_sfreq
        third_phase_lengths = np.array([cycle['insp_onset'] - cycle['insp_onset_Kluger'] for cycle in resp_cycles]) / physio_sfreq
        insp_lengths = np.array([cycle['resp_end'] - cycle['insp_onset'] for cycle in resp_cycles]) / physio_sfreq

        # Calculate respiration rate from the exp_lengths and insp_lengths (in breaths per minute)
        respr_values = 60 / (exp_lengths + insp_lengths)

        # Calculate the timestamps for the respiration rate values (midpoint of each respiratory cycle)
        respr_timestamps = np.array([(cycle['resp_onset'] + cycle['resp_end']) / 2 for cycle in resp_cycles]) / physio_sfreq

        #%% Save the respiration rate for this subject
        respr_df = pd.DataFrame({
            'subject': subject,
            'timestamp': respr_timestamps,
            'respr': respr_values
        })

        # Append the subject's respiration rate data to the list of rows
        respr_rows.append(respr_df)

    #%% Save the preprocessed respiration rate for all subjects in a single dataframe
    # Concatenate all subjects' respiration rate data into a single dataframe
    respr_df = pd.concat(respr_rows, ignore_index=True)

    derivatives_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving preprocessed RESP rate signal for all subjects to {derivatives_dir / 'allsjs_respr_data.csv'}...")
    respr_df.to_csv(derivatives_dir / 'allsjs_respr_data.csv', index=False)
    print(f"Saved preprocessed RESP rate signal for all subjects.")

    return respr_df

#%% Main function for plotting the RESP rate signal for each subject and the mean RESP rate signal across subjects
def plot_resp_respr(derivatives_dir = "F:/AffectiveVR/avr_physio/data/derivatives",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       show_plots = False, # whether to show the plots for visual inspection
                       debug = False):
    """
    Plot the RESP rate signal of the MBB-AVR dataset, for each subject and the mean RESP rate signal across subjects.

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
        Plotly figure object containing the respiration rate signal for each subject and the mean respiration rate signal across subjects.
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



    #%% Load the RESP/RESPR data
    print(f"Loading RESP rate data from {derivatives_path}...")
    respr_df = pd.read_csv(derivatives_path / 'allsjs_respr_data.csv')

    # For each subject, set the first timestamp to 0, and set the following timestamps to be relative to the first timestamp
    respr_df['timestamp'] = respr_df.groupby('subject')['timestamp'].transform(lambda x: x - x.min())
    # Downsample the RESP/RESPR data to 1 Hz for plotting
    respr_df = (
        respr_df.assign(timestamp=respr_df['timestamp'].astype(int))
        .groupby(['subject', 'timestamp'], as_index=False, observed=True)['respr']
        .mean()
    )
    # Z-score the RESP/RESPR data for each subject, to make the respiration rate signal comparable across subjects
    respr_df['respr'] = respr_df.groupby('subject')['respr'].transform(lambda x: (x - x.mean()) / x.std())


    #%% Plotting
    print(f"Plotting RESP rate signal for each subject and the mean RESP rate signal across subjects...")
    # Plot the RESP rate signal for each subject, and the mean RESP rate signal across subjects
    fig = px.line(respr_df, x='timestamp', y='respr', color='subject', title='Respiratory Rate Across Subjects', labels={'timestamp': 'Timestamp (s)', 'respr': 'Respiratory Rate (z-score)'}, line_shape='linear')
    fig.update_traces(line=dict(width=1), opacity=0.5, showlegend=False)
    # Add vertical lines for the start and end of each video
    for video in videos['videos'].keys():
        for start_time, end_time in zip(videos['videos'][video]['events']['start'], videos['videos'][video]['events']['end']):
            fig.add_vline(x=start_time, line=dict(color='red', width=1, dash='dash'))
            fig.add_vline(x=end_time, line=dict(color='blue', width=1, dash='dash'))
            if video != 'black_transition':
                fig.add_annotation(x=(start_time + end_time) / 2, y=1.02, yref='paper', text=video, showarrow=False)
    # Add a line for the mean RESP rate signal across subjects
    mean_respr_df = respr_df.groupby('timestamp', as_index=False)['respr'].mean().rename(columns={'respr': 'mean_respr'})
    fig.add_scattergl(x=mean_respr_df['timestamp'], y=mean_respr_df['mean_respr'], mode='lines', name='Mean Respiratory Rate', line=dict(color='black', width=4))
    # set the x-axis range to be from 0 to the maximum timestamp in the data
    fig.update_xaxes(range=[0, respr_df['timestamp'].max()])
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
    fig.write_image(results_path / 'respr_plot.png', scale=2, width=1200, height=800)
    #fig.write_html(group_results_dir / 'respr_plot.html')
    print(f"Saved RESP plot to {results_path / 'respr_plot.png'}.")
    # Show the plot if requested
    if show_plots:
        fig.show()

    return fig



# %% Helpers

# Calculate the min peak prominence as the mean peak positive height, excl. outliers (> 3SD)
def calculate_min_peak_prominence(resp_smooth_zscore, sd_threshold=3):
    import numpy as np

    resp_mean = np.mean(resp_smooth_zscore)
    resp_sd = np.std(resp_smooth_zscore)
    valid_peaks = resp_smooth_zscore[(resp_smooth_zscore > resp_mean) 
                            & (resp_smooth_zscore <= (resp_mean + (sd_threshold * resp_sd)))]   # exclude outliers > 3SD to compute min peak prominence
    min_peak_prom = np.mean(valid_peaks)

    return min_peak_prom

# Define function to find inspiration onsets (troughs) using an adapted trapezoid area algorithm (Vazquez-Seisdedos et al., 2011)
# searching backwards from each expiration onset for prior local max 1st derivative, then iteratively computing trapezoid areas
# and selecting moving point that maximizes the area of the trapezoid
def find_insp_onsets(exp_onsets, resp_1stder_smooth, resp_smooth_zscore):
    import numpy as np

    insp_onsets = np.full(len(exp_onsets), np.nan)
    
    for i_exps in range(1, len(exp_onsets)):
             
        # Iteratively adjust window size (from 70% to 50% of cycle length) to avoid finding local maximum at window start
        window_end = exp_onsets[i_exps]
        window_sizes = [0.7, 0.6, 0.5]

        for size in window_sizes:
            cycle_length = exp_onsets[i_exps] - exp_onsets[i_exps - 1]
            window_begin = int(round(exp_onsets[i_exps] - size * cycle_length))
            window_begin = max(window_begin, 0)

            current_win = resp_1stder_smooth[window_begin:window_end]
            if len(current_win) == 0:
                continue
            
            # Find Xm point as local maximum in 1st derivative backwards from expiration onset 
            xm_relative = np.argmax(current_win)
            xm = xm_relative + window_begin

            if xm != window_begin:
                break  # found a valid Xm point different from window start; if not, repeat search by shrinking window size
        else:
            print(f"Cycle {i_exps}: Max derivative at window start even after shrinking.")
            continue  # Skip this cycle
       
        # Get reference points for trapezoid (Ym, Xr)
        ym = resp_smooth_zscore[xm] # y-value of Xm point
        xr = window_begin           # x-value at which search window begins
        window_length = xm - xr     # window length to determine nr of samples the trapeziums are fitted on
        
        # Initialize variables for trapezoid search (mobile Xi point)
        xi = []
        yi = []
        trap_area = []
        
        # Iterate backwards from Xm to window start in order to calculate trapezium areas
        for isearch in range(1, window_length):
            xi_val = xm - isearch
            
            # Ensure not to go below signal start
            if xi_val < 0:
                break
            
            # Ensure that the signal is not rising above Xm
            yi_val = resp_smooth_zscore[xi_val]
            if yi_val > ym:
                break
                
            # Calculate trapezoid area
            area = abs(0.5 * (ym - yi_val) * (2 * xr - xi_val - xm))
            trap_area.append(area)
            xi.append(xi_val)
            yi.append(yi_val)
        
        # Get Xi point that maximizes the trapezium area
        if trap_area:
            max_area_id = np.argmax(trap_area)
            insp_onsets[i_exps] = float(xi[max_area_id])
        else:
            print(f'No trapezium area found. {area}')
    
    # Get valid inspiration onset indices (delete None for first inspiration peak)
    # note that this method is always discarding the first cycle, 
    # because an exp peak is needed as a starting point to find backwards the insp trough
    insp_onsets = insp_onsets[~np.isnan(insp_onsets)].astype(int)
            
    return insp_onsets

# %% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
if __name__ == "__main__":
    preprocess_resp_rr()
    plot_resp_respr()
