"""
Script for data quality check of raw data of the MBB-AVR dataset (in BIDS format).
Note: most of the thresholds for the data quality metrics are arbitrary, as there is no clear guideline in the literature for what constitutes good, fair, or poor quality for each metric. 
Please consider these analyses as very exploratory.
The goal is to have an overview of the data quality of the raw data, and create a table summarizing the data quality for each subject and modality.

Required packages: numpy, pandas, os, json, neurokit2, plotly, systole, IPython, bokeh, pathlib

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 15.05.2026
Last update: 04.09.2026
"""

#%% Main function for data quality check

def data_quality_check(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
                       data_dir = "F:/AffectiveVR/avr_physio/data",
                       results_dir = "F:/AffectiveVR/avr_physio/results",
                       modalities = ['rating', 'ecg', 'resp', 'ppg', 'gsr', 'pupil', 'eeg'], # head_tracking, eye_tracking -> TBD
                       show_plots = False, # whether to show the plots for visual inspection
                       debug = False):
    """
    Perform data quality check of raw data of the MBB-AVR dataset (in BIDS format).
    The goal is to have an overview of the data quality of the raw data, and create a table summarizing the data quality for each subject and modality.
    
    Parameters
    ----------
    subjects : list of str, optional
        List of subject IDs to process. Default is all subjects.
    data_dir : str, optional
        Path to the directory containing the BIDS dataset. Default is "F:/AffectiveVR/avr_physio/data".
    results_dir : str, optional
        Path to the directory where results will be saved. Default is "F:/AffectiveVR/avr_physio/results".
    modalities : list of str, optional
        List of modalities to process. Default is ['ecg', 'gsr', 'resp', 'ppg', 'rating', 'pupil', 'eeg'].
    show_plots : bool, optional
        Whether to show the plots for visual inspection. Default is False.
    debug : bool, optional
        If True, only process the first subject. Default is False.

    Returns
    -------
    data_quality_table : pandas.DataFrame
        Table summarizing the data quality for each subject and modality.
    """

    #%% Import necessary libraries
    import numpy as np
    import pandas as pd
    import os, json
    import neurokit2 as nk
    import plotly.express as px
    import mne
    import autoreject
    from systole.detection import ecg_peaks, rr_artefacts
    from systole.utils import input_conversion, heart_rate 
    from systole.plots import plot_raw
    from systole.correction import correct_peaks
    from systole.interact import Editor
    from bokeh.plotting import show, output_notebook
    from pathlib import Path
    from scipy.stats import zscore
    import matplotlib.pyplot as plt


    # %% Set global vars & paths >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
    task = "avr"  # Task name 

    # Debug mode: Only process the one subject
    if debug:
        subjects = [subjects[0]]
        modalities = ['eeg'] # ['rating', 'ecg', 'ppg', 'resp', 'pupil', 'eeg'] only check ECG and rating data in debug mode (as they are the most important for our analyses and the most complex to check)
        print(f"Debug mode is ON. Only processing subject {subjects[0]} and modality {modalities[0]}.")

    # Path setup
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    #rawdata_name = "rawdata"  # rawdata folder name in BIDS dataset
    
    # Mapping of modality to datatype name in BIDS
    datatype_names = {
        "eeg": "eeg",
        "ecg": "eeg",
        "gsr": "eeg",
        "resp": "eeg",
        "ppg": "eeg",
        "rating": "beh",
        "pupil": "beh",
    }

    # Define color code for data quality categories
    color_code = {
        "good": "green",
        "fair": "yellow",
        "poor": "red",
        "missing": "gray"
    }

    # Options for data quality check
    options = {
        'overall_quality': {
            'bad_ratio_threshold': {
                'good': 0.05, # less than 5% of the signal is bad (artefacts)
                'fair': 0.1 # between 5% and 10% of the signal is bad (artefacts)
            }
        },
        'eeg': {
            'filter': True, # whether to apply a bandpass filter to the EEG signal before quality assessment
            'lowcut': 1, # low cut frequency for bandpass filter (in Hz); None for no high-pass filter
            'highcut': 100, # high cut frequency for bandpass filter (in Hz); None for no low-pass filter
            'notch': [50], # notch filter frequencies (in Hz); None for no notch filter
            'epoch_duration': 1, # duration of epochs for bad channel/epoch detection (in seconds)
            'oha_thresh': 100e-6, # threshold for detecting bad data points based on overall high amplitude (in V); 100 uV in NeVRo
            #'thv_thresh': 100e-6, # threshold for detecting bad timepoints based on timepoints of high variance (in V); TODO:Not clear what threshold to use
            #'chv_thresh': 100e-6, # threshold for detecting bad channels based on channels of high variance (in V); TODO: Not clear what threshold to use
            'bad_epoch': {
                'autoreject_local_detection': True, # whether to use autoreject local for bad epoch detection
                'autoreject_n_interpolate': [4], # number of channels to interpolate for bad epoch detection using autoreject
                'autoreject_global_detection': False, # whether to use autoreject global for bad epoch detection
                'amp_detection': False, # whether to use amplitude threshold for bad epoch detection
                #'amp_threshold': 100e-6, # threshold for detecting bad epochs based on amplitude (in V); 100 uV in NeVRo
            },
            'quality_threshold': {
                # define thresholds for categorizing data quality based on the EEG quality metrics
                'bad_ratio': {
                    'good': 0.05, # less than 5% of the signal is bad (artefacts)
                    'fair': 0.1 # between 5% and 10% of the signal is bad (artefacts)
                }
            }
        },
        'rating': {
            'quality_threshold': {
                # define thresholds for categorizing data quality based on the ratio of lost ratings and no ratings
                'lost_ratings_ratio': {
                    'good': 0.05, #0.1
                    'fair': 0.1, #0.2
                },
                'no_ratings_ratio': {
                    'good': 0.05, #0.1,
                    'fair': 0.1 #0.2
                }
            }
        },
        'ecg': {
            'flip': True, # whether to flip the ECG signal (if R-peaks are detected as troughs)
            'filter': True, # whether to apply a bandpass filter to the ECG signal before peak detection
            'quality_threshold': {
                # define thresholds for categorizing data quality based on the ECG quality metrics
                'zhao2018': {
                    'good': 'Excellent',
                    'fair': 'Barely acceptable',
                    'poor': 'Unacceptable'
                },
                'templatematch': 0.66, # based on Orphanidou et al. (2015)
                'bad_ratio': {
                    'good': 0.05, # less than 5% of the signal is bad (artefacts)
                    'fair': 0.1 # between 5% and 10% of the signal is bad (artefacts)
                },
            },
        },
        'resp': {
            'flip': True, # whether to flip the respiration signal (if inhalation peaks are detected as troughs)
            'smooth': True, # whether to apply a smoothing filter to the respiration signal before quality assessment
            'smooth_window': 0.4, # smoothing window size in seconds (for moving average smoothing)
            'z-score': True, # whether to apply z-score normalization to the respiration signal before quality assessment
            'quality_threshold': {
                # define thresholds for categorizing data quality based on the ECG quality metrics
                'templatematch': 0.75, # based on Charlton et al. (2021)
                'bad_ratio': {
                    'good': 0.05, # less than 5% of the signal is bad (artefacts)
                    'fair': 0.1 # between 5% and 10% of the signal is bad (artefacts)
                },
            },
        },
        'ppg': {
            'normalize': True, # whether to normalize the PPG signal (e.g., z-score normalization) before quality assessment
            'filter': True, # whether to apply a bandpass filter to the PPG signal before quality assessment
            'filter_method': 'elgendi', # method for filtering the PPG signal ['elgendi', 'langevin2021', 'goda2024']
            'quality_threshold': {
                # define thresholds for categorizing data quality based on the ECG quality metrics
                'templatematch': 0.86, # based on Orphanidou et al. (2015)
                'kurtosis': 3.5, # According to literature (Selvaraj, 2011), clean signal kurtosis < 3.5                   
                'entropy': 0.8, # Based on Selvaraj et al. (2011), clean signal entropy > 0.8                   
                'bad_ratio': {
                    'good': 0.05, # less than 5% of the signal is bad (artefacts)
                    'fair': 0.1 # between 5% and 10% of the signal is bad (artefacts)
                },
            },
        },
        'gsr': {
            'filter': True, # whether to apply a lowpass filter to the GSR signal before quality assessment
            'filter_method': 'neurokit', # method for filtering the GSR signal ['neurokit', 'biosppy']
            'decompose': True, # whether to decompose the GSR signal into phasic and tonic components
            'decompose_method': 'highpass', # method for decomposing the GSR signal ["cvxEDA", "smoothmedian", "highpass"]
            'artefact_correction': True, # whether to correct artefacts in the GSR signal before quality assessment
            'artefact_threshold': 0.05, # threshold for detecting artefacts in the GSR signal (in microsiemens); 0.05 uS per 500 ms (McCall et al. (2015); Hildebrandt et al. (2016)); 10 uS per 1 s (Kleckner  et al. (2018))
            'artefact_window': 0.5, # window size for artefact detection in seconds; 0.05 uS per 500 ms (McCall et al. (2015); Hildebrandt et al. (2016)); 10 uS per 1 s (Kleckner  et al. (2018))
            'quality_threshold': {
                # define thresholds for categorizing data quality based on the GSR quality metrics
                'bad_ratio': {
                    # based on the percentage of artefacts in the GSR signal
                    'good': 0.05, # less than 5% of the GSR signal is artefacts
                    'fair': 0.1 # between 5% and 10% of the GSR signal is artefacts
                },
            },
        },
        'pupil': {
            'eye': 1, # which eye to use for the pupil data (1 = left eye, 2 = right eye, 3 = both eyes)
            'quality_threshold': {
                # define thresholds for categorizing data quality based on the pupil quality metrics
                'missing_ratio': {
                    # based on the percentage of missing data in the pupil signal
                    'good': 0.05, # less than 5% of the pupil signal is missing
                    'fair': 0.1 # between 5% and 10% of the pupil signal is missing
                }
            }
        }
    }


    # Create a table to summarize the data quality for each subject and modality
    data_quality_table = pd.DataFrame(columns=['subject', 'modality', 'data_quality', 'details']) # details column can contain additional information about the data quality (e.g., quality metrics)

    # Loop over subjects and modalities
    for subject in subjects:
        print(f"Processing subject {subject}...")
        print("Note: Only during the video sequence is considered for the data quality check.")

        # Load event data (in tsv format)
        events_file = data_dir / subject / 'beh' / f"{subject}_task-{task}_events.tsv"
        events_df = pd.read_csv(events_file, sep='\t')
        # Extract the beginning and end of the video sequences from the events data (first start_spaceship and last end_spaceship)
        start_time = events_df[events_df['trial_type'] == 'start_spaceship']['onset'].min()
        end_time = events_df[events_df['trial_type'] == 'end_spaceship']['onset'].max()
        if pd.isna(start_time) or pd.isna(end_time):
            print(f"Start or end time of the video sequence not found in the events data for subject {subject}.")
            break

        # Load the physio data (in tsv format)
        # check if modalities include any of the physio modalities (ecg, resp, ppg, gsr) before loading the physio data and metadata (as they are needed for the data quality check of the physio modalities)
        if any(m in modalities for m in ['ecg', 'resp', 'ppg', 'gsr']):            
            physio_data_file = data_dir / subject / 'eeg'  / f"{subject}_task-{task}_physio.tsv.gz"
            physio_df = pd.read_csv(physio_data_file, sep='\t', compression='gzip')

            # Load the physio metadata (in json format)
            physio_metadata_file = data_dir / subject / 'eeg'  / f"{subject}_task-{task}_physio.json"
            with open(physio_metadata_file, 'r') as f:
                physio_metadata = json.load(f)

            # Get column names from the metadata
            physio_columns = physio_metadata['Columns']
            # Add column names as a header to the physio_df dataframe
            physio_df.columns = physio_columns
            # Rename some columns (TODO: necesssary?)
            physio_df.rename(columns={'cardiac': 'ecg', 'respiratory': 'resp'}, inplace=True)

            # Extract the physio data during the video sequence (between start_time and end_time)
            physio_df = physio_df[(physio_df['timestamp'] >= start_time) & (physio_df['timestamp'] <= end_time)]

            # Extract the ECG signal and sampling rate from the data and metadata
            physio_sfreq = physio_metadata['SamplingFrequency']

        for modality in modalities:
            print(f"Processing modality: {modality}...")
            # Define paths
            rawdata_path = data_dir / subject / datatype_names[modality]
            results_path = results_dir / subject / datatype_names[modality]
            results_path.mkdir(parents=True, exist_ok=True)

            #%% --------- EEG DATA -----------
            if modality == "eeg":
                print(f"Checking data quality of EEG data for {subject}...")

                # Load the EEG data with MNE
                eeg_data_file = rawdata_path / f"{subject}_task-{task}_eeg.edf"

                # check if eeg data file exists
                if not eeg_data_file.exists():
                    print(f"EEG data file not found for subject {subject}.")
                    data_quality = "missing"
                    print(f"Data quality of EEG data for {subject}: {data_quality}")
                    # Add the data quality information to the table
                    data_quality_table = pd.concat([
                        data_quality_table,
                        pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': np.nan, 'details': {}}])
                    ], ignore_index=True)
                    continue

                eeg_data = mne.io.read_raw_edf(eeg_data_file, preload=True, eog=['VEOG_up', 'HEOG_left', 'HEOG_right', 'VEOG_down'])

                # Load the EEG channel info (tsv file) to get the units of the EEG
                eeg_channel_info_file = rawdata_path / f"{subject}_task-{task}_channels.tsv"
                eeg_channel_info = pd.read_csv(eeg_channel_info_file, sep='\t')
                eeg_units = eeg_channel_info.set_index('name')['units'].to_dict()
                # check all units are the same
                if len(set(eeg_units.values())) > 1:
                    print(f"Warning: EEG channel units are not the same for subject {subject}: {set(eeg_units.values())}")
                else:
                    eeg_unit=list(set(eeg_units.values()))[0]


                # Load the eeg metadata (in json format)
                eeg_metadata_file = rawdata_path / f"{subject}_task-{task}_eeg.json"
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

                # Crop the EEG data to the video sequence (between start_time and end_time)
                eeg_data.crop(tmin=start_time, tmax=end_time)
                
                # EEG filtering
                if options['eeg']['filter']:
                    print(f"Applying bandpass filter to the EEG data for subject {subject}...")
                    eeg_data.filter(l_freq=options['eeg']['lowcut'], h_freq=options['eeg']['highcut'])
                    eeg_data.notch_filter(freqs=options['eeg']['notch'])

                # create epochs (non-overlapping) for the autoreject process
                epochs = mne.make_fixed_length_epochs(eeg_data, duration=options['eeg']['epoch_duration'], preload=True, reject_by_annotation=False, proj=False)

                # EEG quality assessment
                print(f"Assessing EEG data quality for subject {subject}...")
                
                # Bad sensors detection using RANSAC
                picks = mne.pick_types(eeg_data.info, eeg=True, eog=False) 
                ransac = autoreject.Ransac(verbose=True, picks=picks, n_jobs=8)
                print(f"Running RANSAC for bad channel detection for subject {subject}...")
                epochs_fitted = ransac.fit(epochs)
                bad_channels = ransac.bad_chs_
                # compute the ratio of bad channels to total channels
                n_channels = len(picks)
                bad_channel_ratio = len(bad_channels) / n_channels
                print(f"Number of bad channels detected for subject {subject}: {len(bad_channels)}, ratio: {bad_channel_ratio:.2f}")

                # label bad channels in the epochs object
                for ch in bad_channels:
                    epochs.info['bads'].append(ch)

                # remove the bad channels from the epochs object
                epochs.drop_channels(bad_channels)
                # compute the number of epochs
                n_epochs = len(epochs)

                # Ratio of data with overall high amplitude (OHA)
                # ratio of data points (i.e. channels c x timepoints t) that have a higher absolute voltage magnitude v of oha_thresh μV
                if eeg_unit == 'uV':
                    # convert oha_thresh from V to uV
                    oha_thresh = options['eeg']['oha_thresh'] * 1e6
                else:
                    oha_thresh = options['eeg']['oha_thresh']
                oha_ratio = np.sum(np.abs(epochs.get_data()) > oha_thresh) / epochs.get_data().size
                print(f"Ratio of data with overall high amplitude (OHA) for subject {subject}: {oha_ratio:.2f}")

                # # Ratio of timepoints of high variance (THV)
                # # ratio of time points t, in which the standard deviation σ of the voltage measures v across all channels c exceeds thv_thresh μV. The ratio of timepoints that exceeds such a threshold reflects the timepoints of high variance (THV) criterion for a given threshold thv_thresh.
                # if eeg_unit == 'uV':
                #   thv_thresh = options['eeg']['thv_thresh'] * 1e6 # convert thv_thresh from V to uV
                # else:
                #   thv_thresh = options['eeg']['thv_thresh']
                # thv_ratio = np.sum(np.std(epochs.get_data(), axis=1) > thv_thresh) / (n_epochs * epochs.get_data().shape[2])
                # print(f"Ratio of timepoints of high variance (THV) for subject {subject}: {thv_ratio:.2f}")

                # # Ratio of channels of high variance (CHV)
                # # ratio of channels c, in which the standard deviation σ of the voltage measures v across all time points t exceeds chv_thresh μV. The ratio of channels that exceeds such a threshold reflects the channels of high variance (CHV) criterion for a given threshold chv_thresh.
                # if eeg_unit == 'uV':
                #   chv_thresh = options['eeg']['chv_thresh'] * 1e6 # convert chv_thresh from V to uV
                # else:
                #   chv_thresh = options['eeg']['chv_thresh']
                # chv_ratio = np.sum(np.std(epochs.get_data(), axis=(0, 2)) > chv_thresh) / (epochs.get_data().shape[1])
                # print(f"Ratio of channels of high variance (CHV) for subject {subject}: {chv_ratio:.2f}")

                # Bad epoch detection
                if options['eeg']['bad_epoch']['autoreject_local_detection']:
                    # 1. Bad epochs detection using autoreject local
                    ar = autoreject.AutoReject(n_interpolate=options['eeg']['bad_epoch']['autoreject_n_interpolate'], random_state=11, # n_interpolate=[1, 2, 3, 4]
                            n_jobs=8, verbose=True)
                    print(f"Running AutoReject for bad epoch detection for subject {subject}...")
                    # Fit on a pseudorandom 30% subset, sampled across recording quartiles, to preserve temporal coverage while reducing runtime.
                    # Set up the pseudorandomization to select epochs across the recording quartiles
                    n_epochs_to_fit = max(1, int(np.ceil(n_epochs * 0.3)))
                    quarter_bounds = np.linspace(0, n_epochs, 5, dtype=int)
                    base_per_quarter = n_epochs_to_fit // 4
                    remainder = n_epochs_to_fit % 4
                    rng = np.random.default_rng(11)
                    selected_epoch_indices = []
                    for q in range(4):
                        start = quarter_bounds[q]
                        end = quarter_bounds[q + 1]
                        quarter_indices = np.arange(start, end)
                        target = base_per_quarter + (1 if q < remainder else 0)
                        target = min(target, len(quarter_indices))
                        if target > 0:
                            sampled = rng.choice(quarter_indices, size=target, replace=False)
                            selected_epoch_indices.extend(sampled.tolist())
                    if len(selected_epoch_indices) == 0:
                        selected_epoch_indices = [0]
                    selected_epoch_indices = np.array(sorted(set(selected_epoch_indices)))
                    # Get the epochs to fit the AutoReject model on
                    epochs_to_fit = epochs[selected_epoch_indices]
                    # Fit the AutoReject model on the selected epochs
                    ar.fit(epochs_to_fit)  
                    reject_log = ar.get_reject_log(epochs)
                    # get the bad epochs from the reject_log
                    bad_epochs_ar_local = reject_log.bad_epochs
                    # compute the ratio of bad epochs to total epochs
                    bad_epoch_ratio_ar_local = np.sum(bad_epochs_ar_local) / n_epochs
                    print(f"AutoReject local bad epoch detection for subject {subject}: {np.sum(bad_epochs_ar_local)} bad epochs out of {n_epochs} total epochs, ratio: {bad_epoch_ratio_ar_local:.2f}")

                if options['eeg']['bad_epoch']['autoreject_global_detection']:
                    # 2. bad epoch detection based on peak-to-peak amplitude threshold
                    # keep only eeg channels for the bad epoch detection based on peak-to-peak amplitude threshold
                    epochs.pick_types(eeg=True, eog=False, exclude='bads')
                    # compute the autoreject global threshold
                    reject = autoreject.get_rejection_threshold(epochs, decim=2, ch_types='eeg', random_state=11, cv=10)
                    epochs_new = epochs.drop_bad(reject=reject)
                    # compute the ratio of bad epochs to total epochs
                    bad_epoch_ratio_ar_global = (n_epochs - len(epochs_new)) / n_epochs
                    print(f"AutoReject global bad epoch detection for subject {subject}: {n_epochs - len(epochs_new)} bad epochs out of {n_epochs} total epochs, ratio: {bad_epoch_ratio_ar_global:.2f}")

                if options['eeg']['bad_epoch']['amp_detection']:
                    # 3. bad epoch detection based on amplitude threshold
                    amp_threshold = options['eeg']['bad_epoch']['amp_threshold']
                    # pick the eeg channels without the bad channels
                    picks = mne.pick_types(epochs.info, eeg=True, eog=False, exclude='bads')
                    eeg_epoch_data = epochs.get_data(picks=picks)
                    # bad epoch when at least one channel exceeds threshold
                    bad_epochs_amp_threshold = np.any(np.abs(eeg_epoch_data) > amp_threshold, axis=(1, 2))
                    bad_epoch_ratio_amp_threshold = np.sum(bad_epochs_amp_threshold) / n_epochs
                    print(f"Amplitude threshold for bad epoch detection for subject {subject}: {amp_threshold:.2e} V")
                    print(f"Number of bad epochs detected based on amplitude threshold for subject {subject}: {np.sum(bad_epochs_amp_threshold)}, ratio: {bad_epoch_ratio_amp_threshold:.2f}")

                quality = {
                "bad_channel_ratio": bad_channel_ratio,
                'oha_ratio': oha_ratio,
                #'thv_ratio': thv_ratio,
                #'chv_ratio': chv_ratio,
                "bad_epoch_ratio_ar_local": bad_epoch_ratio_ar_local,
                #"bad_epoch_ratio_ar_global": bad_epoch_ratio_ar_global,
                #"bad_epoch_ratio_amp": bad_epoch_ratio_amp_threshold
                }

                # Assign a data quality category based on the ratio of lost ratings and no ratings 
                # (e.g., good: < 10%, fair: 10-20%, poor: > 20%)
                quality_category = {
                    "bad_channel_ratio": "good" if bad_channel_ratio < options['eeg']['quality_threshold']['bad_ratio']['good'] else ("fair" if bad_channel_ratio < options['eeg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    "oha_ratio": "good" if oha_ratio < options['eeg']['quality_threshold']['bad_ratio']['good'] else ("fair" if oha_ratio < options['eeg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    #'thv_ratio': "good" if thv_ratio < options['eeg']['quality_threshold']['bad_ratio']['good'] else ("fair" if thv_ratio < options['eeg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    #'chv_ratio': "good" if chv_ratio < options['eeg']['quality_threshold']['bad_ratio']['good'] else ("fair" if chv_ratio < options['eeg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    "bad_epoch_ratio_ar_local": "good" if bad_epoch_ratio_ar_local < options['eeg']['quality_threshold']['bad_ratio']['good'] else ("fair" if bad_epoch_ratio_ar_local < options['eeg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    #"bad_epoch_ratio_ar_global": "good" if bad_epoch_ratio_ar_global < options['eeg']['quality_threshold']['bad_ratio']['good'] else ("fair" if bad_epoch_ratio_ar_global < options['eeg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    #"bad_epoch_ratio_amp": "good" if bad_epoch_ratio_amp_threshold < options['eeg']['quality_threshold']['bad_ratio']['good'] else ("fair" if bad_epoch_ratio_amp_threshold < options['eeg']['quality_threshold']['bad_ratio']['fair'] else "poor")
                }

                # Compute an overall data quality category for the rating data based on the individual quality metrics (e.g., if all metrics are good, then overall quality is good; if at least one metric is poor, then overall quality is poor; otherwise, overall quality is fair)
                # Very conservative approach
                # if all(q == "good" for q in quality_category.values()):
                #     data_quality = "good"
                # elif any(q == "poor" for q in quality_category.values()):
                #     data_quality = "poor"
                # else:
                #     data_quality = "fair"
                # Less conservative approach:
                # compute average bad ratio across the three metrics and assign overall quality based on the average bad ratio
                avg_bad_ratio = np.mean([metric for metric in quality.values()])
                if avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['good']:
                    data_quality = "good"
                elif avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['fair']:
                    data_quality = "fair"
                else:
                    data_quality = "poor"

                print(f"Data quality of EEG data for {subject}: {quality}")
                print(f"EEG data quality categories for {subject}: {quality_category}")
                print(f"Overall data quality of EEG data for {subject}: {data_quality}, average bad ratio: {avg_bad_ratio:.2f}")

                # Add the data quality information to the table
                data_quality_table = pd.concat([data_quality_table,
                    pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio,
                                   'details': {'quality': quality, 'quality_category': quality_category}}])], ignore_index=True)
                # Save the quality metrics and categories in a json file
                quality_results_file = results_path / f"{subject}_task-{task}_eeg_quality.json"
                with open(quality_results_file, 'w') as f:
                    json.dump({'quality': quality, 'quality_category': quality_category, 'overall_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio}, f, indent=4)


            #%% --------- RATING DATA -----------
            if modality == "rating":
                print(f"Checking data quality of rating data for {subject}...")

                # Load the rating data (in tsv format)
                rating_data_file = rawdata_path / f"{subject}_task-{task}_beh.tsv.gz"

                # check if rating data file exists
                if not rating_data_file.exists():
                    print(f"Rating data file not found for subject {subject}.")
                    data_quality = "missing"
                    print(f"Data quality of rating data for {subject}: {data_quality}")
                    # Add the data quality information to the table
                    data_quality_table = pd.concat([
                        data_quality_table,
                        pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': np.nan, 'details': {}}])
                    ], ignore_index=True)
                    continue

                rating_data_df = pd.read_csv(rating_data_file, sep='\t', compression='gzip')

                # Load the rating metadata (in json format)
                rating_metadata_file = rawdata_path / f"{subject}_task-{task}_beh.json"
                with open(rating_metadata_file, 'r') as f:
                    rating_metadata = json.load(f)

                # Get column names from the metadata
                rating_columns = rating_metadata['Columns']
                # Add column names as a header to the rating_data_df dataframe
                rating_data_df.columns = rating_columns

                # Extract the ratings during the video sequence (between start_time and end_time)
                rating_data_df = rating_data_df[(rating_data_df['timestamp'] >= start_time) & (rating_data_df['timestamp'] <= end_time)]
                
                # Rating quality assessment
                # Extract the following information from the rating metadata and data:
                # 1. ratio of lost ratings (ratings are lost when one of valence or arousal is NaN, but not both) for valence and arousal separately
                # 2. ratio of no ratings (no ratings are when both valence and arousal are NaN at the same time)
                print(f"Assessing rating data quality for subject {subject}...")
                n_ratings = len(rating_data_df)
                n_lost_valence = len(rating_data_df[rating_data_df['valence'].isna() & ~rating_data_df['arousal'].isna()])
                n_lost_arousal = len(rating_data_df[rating_data_df['arousal'].isna() & ~rating_data_df['valence'].isna()])
                n_no_ratings = len(rating_data_df[rating_data_df['valence'].isna() & rating_data_df['arousal'].isna()])
                ratio_lost_valence = n_lost_valence / n_ratings
                ratio_lost_arousal = n_lost_arousal / n_ratings
                ratio_no_ratings = n_no_ratings / n_ratings

                quality = {
                    "lost_valence_ratio": ratio_lost_valence,
                    "lost_arousal_ratio": ratio_lost_arousal,
                    "no_ratings_ratio": ratio_no_ratings
                }

                # Assign a data quality category based on the ratio of lost ratings and no ratings 
                # (e.g., good: < 10%, fair: 10-20%, poor: > 20%)
                quality_category = {
                    "lost_valence_ratio": "good" if ratio_lost_valence < options['rating']['quality_threshold']['lost_ratings_ratio']['good'] else ("fair" if ratio_lost_valence < options['rating']['quality_threshold']['lost_ratings_ratio']['fair'] else "poor"),
                    "lost_arousal_ratio": "good" if ratio_lost_arousal < options['rating']['quality_threshold']['lost_ratings_ratio']['good'] else ("fair" if ratio_lost_arousal < options['rating']['quality_threshold']['lost_ratings_ratio']['fair'] else "poor"),
                    "no_ratings_ratio": "good" if ratio_no_ratings < options['rating']['quality_threshold']['no_ratings_ratio']['good'] else ("fair" if ratio_no_ratings < options['rating']['quality_threshold']['no_ratings_ratio']['fair'] else "poor")
                }

                # Compute an overall data quality category for the rating data based on the individual quality metrics (e.g., if all metrics are good, then overall quality is good; if at least one metric is poor, then overall quality is poor; otherwise, overall quality is fair)
                # Very conservative approach
                # if all(q == "good" for q in quality_category.values()):
                #     data_quality = "good"
                # elif any(q == "poor" for q in quality_category.values()):
                #     data_quality = "poor"
                # else:
                #     data_quality = "fair"
                # Less conservative approach:
                # compute average bad ratio across the three metrics and assign overall quality based on the average bad ratio
                avg_bad_ratio = np.mean([metric for metric in quality.values()])
                if avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['good']:
                    data_quality = "good"
                elif avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['fair']:
                    data_quality = "fair"
                else:
                    data_quality = "poor"

                print(f"Data quality of rating data for {subject}: {quality}")
                print(f"Rating data quality categories for {subject}: {quality_category}")
                print(f"Overall data quality of rating data for {subject}: {data_quality}, average bad ratio: {avg_bad_ratio:.2f}")

                # Plot the rating data
                # use plotly and save html
                fig = px.line(rating_data_df, x='timestamp', y=['valence', 'arousal'], title=f"Rating data for subject {subject} (quality: {data_quality}, average bad ratio: {avg_bad_ratio:.2f})", labels={'value': 'Rating', 'variable': 'Rating type'})
                fig.write_html(results_path / f"{subject}_task-{task}_rating.html")
                if show_plots:
                    fig.show()

                # Add the data quality information to the table
                data_quality_table = pd.concat([data_quality_table,
                    pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio,
                                   'details': {'quality': quality, 'quality_category': quality_category}}])], ignore_index=True)
                # Save the quality metrics and categories in a json file
                quality_results_file = results_path / f"{subject}_task-{task}_rating_quality.json"
                with open(quality_results_file, 'w') as f:
                    json.dump({'quality': quality, 'quality_category': quality_category, 'overall_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio}, f, indent=4)

            #%% --------- ECG DATA -----------
            elif modality == "ecg":
                print(f"Checking data quality of ECG data for {subject}...")

                # Check if ECG signal is present in the data
                if 'ecg' not in physio_df.columns:
                    print(f"ECG signal not found in the data for subject {subject}.")
                    data_quality = "missing"
                    print(f"Data quality of ECG data for {subject}: {data_quality}")
                    # Add the data quality information to the table
                    data_quality_table = pd.concat([data_quality_table,
                        pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': np.nan, 'details': {}}])], ignore_index=True)
                    continue
 
                # ECG rescaling
                # Neurokit expects the ECG signal to be in millivolts (mV). If the signal is in a different unit (e.g., microvolts), it needs to be rescaled to mV before applying the ECG processing functions.
                if physio_metadata['cardiac']['Units'] == 'V':
                    print(f"ECG signal is in volts (V) for subject {subject}. Rescaling to millivolts (mV)...")
                    ecg_df = physio_df['ecg'].copy() * 1000 # scale and save ECG df (one data sample per row)
                else:
                    ecg_df = physio_df['ecg'].copy() # save ECG df (one data sample per row)                   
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

                # ECG quality assessment
                print(f"Assessing ECG signal quality for subject {subject}...")
                # Compute the ECG quality metrics using NeuroKit2 templatematch
                beat_corr = nk.ecg_quality(ecg_clean, sampling_rate=physio_sfreq, method="templatematch")
                # create mask for values < the threshold
                beat_corr_mask = beat_corr < options['ecg']['quality_threshold']['templatematch']
                # Compute the percentage of beats with correlation below the threshold
                templatematch_bad_ratio = np.sum(beat_corr_mask) / len(beat_corr_mask)
                # Compute the ECG quality metrics using NeuroKit2 ho2025
                rr_predict_acc = nk.ecg_quality(ecg_clean, sampling_rate=physio_sfreq, method="ho2025")
                # Compute the percentage of beats with quality of 0 (poor quality) according to ho2025
                ho2025_bad_ratio = np.sum(rr_predict_acc == 0) / len(rr_predict_acc)
                # Compute the ECG quality metrics using NeuroKit2 zhao2018
                quality_label = nk.ecg_quality(ecg_clean, sampling_rate=physio_sfreq, method="zhao2018", approach="fuzzy")

                # Create a dictionary to store the ECG quality metrics
                quality = {
                    "zhao2018": quality_label,
                    #"templatematch": beat_corr,
                    "templatematch_bad_ratio": templatematch_bad_ratio,
                    #"ho2025": rr_predict_acc,
                    "ho2025_bad_ratio": ho2025_bad_ratio
                }
                # Assign a data quality category based on the ECG quality metrics and the defined thresholds
                quality_category = {
                    "zhao2018": "good" if quality['zhao2018'] == options['ecg']['quality_threshold']['zhao2018']['good'] else ("fair" if quality['zhao2018'] == options['ecg']['quality_threshold']['zhao2018']['fair'] else "poor"),
                    "templatematch_bad_ratio": "good" if quality['templatematch_bad_ratio'] <= options['ecg']['quality_threshold']['bad_ratio']['good'] else ("fair" if quality['templatematch_bad_ratio'] <= options['ecg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    "ho2025_bad_ratio": "good" if quality['ho2025_bad_ratio'] <= options['ecg']['quality_threshold']['bad_ratio']['good'] else ("fair" if quality['ho2025_bad_ratio'] <= options['ecg']['quality_threshold']['bad_ratio']['fair'] else "poor")
                }

                # Compute an overall data quality category for the ECG signal based on the individual quality metrics (e.g., if all metrics are good, then overall quality is good; if at least one metric is poor, then overall quality is poor; otherwise, overall quality is fair)
                # Very conservative approach
                # if all(q == "good" for q in quality_category.values()):
                #     data_quality = "good"
                # elif any(q == "poor" for q in quality_category.values()):
                #     data_quality = "poor"
                # else:                    
                #     data_quality = "fair"
                # Less conservative approach:
                # compute average bad ratio across the metrics (excluding the zhao2018 metric) and assign overall quality based on the average bad ratio
                avg_bad_ratio = np.mean([value for key, value in quality.items() if key != 'zhao2018'])
                if avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['good']:
                    data_quality = "good"
                elif avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['fair']:
                    data_quality = "fair"
                else:
                    data_quality = "poor"
    
                print(f"ECG signal quality for subject {subject}: {quality}")
                print(f"ECG signal quality categories for subject {subject}: {quality_category}")
                print(f"Overall data quality of ECG signal for subject {subject}: {data_quality}, average bad ratio: {avg_bad_ratio:.2f}")

                # Plot the ECG signal
                # use plotly and save html
                ecg_df = pd.DataFrame({'time': physio_df['timestamp'], 'ecg': ecg_clean, 'ecg_raw': ecg_arr})
                fig = px.line(ecg_df, x='time', y=['ecg_raw', 'ecg'], title=f"ECG signal for subject {subject} (quality: {data_quality}, average bad ratio: {avg_bad_ratio:.2f})", labels={'value': 'ECG signal', 'variable': 'Signal type'})
                fig_file = results_path / f"{subject}_task-{task}_ecg_quality_plot.html"
                fig.write_html(fig_file)
                if show_plots:
                    fig.show()

                # if show_plots:
                #     nk.signal_plot([ecg_clean], sampling_rate=physio_sfreq, title=f"ECG signal for subject {subject} (quality: {data_quality})")

                # Add the data quality information to the table
                data_quality_table = pd.concat([data_quality_table,
                    pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio,
                                   'details': {'quality': quality, 'quality_category': quality_category}}])], ignore_index=True)
                # Save the quality metrics and categories in a json file
                quality_results_file = results_path / f"{subject}_task-{task}_ecg_quality.json"
                with open(quality_results_file, 'w') as f:
                    json.dump({'quality': quality, 'quality_category': quality_category, 'overall_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio}, f, indent=4)
            
            #%% --------- RESPIRATION DATA -----------
            elif modality == "resp":
                print(f"Checking data quality of respiration data for {subject}...")

                # Check if respiration signal is present in the data
                if 'resp' not in physio_df.columns:
                    print(f"Respiration signal not found in the data for subject {subject}.")
                    data_quality = "missing"
                    print(f"Data quality of respiration data for {subject} for {subject}: {data_quality}")
                    # Add the data quality information to the table
                    data_quality_table = pd.concat([data_quality_table,
                        pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': np.nan, 'details': {}}])], ignore_index=True)
                    continue

                resp_df = physio_df['resp'].copy()    
                resp_arr = resp_df.values

                #TODO: check if works as expected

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
                    resp_smooth_zscore = zscore(resp_smooth, nan_policy='omit')
                else:
                    resp_smooth_zscore = resp_smooth.copy()

                # RESP quality assessment
                print(f"Assessing respiration signal quality for subject {subject}...")
                # Compute the respiration quality metrics using NeuroKit2 templatematch
                breath_corr = nk.rsp_quality(resp_smooth_zscore, sampling_rate=physio_sfreq, method="templatematch")
                # create mask for values < the threshold
                breath_corr_mask = breath_corr < options['resp']['quality_threshold']['templatematch']
                # Compute the percentage of beats with correlation below the threshold
                templatematch_bad_ratio = np.sum(breath_corr_mask) / len(breath_corr_mask)

                quality = {
                    #"templatematch": breath_corr,
                    "templatematch_bad_ratio": templatematch_bad_ratio
                }

                # Assign a data quality category based on the respiration quality metrics and the defined thresholds
                quality_category = {
                    "templatematch_bad_ratio": "good" if quality['templatematch_bad_ratio'] <= options['resp']['quality_threshold']['bad_ratio']['good'] else ("fair" if quality['templatematch_bad_ratio'] <= options['resp']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                }

                # Compute an overall data quality category for the respiration signal based on the individual quality metrics (e.g., if all metrics are good, then overall quality is good; if at least one metric is poor, then overall quality is poor; otherwise, overall quality is fair)
                # Very conservative approach
                # if all(q == "good" for q in quality_category.values()):
                #     data_quality = "good"
                # elif any(q == "poor" for q in quality_category.values()):
                #     data_quality = "poor"
                # else:
                #     data_quality = "fair"
                # Less conservative approach:
                # compute average bad ratio across the metrics and assign overall quality based on the average bad ratio
                avg_bad_ratio = np.mean([metric for metric in quality.values()])
                if avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['good']:
                    data_quality = "good"
                elif avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['fair']:
                    data_quality = "fair"
                else:
                    data_quality = "poor"

                print(f"Respiration signal quality for subject {subject}: {quality}")
                print(f"Respiration signal quality categories for subject {subject}: {quality_category}")
                print(f"Overall data quality of respiration signal for subject {subject}: {data_quality}, average bad ratio: {avg_bad_ratio:.2f}")

                # Plot the RESP signal
                # use plotly and save html
                resp_df = pd.DataFrame({'time': physio_df['timestamp'], 'resp': resp_smooth_zscore, 'resp_raw': resp_arr})
                fig = px.line(resp_df, x='time', y=['resp_raw', 'resp'], title=f"Respiration signal for subject {subject} (quality: {data_quality}, average bad ratio: {avg_bad_ratio:.2f})", labels={'value': 'Respiration signal', 'variable': 'Signal type'})
                fig_file = results_path / f"{subject}_task-{task}_resp_quality_plot.html"
                fig.write_html(fig_file)
                if show_plots:
                    fig.show()

                # Add the data quality information to the table
                data_quality_table = pd.concat([data_quality_table,
                    pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio,
                                   'details': {'quality': quality, 'quality_category': quality_category}}])], ignore_index=True)
                
                # Save the quality metrics and categories in a json file
                quality_results_file = results_path / f"{subject}_task-{task}_resp_quality.json"
                with open(quality_results_file, 'w') as f:
                    json.dump({'quality': quality, 'quality_category': quality_category, 'overall_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio}, f, indent=4)


            #%% --------- PPG DATA -----------
            elif modality == "ppg":
                print(f"Checking data quality of PPG data for {subject}...")
                
                # Check if PPG signal is present in the data
                if 'ppg' not in physio_df.columns:
                    print(f"PPG signal not found in the data for subject {subject}.")
                    data_quality = "missing"
                    print(f"Data quality of PPG data for {subject}: {data_quality}")
                    # Add the data quality information to the table
                    data_quality_table = pd.concat([data_quality_table,
                        pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': np.nan, 'details': {}}])], ignore_index=True)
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

                # PPG quality assessment
                print(f"Assessing PPG signal quality for subject {subject}...")
                # Compute the PPG quality metrics using NeuroKit2 templatematch
                pulse_wave_corr = nk.ppg_quality(ppg_clean, sampling_rate=physio_sfreq, method="templatematch")
                # create mask for values < the threshold
                pulse_wave_corr_mask = pulse_wave_corr < options['ppg']['quality_threshold']['templatematch']
                # Compute the percentage of beats with correlation below the threshold
                templatematch_bad_ratio = np.sum(pulse_wave_corr_mask) / len(pulse_wave_corr_mask)
                # Compute the PPG quality metrics using NeuroKit2 ho2025
                rr_predict_acc = nk.ppg_quality(ppg_clean, sampling_rate=physio_sfreq, method="ho2025")
                # Compute the percentage of beats with quality of 0 (poor quality) according to ho2025
                ho2025_bad_ratio = np.sum(rr_predict_acc == 0) / len(rr_predict_acc)
                # Compute the PPG quality metrics using NeuroKit2 kurtosis, following the parameters in Selvaraj et al. (2011)
                kurtosis = nk.ppg_quality(ppg_clean, sampling_rate=physio_sfreq, method="kurtosis", window_sec = 60, overlap_sec = 50)
                # create mask for values > the threshold
                kurtosis_mask = kurtosis > options['ppg']['quality_threshold']['kurtosis']
                # Compute the percentage of kurtosis below the threshold
                kurtosis_bad_ratio = np.sum(kurtosis_mask) / len(kurtosis_mask)
                # Compute the PPG quality metrics using NeuroKit2 entropy, following the parameters in Selvaraj et al. (2011)
                entropy = nk.ppg_quality(ppg_clean, sampling_rate=physio_sfreq, method="entropy", window_sec = 60, overlap_sec = 50, no_bins = 16)
                # create mask for values < the threshold
                entropy_mask = entropy < options['ppg']['quality_threshold']['entropy']
                # Compute the percentage of entropy below the threshold
                entropy_bad_ratio = np.sum(entropy_mask) / len(entropy_mask)

                quality = {
                    #"templatematch": pulse_wave_corr,
                    "templatematch_bad_ratio": templatematch_bad_ratio,
                    #"ho2025": rr_predict_acc,
                    "ho2025_bad_ratio": ho2025_bad_ratio,
                    #"kurtosis": kurtosis,
                    "kurtosis_bad_ratio": kurtosis_bad_ratio,
                    #"entropy": entropy,
                    "entropy_bad_ratio": entropy_bad_ratio
                }

                # Assign a data quality category based on the PPG quality metrics and the defined thresholds
                quality_category = {
                    "templatematch_bad_ratio": "good" if quality['templatematch_bad_ratio'] <= options['ppg']['quality_threshold']['bad_ratio']['good'] else ("fair" if quality['templatematch_bad_ratio'] <= options['ppg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    "ho2025_bad_ratio": "good" if quality['ho2025_bad_ratio'] <= options['ppg']['quality_threshold']['bad_ratio']['good'] else ("fair" if quality['ho2025_bad_ratio'] <= options['ppg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    "kurtosis_bad_ratio": "good" if quality['kurtosis_bad_ratio'] <= options['ppg']['quality_threshold']['bad_ratio']['good'] else ("fair" if quality['kurtosis_bad_ratio'] <= options['ppg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                    "entropy_bad_ratio": "good" if quality['entropy_bad_ratio'] <= options['ppg']['quality_threshold']['bad_ratio']['good'] else ("fair" if quality['entropy_bad_ratio'] <= options['ppg']['quality_threshold']['bad_ratio']['fair'] else "poor"),
                }

                # Compute an overall data quality category for the PPG signal based on the individual quality metrics (e.g., if all metrics are good, then overall quality is good; if at least one metric is poor, then overall quality is poor; otherwise, overall quality is fair)
                # Very conservative approach
                # if all(q == "good" for q in quality_category.values()):
                #     data_quality = "good"
                # elif any(q == "poor" for q in quality_category.values()):
                #     data_quality = "poor"
                # else:                    
                #     data_quality = "fair"
                # Less conservative approach:
                # compute average bad ratio across the metrics and assign overall quality based on the average bad ratio
                avg_bad_ratio = np.mean([metric for metric in quality.values()])
                if avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['good']:
                    data_quality = "good"
                elif avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['fair']:
                    data_quality = "fair"
                else:
                    data_quality = "poor"

                print(f"PPG signal quality for subject {subject}: {quality}")
                print(f"PPG signal quality categories for subject {subject}: {quality_category}")
                print(f"Overall data quality of PPG signal for subject {subject}: {data_quality}, average bad ratio: {avg_bad_ratio:.2f}")

                # Plot the PPG signal
                # use plotly and save html
                ppg_df = pd.DataFrame({'time': physio_df['timestamp'], 'ppg_clean': ppg_clean, 'ppg_raw': ppg_arr})
                fig = px.line(ppg_df, x='time', y=['ppg_raw', 'ppg_clean'], title=f"PPG signal for subject {subject} (quality: {data_quality}, average bad ratio: {avg_bad_ratio:.2f})", labels={'value': 'PPG signal', 'variable': 'Signal type'})
                fig_file = results_path / f"{subject}_task-{task}_ppg_quality_plot.html"
                fig.write_html(fig_file)
                if show_plots:
                    fig.show()

                # Add the data quality information to the table
                data_quality_table = pd.concat([data_quality_table,
                    pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio,
                                   'details': {'quality': quality, 'quality_category': quality_category}}])], ignore_index=True)    
                # Save the quality metrics and categories in a json file
                quality_results_file = results_path / f"{subject}_task-{task}_ppg_quality.json"
                with open(quality_results_file, 'w') as f:
                    json.dump({'quality': quality, 'quality_category': quality_category, 'overall_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio}, f, indent=4)

                    
            #%% --------- GSR DATA -----------
            elif modality == "gsr":
                print(f"Checking data quality of GSR data for {subject}...")
                
                # Check if GSR signal is present in the data
                if 'gsr' not in physio_df.columns:
                    print(f"GSR signal not found in the data for subject {subject}.")
                    data_quality = "missing"
                    print(f"Data quality of GSR data for {subject}: {data_quality}")
                    # Add the data quality information to the table
                    data_quality_table = pd.concat([data_quality_table,
                        pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': np.nan, 'details': {}}])], ignore_index=True)
                    continue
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

                # gsr quality assessment
                print(f"Assessing GSR signal quality for subject {subject}...")
                quality = {
                    "artefact_number": n_artifacts,
                    "artefact_ratio": n_artifacts / len(gsr_tonic)
                }

                # Assign a data quality category based on the gsr quality metrics and the defined thresholds
                quality_category = {
                    "artefact_ratio": "good" if quality['artefact_ratio'] <= options['gsr']['quality_threshold']['bad_ratio']['good'] else ("fair" if quality['artefact_ratio'] <= options['gsr']['quality_threshold']['bad_ratio']['fair'] else "poor")
                }

                # Compute an overall data quality category for the gsr signal based on the individual quality metrics (e.g., if all metrics are good, then overall quality is good; if at least one metric is poor, then overall quality is poor; otherwise, overall quality is fair)
                # Very conservative approach
                # if all(q == "good" for q in quality_category.values()):
                #     data_quality = "good"
                # elif any(q == "poor" for q in quality_category.values()):
                #     data_quality = "poor"
                # else:
                #     data_quality = "fair"
                # Less conservative approach:
                # compute average bad ratio across the metrics and assign overall quality based on the average bad ratio
                avg_bad_ratio = np.mean([value for key, value in quality.items() if key != 'artefact_number'])
                if avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['good']:
                    data_quality = "good"
                elif avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['fair']:
                    data_quality = "fair"
                else:
                    data_quality = "poor"

                print(f"gsr signal quality for subject {subject}: {quality}")
                print(f"Overall data quality of gsr signal for subject {subject}: {data_quality}, average bad ratio: {avg_bad_ratio:.2f}")

                # Plot the gsr signal with the artefacts marked
                # use plotly and save html
                #gsr_df = pd.DataFrame({'time': physio_df['timestamp'], 'gsr_clean': gsr_clean, 'gsr_raw': gsr_arr, 'artifact_mask': artifact_mask})
                #fig = px.line(gsr_df, x='time', y=['gsr_raw', 'gsr_clean'], title=f"gsr signal for subject {subject} (quality: {data_quality})", labels={'value': 'gsr signal', 'variable': 'Signal type'})
                # Add the artefacts to the plot as red dots
                #fig.add_scatter(x=gsr_df['time'][artifact_mask], y=gsr_df['gsr_clean'][artifact_mask], mode='markers', marker=dict(color='red', size=5), name='Artefacts')

                gsr_df = pd.DataFrame({'time': physio_df['timestamp'], 'gsr_clean': gsr_clean, 'gsr_corrected': gsr_corrected, 'gsr_raw': gsr_arr, 'gsr_tonic': gsr_tonic, 'gsr_phasic': gsr_phasic})
                plt.figure(figsize=(20, 10))
                plt.plot(gsr_df['time'], gsr_df['gsr_raw'], label='Raw GSR', color='gray', alpha=0.5)
                plt.plot(gsr_df['time'], gsr_df['gsr_clean'], label='Cleaned GSR', color='blue', alpha=0.8)
                plt.plot(gsr_df['time'], gsr_df['gsr_tonic'], label='Tonic GSR', color='green', alpha=0.8)
                plt.plot(gsr_df['time'], gsr_df['gsr_phasic'], label='Phasic GSR', color='orange', alpha=0.8)
                plt.plot(gsr_df['time'], gsr_df['gsr_corrected'], label='Corrected GSR', color='red', alpha=0.8)
                plt.title(f"GSR signal for subject {subject} (quality: {data_quality}, average bad ratio: {avg_bad_ratio:.2f})")
                plt.xlabel("Time")
                plt.ylabel("GSR Signal")
                plt.legend()
                plt.tight_layout()
                plt_file = results_path / f"{subject}_task-{task}_gsr_quality_plot.png"
                plt.savefig(plt_file)
                if show_plots:
                    plt.show()
                
                # fig = px.line(gsr_df, x='time', y=['gsr_raw', 'gsr_clean', 'gsr_corrected'], title=f"gsr signal for subject {subject} (quality: {data_quality})", labels={'value': 'gsr signal', 'variable': 'Signal type'})
                # fig_file = results_path / f"{subject}_task-{task}_gsr_quality_plot.html"
                # fig.write_html(fig_file)
                # if show_plots:
                #     fig.show()

                # Add the data quality information to the table
                data_quality_table = pd.concat([data_quality_table,
                    pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio,
                                   'details': {'quality': quality, 'quality_category': quality_category}}])], ignore_index=True)
                
                # Save the quality metrics and categories in a json file
                quality_results_file = results_path / f"{subject}_task-{task}_gsr_quality.json"
                with open(quality_results_file, 'w') as f:
                    json.dump({'quality': quality, 'quality_category': quality_category, 'overall_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio}, f, indent=4)
                
            #%% --------- PUPILLOMETRY DATA -----------
            if modality == "pupil":
                print(f"Checking data quality of pupil data for {subject}...")

                # Load the eye-tracking data (in tsv format)
                eyetrack_data_file = rawdata_path / f"{subject}_task-{task}_recording-eye{options['pupil']['eye']}_physio.tsv.gz"

                # check if eye-tracking data file exists
                if not eyetrack_data_file.exists():
                    print(f"Eye-tracking data file not found for subject {subject}.")
                    data_quality = "missing"
                    print(f"Data quality of pupil data for {subject}: {data_quality}")
                    # Add the data quality information to the table
                    data_quality_table = pd.concat([
                        data_quality_table,
                        pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': np.nan, 'details': {}}])
                    ], ignore_index=True)
                    continue

                eyetrack_data_df = pd.read_csv(eyetrack_data_file, sep='\t', compression='gzip')

                # Load the pupil metadata (in json format)
                eyetrack_metadata_file = rawdata_path / f"{subject}_task-{task}_recording-eye{options['pupil']['eye']}_physio.json"
                with open(eyetrack_metadata_file, 'r') as f:
                    eyetrack_metadata = json.load(f)

                # Get column names from the metadata
                eyetrack_columns = eyetrack_metadata['Columns']
                # Add column names as a header to the pupil_data_df dataframe
                eyetrack_data_df.columns = eyetrack_columns

                # Extract the eye-tracking data during the video sequence (between start_time and end_time)
                eyetrack_data_df = eyetrack_data_df[(eyetrack_data_df['timestamp'] >= start_time) & (eyetrack_data_df['timestamp'] <= end_time)]

                # Keep only pupil data
                pupil_data_df = eyetrack_data_df[['timestamp', 'pupil_size']].copy()

                # Pupil quality assessment
                # Ratio of missing pupil measurements (pupil measurements are lost when the pupil diameter is nan coding value)
                print(f"Assessing pupil data quality for subject {subject}...")
                n_missing = pupil_data_df['pupil_size'].isna().sum()
                ratio_missing = n_missing / len(pupil_data_df)

                quality = {
                    "ratio_missing": ratio_missing
                }

                # Assign a data quality category based on the ratio of lost ratings and no ratings 
                # (e.g., good: < 10%, fair: 10-20%, poor: > 20%)
                quality_category = {
                    "ratio_missing": "good" if ratio_missing < options['pupil']['quality_threshold']['missing_ratio']['good'] else ("fair" if ratio_missing < options['pupil']['quality_threshold']['missing_ratio']['fair'] else "poor")
                }

                # Compute an overall data quality category for the pupil data based on the individual quality metrics (e.g., if all metrics are good, then overall quality is good; if at least one metric is poor, then overall quality is poor; otherwise, overall quality is fair)
                # Very conservative approach
                # if all(q == "good" for q in quality_category.values()):
                #     data_quality = "good"
                # elif any(q == "poor" for q in quality_category.values()):
                #     data_quality = "poor"
                # else:
                #     data_quality = "fair"
                # Less conservative approach:
                # compute average bad ratio across the metrics and assign overall quality based on the average bad ratio
                avg_bad_ratio = np.mean([metric for metric in quality.values()])
                if avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['good']:
                    data_quality = "good"
                elif avg_bad_ratio < options['overall_quality']['bad_ratio_threshold']['fair']:
                    data_quality = "fair"
                else:
                    data_quality = "poor"

                print(f"Data quality of pupil data for {subject}: {quality}")
                print(f"Pupil data quality categories for {subject}: {quality_category}")
                print(f"Overall data quality of pupil data for {subject}: {data_quality}, average missing ratio: {avg_bad_ratio:.2f}")

                # Plot the pupil data
                # use plotly and save html
                fig = px.line(pupil_data_df, x='timestamp', y='pupil_size', title=f"Pupil data for subject {subject} (quality: {data_quality}, average bad ratio: {avg_bad_ratio:.2f})", labels={'value': 'Pupil Diameter', 'variable': 'Pupil Type'})
                fig.write_html(results_path / f"{subject}_task-{task}_pupil.html")
                if show_plots:
                    fig.show()

                # Add the data quality information to the table
                data_quality_table = pd.concat([data_quality_table,
                    pd.DataFrame([{'subject': subject, 'modality': modality, 'data_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio, 
                                   'details': {'quality': quality, 'quality_category': quality_category}}])], ignore_index=True)
                # Save the quality metrics and categories in a json file
                quality_results_file = results_path / f"{subject}_task-{task}_pupil_quality.json"
                with open(quality_results_file, 'w') as f:
                    json.dump({'quality': quality, 'quality_category': quality_category, 'overall_quality': data_quality, 'avg_bad_ratio': avg_bad_ratio}, f, indent=4)


    # Save the data quality table as a csv file
    data_quality_table_file = results_dir / f"data_quality_overview.csv"
    # Add a color code column to the table based on the data quality category, after the data_quality column
    data_quality_table['color_code'] = data_quality_table['data_quality'].map(color_code)
    # Reorder columns to place the color_code column after the data_quality column
    cols = list(data_quality_table.columns)
    cols.remove('color_code')
    cols.insert(cols.index('data_quality') + 1, 'color_code')
    data_quality_table = data_quality_table[cols]
    # Sort the table by subject and modality
    data_quality_table = data_quality_table.sort_values(by=['subject', 'modality'])
    data_quality_table.to_csv(data_quality_table_file, index=False, sep=',')
    print(f"Data quality overview table saved to {data_quality_table_file}.")

    return data_quality_table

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
    # Run the main function
    data_quality_table = data_quality_check()


