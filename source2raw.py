"""
Script for converting source data from .xdf files to raw data in BIDS format (version 1.11.1).
https://bids-specification.readthedocs.io/

Optional: Plot the raw data for quick inspection.

Required packages: pyxdf, mne, pandas, numpy, matplotlib, json, pathlib, collections

Author: Antonin Fourcade, Lucy Roellecke
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 30.04.2024
Last update: 10.09.2026
"""

def source2raw(subjects=[f"sub-{i:03d}" for i in range(1, 48)],
            data_dir = "F:/AffectiveVR/avr_physio/data",
            results_dir = "F:/AffectiveVR/avr_physio/results",
            show_plots=False,
            debug=False):
    """
    Convert source (including XDF) recordings into raw BIDS-compatible subject folders.

    The function reads behavioral and physiological streams from each participant's XDF file, checks the available
    streams, optionally plots the raw signals for inspection, and writes the extracted data to the appropriate BIDS
    subfolders. It also create a dataset description, participant file, a phenotype folder for questionnaires, and stimulus-related files.

    The conversion includes:
    1. Dataset description in JSON format.
    2. Participant information in TSV format and JSON sidecars.
    3. Phenotype folder for pre- and post-survey questionnaires in TSV format and JSON sidecars.
    4. Event markers and their JSON sidecars.
    5. Continuous ratings as behavioral TSV files, and their JSON sidecars.
    6. Head movement as motion TSV files plus channel metadata and JSON sidecars.
    7. Eye-tracking streams for the left, right, and combined gaze recordings, and their JSON sidecars.
    8. EEG data and channel metadata, and their JSON sidecars.
    9. Physiological data such as cardiac, respiration, PPG, and GSR signals, and their JSON sidecars.
    10. Stimulus-related files for audio and visual features (extracted from video sequence) in TSV format and JSON sidecars.
    
    Parameters
    ----------
    subjects : list of str
        List of subject IDs to process. Each subject ID should be in the format 'sub-XXX'.
    data_dir : str
        Path to the directory containing the source data (.xdf files).
    results_dir : str
        Path to the directory where the data visualization will be saved.
    show_plots : bool
        If True, display the plots of the raw data for quick inspection. Default is False.
    debug : bool
        If True, only process the first subject in the list for debugging purposes. Default is False.
    """
    # %% Import
    import gzip
    import json
    from pathlib import Path
    import matplotlib.pyplot as plt
    import mne
    import numpy as np
    import pandas as pd
    import pyxdf
    from matplotlib import cm
    from collections import defaultdict

    # %% Set global vars & paths >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
    task = "avr"  # Task name

    # Debug mode: Only process the one subject
    if debug:
        subjects = [subjects[0]]

    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    sourcedata_name = "sourcedata"  # sourcedata folder
    phenotype_name = "phenotype"  # phenotypes folder

    # Set parameters for raw data processing
    rating_na_coding = -99  # how NA values are coded in the source ratings
    raw_na_coding = 'n/a'  # how NA values will be coded in the BIDS raw data
    gsr_gradient = 25  # Gradient for GSR data, in milliVolt per microSiemens, according to BrainProducts
    gsr_convert = True  # Whether to convert GSR data from mV to microSiemens using the gradient
    resp_gradient = 1  # Gradient for respiration data, in milliVolt per ARU (arbitrary respiratory units), according to BrainProducts
    resp_convert = True  # Whether to convert respiration data from mV to ARU  using the gradient
    ppg_gradient = 1  # Gradient for PPG data, in milliVolt per APU (arbitrary ppg units), according to BrainProducts
    ppg_convert = True  # Whether to convert PPG data from APU to microSiemens using the gradient

    # video frame rate in Hz (frames per second)
    video_fs = 30
    # video names in video sequence
    video_names = {
        "video1": "spaceship",
        "video2": "invasion",
        "video3": "spaceship",
        "video4": "asteroids",
        "video5": "spaceship",
        "video6": "underwood",
        "video7": "spaceship",
    }

    # video links
    video_links = {
        "spaceship": "./stimuli/spaceship.mp4",
        "invasion": "https://youtu.be/SZ0fKW5PttM?si=G23Zm60xveVJUBWy",
        "asteroids": "https://youtu.be/jEUnBEKEKCs?si=UInxqexWmyITI816",
        "underwood": "./stimuli/underwood.mp4",
    }
    
    # event names in the event stream corresponding to the video sequence
    event_names = [
        'start_resting_state_eye_open',
        'end_resting_state_eye_open',
        'start_resting_state_eye_closed',
        'end_resting_state_eye_closed',
        'start_training_block',
        'start_training_video',
        'start_experiment',
        f'start_{video_names["video1"]}',
        f'end_{video_names["video1"]}',
        f'start_{video_names["video2"]}',
        f'end_{video_names["video2"]}',
        f'start_{video_names["video3"]}',
        f'end_{video_names["video3"]}',
        f'start_{video_names["video4"]}',
        f'end_{video_names["video4"]}',
        f'start_{video_names["video5"]}',
        f'end_{video_names["video5"]}',
        f'start_{video_names["video6"]}',
        f'end_{video_names["video6"]}',
        f'start_{video_names["video7"]}',
        f'end_{video_names["video7"]}',
        'end_experiment',
        'end_summary_rating',
        'start_resting_state_eye_open',
        'end_resting_state_eye_open',
        'start_resting_state_eye_closed',
        'end_resting_state_eye_closed',
    ]
    
    # Create phenotype directory if it does not exist
    phenotypes_dir = data_dir / phenotype_name
    phenotypes_dir.mkdir(parents=True, exist_ok=True)

    # Offset correction for LSL-BrainAmp fixed delay of 10 ms
    # Set to "False" if no offset correction is needed
    lsloffset_corr = True
    lsloffset = 0.010  # LSL markers precede the actual stimulus presentation by approx. 10 ms

    # Indicate flubber frequency, valence, and arousal ranges for imputation of lost data
    flubber_frequency_range = (0.5, 2.5)  # Example range, replace with actual values
    valence_range = (-1, 1)  # Example range, replace with actual values
    arousal_range = (-1, 1)  # Example range, replace with actual values
    fix_arousal = True  # Whether to impute lost arousal data points based on flubber frequency data

    # Survey files
    pre_survey_file = data_dir / sourcedata_name / "data_avr_phase3_pre_survey.csv"
    post_survey_file = data_dir / sourcedata_name / "data_avr_phase3_post_survey.csv"
    subject_code = {'sub-id': 'A102s'}

    # Stimulus features files
    audio_stim_filename = 'stim_audio_features' # name of the audio features file (without extension)
    visual_stim_filename = 'visual-stats-history_30-fps' # name of the visual features file (without extension)
    file_extension = '.csv' # extension of the audio and visual features files
    datatype_stim = "beh" # modality of the stimulus features data (where to save it in BIDS format)

    # Define the streams to be selected for further processing
    selected_streams = [
        "Events",
        "RatingCR",
        "Head.PosRot",
        "EDIA.Eye.CENTER",
        "EDIA.Eye.LEFT",
        "EDIA.Eye.RIGHT",
        "LiveAmpSN-054206-0127",
    ]
    stream_modality_mapping = {
        "Events": "events",
        "RatingCR": "beh",
        "Head.PosRot": "motion",
        "EDIA.Eye.CENTER": "eyetrack",
        "EDIA.Eye.LEFT": "eyetrack",
        "EDIA.Eye.RIGHT": "eyetrack",
        "LiveAmpSN-054206-0127": "eeg",
    }
    stream_sampling_rate = { # in Hz
        "RatingCR": 90,
        "Head.PosRot": 90,
        "EDIA.Eye.CENTER": 120,
        "EDIA.Eye.LEFT": 120,
        "EDIA.Eye.RIGHT": 120,
        "LiveAmpSN-054206-0127": 500,
    }
    stream_dimensions = {
        "RatingCR": {0: "valence", 1: "arousal", 2: "flubber_frequency", 3: "flubber_amplitude"},
        "Head.PosRot": {0: "PosX", 1: "PosY", 2: "PosZ", 3: "Pitch", 4: "Yaw", 5: "Roll"},
        "EDIA.Eye.CENTER": {
            0: "PosX",
            1: "PosY",
            2: "PosZ",
            3: "Pitch",
            4: "Yaw",
            5: "Roll",
            6: "PupilDiameter",
            7: "Confidence",
            8: "TimestampET",
        },
        "EDIA.Eye.LEFT": {
            0: "PosX",
            1: "PosY",
            2: "PosZ",
            3: "Pitch",
            4: "Yaw",
            5: "Roll",
            6: "PupilDiameter",
            7: "Confidence",
            8: "TimestampET",
        },
        "EDIA.Eye.RIGHT": {
            0: "PosX",
            1: "PosY",
            2: "PosZ",
            3: "Pitch",
            4: "Yaw",
            5: "Roll",
            6: "PupilDiameter",
            7: "Confidence",
            8: "TimestampET",
        },
    }

    # List of the available streams in XDF file:
    # 'Head.PosRot':            Head movement from VR HMD
    #                           6 dimensions (PosX, PosY, PosZ, Pitch, Yaw, Roll)
    #                           90 Hz, float32
    #                           Length 145192 samples
    # 'EDIA.Eye.LEFT':          Eye tracking data from left eye
    #                           9 dimensions (PosX, PosY, PosZ, Pitch, Yaw, Roll, PupilDiameter, Confidence,
    #                           TimestampET)
    #                           120 Hz, float32
    #                           Length 193546 samples
    # 'RightHand.PosRot':       Right hand movement from VR controller
    #                           6 dimensions (PosX, PosY, PosZ, Pitch, Yaw, Roll)
    #                           90 Hz, float32
    #                           Length 145191 samples
    # 'Events':                 Event markers
    #                           1 dimension
    #                           string
    #                           Length 63 samples
    # 'EDIA.Eye.RIGHT':         Eye tracking data from right eye
    #                           9 dimensions (PosX, PosY, PosZ, Pitch, Yaw, Roll, PupilDiameter, Confidence,
    #                           TimestampET)
    #                           120 Hz, float32
    #                           Length 193546 samples
    # 'EDIA.Eye.CENTER':        Eye tracking data from center eye
    #                           9 dimensions (PosX, PosY, PosZ, Pitch, Yaw, Roll, PupilDiameter, Confidence,
    #                           TimestampET)
    #                           120 Hz, float32
    #                           Length 193546 samples
    # 'RatingCR':               Continuous rating data from VR controller
    #                           4 dimensions (newValuesX: valence, newValuesY: arousal,
    #                           timeStepSize: Flubber pulse frequency, scale: Flubber amplitude)
    #                           90 Hz, float32
    #                           Length 80631 samples
    # 'LiveAmpSN-054206-0127':  ExG data from BrainVision LiveAmp
    #                           71 dimensions (64 EEG channels, 4 AUX channels (ECG, RESP, PPG, GSR), ACC_X, ACC_Y,
    #                           ACC_Z)
    #                           500 Hz, float32
    #                           Length 807278 samples
    # 'Rating.SR':              Summary rating data from VR controller
    #                           1 dimension with two values (1st: valence, 2nd: arousal)
    #                           string
    #                           Length 1 samples (one rating from experiment)
    # 'LeftHand.PosRot':        Left hand movement from VR controller
    #                           6 dimensions (PosX, PosY, PosZ, Pitch, Yaw, Roll)
    #                           90 Hz, float32
    #                           Length 145192 samples

    # labels for the motion parameters in BIDS format
    rating_bids_labels = {
        "newValuesX": "valence",
        "newValuesY": "arousal",
        "timeStepSize": "flubber_frequency",
        "scale": "flubber_amplitude",
    }
    motion_bids_labels = {
        "PosX": "x",
        "PosY": "y",
        "PosZ": "z",
        "Pitch": "x",
        "Yaw": "y",
        "Roll": "z",
    }
    eyetracking_bids_labels = {
        "PosX": "x_coordinate",
        "PosY": "y_coordinate",
        "PosZ": "z_coordinate",
        "Pitch": "pitch",
        "Yaw": "yaw",
        "Roll": "roll",
        "PupilDiameter": "pupil_size",
    }
    eyetracking_bids_numbers = {
        "EDIA.Eye.LEFT": ["left", "1"],
        "EDIA.Eye.RIGHT": ["right", "2"],
        "EDIA.Eye.CENTER": ["cyclopean", "3"],
    }
    physiological_modalities = ["eeg", "cardiac", "respiratory", "ppg", "gsr"]

    # Map each label to its category
    label_to_category = {
    'ECG':  'cardiac',
    'RESP': 'respiratory',
    'PPG':  'ppg',
    'GSR':  'gsr',
    }

    # Maps each category to its scalar MNE channel type
    category_to_type = {
        'cardiac':     'ecg',
        'respiratory': 'resp',
        'ppg':         'bio',
        'gsr':         'gsr',
    }


    # %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
    def get_start_acq_time(streams):
        """
        Get the start time of the acquisition, i.e., the first timestamp across all streams.

        Parameters
        ----------
        streams : list of dict
            A list of dictionaries, each representing a stream. Each dictionary is expected to contain
            a key named "info", which is another dictionary that should include a key named "name".
            The "name" key holds the name(s) of the stream. Each stream dictionary may also contain
            a key named "time_stamps", which is expected to be a list or array of timestamps for that stream.

        Returns
        -------
        tuple
            A tuple containing:
            - global_start (float): The minimum timestamp across all streams, representing the start time of the acquisition.
            - ref_stream (str): The name of the stream with the earliest timestamp. If no streams have timestamps, returns None.
        """
        stream_mins = {}
        for s in streams:
            name = s["info"]["name"][0] if isinstance(s["info"]["name"], (list, tuple)) else s["info"]["name"]
            ts = np.asarray(s.get("time_stamps", []), dtype=float)
            if ts.size > 0:
                stream_mins[name] = float(ts.min())

        if stream_mins:
            ref_stream = min(stream_mins, key=stream_mins.get)  # stream with earliest timestamp
            global_start = stream_mins[ref_stream]
        else:
            ref_stream = None
            global_start = None

        return global_start, ref_stream


    def save_gzip_tsv(dataframe, output_file, na_rep=None):
        with output_file.open("wb") as file_obj:
            with gzip.GzipFile(filename="", fileobj=file_obj, mode="wb", mtime=0) as gzip_file:
                dataframe.to_csv(gzip_file, sep="\t", index=False, header=False, na_rep=na_rep)
    
    
    def get_stream_indexes(streams, selected_streams):
        """
        Extract indexes of streams with specific names from a list of streams.

        Parameters
        ----------
        streams : list of dict
            A list of dictionaries, each representing a stream. Each dictionary is expected to contain
            a key named "info", which is another dictionary that should include a key named "name".
            The "name" key holds the name(s) of the stream.
        selected_streams : list of str
            A list of strings representing the names of the streams of interest. The function will
            search for these names within the "name" keys of the stream dictionaries in `streams`
            and return their indexes.

        Returns
        -------
        dict
            A dictionary mapping selected stream names to their indexes. The keys are the names of
            the streams (as found in the "name" key of each stream's "info"), and the values are the
            indexes of these streams in the original `streams` list.
        """
        stream_indexes = {}

        for index, stream in enumerate(streams):
            names = stream["info"]["name"]
            if any(name in selected_streams for name in names):
                stream_indexes[names[0]] = index

        return stream_indexes

    def plot_raw_data(data, timestamps, event_data, stream_name, sampling_rate, labels, units=None):
        """
        Plot the raw data for quick inspection.

        Parameters
        ----------
        data : numpy.ndarray
            The raw data to be plotted, expected to be a 2D array where rows correspond to samples
            over time and columns correspond to different dimensions or channels of the data.    
        timestamps : numpy.ndarray
            The timestamps for each sample in the data.
        event_data : pandas.DataFrame
            A DataFrame containing event markers and their corresponding timestamps.
        stream_name : str
            The name of the data stream. This name is used in the figure's title to identify the
            plotted data.
        sampling_rate : float
            The sampling rate of the data in Hertz (samples per second), used to scale the x-axis
            from samples to time.
        labels : dict
            A dictionary mapping the index of each dimension (or channel) to its label, used for
            subplot titles and y-axis labels.
        units : str, optional
            Units of the data, used for y-axis labels. If provided, the unit will be appended to the label for each dimension.

        Returns
        -------
        tuple
            A tuple containing the figure and axes objects created by Matplotlib. The figure object
            represents the entire figure, while the axes object(s) represent the individual subplots
            for each dimension of the data.
        """
        # Create a figure with subplots for each dimension
        fig, ax = plt.subplots(len(labels), 1, figsize=(20, len(labels) * 2), sharex=True)

        # Generate a sequence of evenly spaced values
        color_values = np.linspace(0, 1, len(labels))

        # Use a colormap to generate a list of colors
        colors = [cm.rainbow(x) for x in color_values]

        # if there is only one dimension, make ax a list to be able to iterate over it
        if len(labels) == 1:
            ax = [ax]

        # find the first 'start_spaceship' event and the last 'end_spaceship' event, which corresponds to the beginning and end of the video sequence
        start_spaceship_events = event_data.loc[event_data["trial_type"] == "start_spaceship", "onset"]
        end_spaceship_events = event_data.loc[event_data["trial_type"] == "end_spaceship", "onset"]
        first_start_spaceship_event = start_spaceship_events.iloc[0] if len(start_spaceship_events) > 0 else None
        last_end_spaceship_event = end_spaceship_events.iloc[-1] if len(end_spaceship_events) > 0 else None

        # For each dimension defined in labels, create one subplot
        for i, label in labels.items():
            # plot between the first 'start_spaceship' event and the last 'end_spaceship' event if they exist, otherwise plot the whole data
            if first_start_spaceship_event is not None and last_end_spaceship_event is not None:
                mask = (timestamps >= first_start_spaceship_event) & (timestamps <= last_end_spaceship_event)
                ax[i].plot(timestamps[mask], data[mask, i], color=colors[i])
            else:
                ax[i].plot(timestamps, data[:, i],  color=colors[i])
            ax[i].set_title(f"{label}")
            ax[i].set_ylabel(f"{label} [{units}]" if units else f"{label}")

        # Set the x-axis label for the last subplot
        ax[i].set_xlabel("Time (s)")
        ## Convert time in samples to minutes
        #ax[i].set_xticklabels([str(round(i / (60 * sampling_rate), 2)) for i in ax[i].get_xticks()])

        # Set the title for the whole figure
        fig.suptitle(f"{stream_name} for {subject_name}")

        # Adjust layout to prevent overlapping titles and labels
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])

        return fig, ax

    # %% Dataset description >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><<
    dataset_description = {
        "Name": "MindBrainBody AffectiveVR (MBB-AVR) Dataset",
        "BIDSVersion": "1.11.1",
        "DatasetType": "raw",
        "License": "CC BY 4.0",
        "Authors": [
            "Antonin Fourcade",
            "Anthony Ciston",
            "Lucy Roellecke",
            "Jeroen de Mooij",
            "Hector Leos",
            "Arno Villringer",
            "Sara Carletto",
            "Francesca Malandrone",
            "Michael Gaebler",
        ],
        "Keywords": [
            "affect",
            "affective states",
            "emotion",
            "feelings",
            "physiology",
            "brain",
            "psychophysiology",
            "dynamics",
            "virtual reality",
            "affective computing",
        ],
        "Acknowledgements": "We thank Lal Ersoy for helping with data collection and all participants for their contribution to the dataset.",
        "HowToAcknowledge": "Please cite the following paper when using the dataset: TBD",
        "Funding": [
            "German Federal Ministry of Education and Research (BMBF): grants 13GW0206, 13GW0488, 16SV9156",
            "Deutsche Forschungsgemeinschaft (DFG): grants 502864329 and 542559580",
            "Max Planck Society and the Fraunhofer-Gesellschaft (project NEUROHUM)",
            "Grant for Internationalization of the Department of Clinical and Biological Sciences, University of Turin, Italy: CARS_GFI_22_01_F and CARS_RILO_22_03_F",
        ],
        "EthicsApprovals": ["Humboldt-Universitaet zu Berlin (2023-21)"],
        "DatasetDescription": {
            "Summary": ["The MindBrainBody AffectiveVR (MBB-AVR) dataset contains physiological and behavioral data collected from participants while they were exposed to affective stimuli in a virtual reality environment. The dataset includes EEG, ECG, respiration, PPG, GSR, eye tracking (and pupilometry), head movement, and continuous ratings of valence and arousal. The data is organized in BIDS format and is intended for use in affective neuroscience research."],
            "Methods": {
                "Participants": 
                    ["47 participants (24 female, 22 male, 1 non-binary; age M = 27.11, SD = 5.37, range 19 - 39 years). Inclusion criteria: normal or corrected-to-normal vision; No consumption of caffeine or nicotine within 3 hours prior to the experiment. Exclusion criteria: past or present diagnosis of a psychiatric or neurological disorder; any substance abuse or dependence disorder in the 6 months; extreme fear of spiders, blood, snakes, or dead corpses;"],         
                "ExperimentalParadigm":
                    ["1. Pre-experiment survey: Demographic information (age, gender, education), experience with VR/computers, simulator sickness, Multidimensional Assessment of Interoceptive Awareness (MAIA) and Toronto Alexithymia Scale (TAS). 2. Resting state: 2.5 minutes with eyes open, 2.5 minutes with eyes closed. 3. Training block: 1 short training video to familiarize participants with the VR environment and the rating procedure. 4. Main experiment: Sequence of stereoscopic videos, with continuous ratings of valence and arousal. 5. Summary rating. 6. resting state: 2.5 minutes with eyes open, 2.5 minutes with eyes closed. 7. Post-experiment survey: Simulator sickness, feedback on the experiment."],
            "Stimuli": {
                video_names["video1"]: f"inside of a spaceship (neutral/baseline; custom-created); {video_links[video_names['video1']]}",
                video_names["video2"]: f"two aliens meeting a rabbit on an iced lake; {video_links[video_names['video2']]}",
                video_names["video4"]: f"two aliens in their spaceship where they hit asteroids but luckily survived; {video_links[video_names['video4']]}",
                video_names["video6"]: f"horror walk through an underground bunker where strange biological experiments happened (custom-created); {video_links[video_names['video6']]}",
                "VideoOrder": [video_names['video1'], video_names['video2'], video_names['video3'], video_names['video4'], video_names['video5'], video_names['video6'], video_names['video7']]
                },
            },
        },
        "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
        "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
        "InstitutionalDepartmentName": "Department of Neurology",
    }
    # Save dataset description as a JSON file in the data_dir directory
    with open(data_dir / "dataset_description.json", "w") as f:
        json.dump(dataset_description, f, indent=4)

    #%% Participant file >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><<
    # dictionaries for survey data
    demographic_code = {'age': 'A103s', 'gender': 'A104', 'education': 'A105'}
    gender_code = {1: 'female', 2: 'male', 3: 'non_binary', 4: 'other', -9: 'no_response'}
    education_code = {1: 'elementary', 2: 'middle_school', 3: 'high_school', 4: 'bachelor', 5: 'master', 6: 'doctorate', -9: 'no_response'}
    # open the pre-experiment survey file and extract the demographic information for each participant, and save it in a participants.tsv file in the data_dir directory
    pre_survey = pd.read_csv(pre_survey_file, sep='\t', header=0, encoding='utf-16')

    # get demographics data
    # disregard first row (sub-header)
    sub_list = pre_survey[subject_code['sub-id']][1:].values # get subject IDs
    age_data = pre_survey[demographic_code['age']][1:].values # get age data
    gender_data = pre_survey[demographic_code['gender']][1:].astype(int).replace(gender_code).values # get gender data
    education_data = pre_survey[demographic_code['education']][1:].astype(int).replace(education_code).values # get education data
    # create a participants dataframe containing the demographic information for each participant
    participants_df = pd.DataFrame({'participant_id': sub_list, 'age': age_data, 'gender': gender_data, 'education': education_data})
    # Save participants.tsv file in the data_dir directory
    participants_df.to_csv(data_dir / "participants.tsv", sep="\t", na_rep=raw_na_coding, index=False)

    # create a participants.json file containing the metadata for the participants.tsv file, and save it in the data_dir directory
    participants_json = {
        "participant_id": {
            "Description": "Unique identifier for each participant"
        },
        "age": {
            "Description": "Age of the participant",
            "Units": "year",
        },
        "gender": {
            "Description": "Gender of the participant",
            "Levels": ["female", "male", "non_binary", "other", "no_response"],
        },
        "education": {
            "Description": "Level of education of the participant",
            "Levels": ["elementary", "middle_school", "high_school", "bachelor", "master", "doctorate", "no_response"],
        },
        "summary_rating_valence": { # to be added later after processing the xdf files
            "Description": "Summary rating of valence for the participant",
            "Range": [-1, 1]
        },
        "summary_rating_arousal": { # to be added later after processing the xdf files
            "Description": "Summary rating of arousal for the participant",
            "Range": [-1, 1]
        },
        "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
        "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
        "InstitutionalDepartmentName": "Department of Neurology",
    }
    # Save participants.json file in the data_dir directory
    with open(data_dir / "participants.json", "w") as f:
        json.dump(participants_json, f, indent=4)
    
    #%% Phenotype - pre-experiment survey data >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><<
    # set questionnaires parameters
    nb_q = {'vr_exp': 2, 'maia': 37, 'ssq': 6, 'tas': 20} # nb of questions for each questionnaire
    questionnaires = ['vr_exp']*nb_q['vr_exp'] + ['maia']*nb_q['maia'] + ['ssq']*nb_q['ssq'] + ['tas']*nb_q['tas'] # list of questionnaires responses types
    idx_q = list(range(1, nb_q['vr_exp']+1)) + list(range(1, nb_q['maia']+1)) + list(range(1, nb_q['ssq']+1)) + list(range(1, nb_q['tas']+1)) # list of idx for each question in questionnaires  
    # open the pre-experiment survey
    pre_survey = pd.read_csv(pre_survey_file, sep='\t', header=0, encoding='utf-16')
    # a bit of cleaning - keep only relevant data
    pre_survey = pre_survey.drop(pre_survey.columns[:8], axis=1) # remove first 8 columns
    pre_survey = pre_survey.drop(pre_survey.columns[-15:], axis=1) # remove last 15 columns
    # get subject IDs
    sub_list = pre_survey[subject_code['sub-id']][1:].values 

    # Initialize variables for dataframe creation
    sub = []
    q_type = []
    q_index = []
    q_response = []

    # Loop over participants
    for sj, sj_id in enumerate(sub_list):
        # select questionnaires data for sj (drop demographics columns)
        pre_survey_sj = pre_survey[pre_survey[subject_code['sub-id']] == sj_id].drop(pre_survey.columns[:5], axis=1)
        responses_sj = pre_survey_sj.values[0].astype('int')  # get first row of sj data (responses)
        # check nb of responses
        if len(responses_sj) != len(questionnaires):
            print("Warning: nb of responses for SJ " + str(sj_id) + " is " + str(len(responses_sj)) + " instead of " + str(len(questionnaires)))

        # Loop over responses to create dataframe
        for i_r, resp in enumerate(responses_sj):
            sub = np.append(sub, sj_id)
            q_type = np.append(q_type, questionnaires[i_r])
            q_index = np.append(q_index, idx_q[i_r])
            q_response = np.append(q_response, resp)

    # create pre_survey dataframe with Questionnaire data
    pre_survey_df = pd.DataFrame({'participant_id': sub, 'questionnaire': q_type, 'index_in_q': q_index, 'response': q_response})
    pre_survey_df.sort_values(by=['participant_id', 'questionnaire', 'index_in_q'], inplace=True) # sort by sub

    # translate all responses to MAIA questionnaire from 1-6 to 0-5
    maia = pre_survey_df[(pre_survey_df['questionnaire'] == 'maia')]
    maia.loc[:, 'response'] = maia.loc[:, 'response'] - 1
    pre_survey_df.loc[pre_survey_df['questionnaire'] == 'maia', 'response'] = maia.loc[:, 'response']

    # translate all responses to Simulation Sickness Questionnaire (SSQ) from 1-7 to 0-6
    ssq = pre_survey_df[(pre_survey_df['questionnaire'] == 'ssq')]
    ssq.loc[:, 'response'] = ssq.loc[:, 'response'] - 1
    pre_survey_df.loc[pre_survey_df['questionnaire'] == 'ssq', 'response'] = ssq.loc[:, 'response']

    # save dataframe
    pre_survey_df.to_csv(data_dir / phenotype_name / "pre_survey.tsv", na_rep=raw_na_coding, sep='\t', index=False)

    # create pre_survey.json
    pre_survey_json = {
        "participant_id": {
            "Description": "unique identifier for the participant",
        },
        "questionnaire": {
            "Description": "name of the questionnaire",
            "Levels": {
                "vr_exp": "Experience with Virtual Reality and Computers",  
                "maia": "Multidimensional Assessment of Interoceptive Awareness",
                "ssq": "Simulator Sickness Questionnaire",
                "tas": "Toronto Alexithymia Scale",
            }
        },
        "index_in_q": {
            "Description": "index of the question in the questionnaire",
        },
        "response": {
            "Description": "response to the question",
        },
        "response_range": {
            "Description": "range of responses for each questionnaire",
            "Levels": {
                "vr_exp": [1, 4],  # VR Experience Questionnaire
                "maia": [0, 5],  # MAIA Questionnaire (0-5)
                "ssq": [0, 6],  # SSQ Questionnaire (0-6)
                "tas": [1, 5]  # TAS Questionnaire
            }
        },
        "response_description": {
            "Description": "description of the response options for each questionnaire",
            "Levels": {
                "vr_exp": {
                    1: "None/Not at all",
                    2: "1-3 hours/I'm a beginner",
                    3: "6-7 hours/I get by",
                    4: "More than 15 hours/I'm an expert",
                },
                "maia": {
                    0: "Never",
                    1: "",
                    2: "",
                    3: "",
                    4: "",
                    5: "Always",
                },
                "ssq": {
                    0: "None",
                    1: "",
                    2: "",
                    3: "",
                    4: "",
                    5: "",
                    6: "Severe",
                },
                "tas": {
                    1: "I don't agree at all",
                    2: "I strongly disagree",
                    3: "I neither agree nor disagree",
                    4: "I partially agree",
                    5: "I completely agree",
                }
            }
        },
        "questions": {
            "Description": "questions for each questionnaire",
            "vr_exp": {
                1: "Previous experience with VR",
                2: "Level of expertise with computer and/or VR",
            },
            "maia": {
                1: "When I am tense I notice where the tension is located in my body",
                2: "I notice when I am uncomfortable in my body",
                3: "I notice where in my body I am comfortable",
                4: "I notice changes in my breathing, such as whether it slows down or speeds up",
                5: "I ignore physical tension or discomfort until they become more severe",
                6: "I distract myself from sensations of discomfort",
                7: "When I feel pain or discomfort, I try to power through it",
                8: "I try to ignore pain",
                9: "I push feelings of discomfort away by focusing on something",
                10: "When I feel unpleasant body sensations, I occupy myself with something else so I dont have to feel them",
                11: "When I feel physical pain, I become upset",
                12: "I start to worry that something is wrong if I feel any discomfort",
                13: "I can notice an unpleasant body sensation without worrying about it",
                14: "I can stay calm and not worry when I have feelings of discomfort or pain",
                15: "When I am in discomfort or pain I cant get it out of my mind",
                16: "I can pay attention to my breath without being distracted by things happening around me",
                17: "I can maintain awareness of my inner bodily sensations even when there is a lot going on around me",
                18: "When I am in conversation with someone, I can pay attention to my posture",
                19: "I can return awareness to my body if I am distracted",
                20: "I can refocus my attention from thinking to sensing my body",
                21: "I can maintain awareness of my whole body even when a part of me is in pain or discomfort",
                22: "I am able to consciously focus on my body as a whole",
                23: "I notice how my body changes when I am angry",
                24: "When something is wrong in my life I can feel it in my body",
                25: "I notice that my body feels different after a peaceful experience",
                26: "I notice that my breathing becomes free and easy when I feel comfortable",
                27: "I notice how my body changes when I feel happy / joyful",
                28: "When I feel overwhelmed I can find a calm place inside",
                29: "When I bring awareness to my body I feel a sense of calm",
                30: "I can use my breath to reduce tension",
                31: "When I am caught up in thoughts, I can calm my mind by focusing on my body/breathing",
                32: "I listen for information from my body about my emotional state",
                33: "When I am upset, I take time to explore how my body feels",
                34: "I listen to my body to inform me about what to do",
                35: "I am at home in my body",
                36: "I feel my body is a safe place",
                37: "I trust my body sensations",
            },
            "ssq": {
                1: "General discomfort",
                2: "Nausea",
                3: "Dizziness",
                4: "Headache",
                5: "Blurred vision",
                6: "Difficulty concentrating",
            },
            "tas": {
                1: "I am often confused about what emotion I am feeling",
                2: "It is difficult for me to find the right words for my feelings",
                3: "I have physical sensations that even doctors dont understand",
                4: "I am able to describe my feelings easily",
                5: "I prefer to analyze problems rather than just describe them",
                6: "When I am upset, I dont know if I am sad, frightened, or angry",
                7: " I am often puzzled by sensations in my body",
                8: "I prefer to just let things happen rather than to understand why they turned out that way",
                9: "I have feelings that I cant quite identify",
                10: "Being in touch with emotions is essential",
                11: "I find it hard to describe how I feel about people",
                12: "People tell me to describe my feelings more",
                13: "I dont know whats going on inside me",
                14: "I often dont know why I am angry",
                15: "I prefer talking to people about their daily activities rather than their feelings",
                16: "I prefer to watch light entertainment shows rather than psychological dramas",
                17: "It is difficult for me to reveal my innermost feelings, even to close friends",
                18: "I can feel close to someone, even in moments of silence",
                19: "I find examination of my feelings useful in solving personal problems",
                20: "Looking for hidden meanings in movies or plays distracts from my enjoyment",

            },
        },
        "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
        "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
        "InstitutionalDepartmentName": "Department of Neurology",
    }

    # save pre_survey.json
    filename_json = data_dir / phenotype_name / "pre_survey.json"
    with open(filename_json, 'w') as f:
        json.dump(pre_survey_json, f, indent=4)
    
    
    #%% Phenotype - Post-experiment survey data >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><<
    # set questionnaires parameters
    nb_q = {'distraction': 1, 'subject_exp': 3, 'kunin_satisfaction': 1, 'sus': 7, 'ssq': 6, 'feedback': 1, 'strategy': 1, 'flubber_oscil_sync_heart': 1} # nb of questions for each questionnaire
    questionnaires = ['distraction']*nb_q['distraction'] + ['subject_exp']*nb_q['subject_exp'] + ['kunin_satisfaction']*nb_q['kunin_satisfaction'] + ['sus']*nb_q['sus'] + ['ssq']*nb_q['ssq'] + ['feedback']*nb_q['feedback'] + ['strategy']*nb_q['strategy'] + ['flubber_oscil_sync_heart']*nb_q['flubber_oscil_sync_heart'] # list of questionnaires responses types
    idx_q = list(range(1, nb_q['distraction']+1)) + list(range(1, nb_q['subject_exp']+1)) + list(range(1, nb_q['kunin_satisfaction']+1)) + list(range(1, nb_q['sus']+1)) + list(range(1, nb_q['ssq']+1)) + list(range(1, nb_q['feedback']+1)) + list(range(1, nb_q['strategy']+1)) + list(range(1, nb_q['flubber_oscil_sync_heart']+1)) # list of idx for each question in questionnaires

    post_survey = pd.read_csv(post_survey_file, sep='\t', header=0, encoding='utf-16')
    # a bit of cleaning - keep only relevant data
    post_survey = post_survey.drop(post_survey.columns[:7], axis=1) # remove first 7 columns
    post_survey = post_survey.drop(post_survey.columns[-15:], axis=1) # remove last 15 columns
    post_survey = post_survey.drop(columns=['G101','G102']) # remove columns: if response to feedback and strategy

    # get subject IDs
    sub_list = post_survey[subject_code['sub-id']][1:].values
    # Initialize variables for dataframe creation
    sub = []
    q_type = []
    q_index = []
    q_response = []
    # Loop over participants
    for sj, sj_id in enumerate(sub_list):
        # select questionnaires data for sj (drop subject column)
        post_survey_sj = post_survey[post_survey[subject_code['sub-id']] == sj_id].drop(pre_survey.columns[:1], axis=1)
        responses_sj = post_survey_sj.values[0]  # get first row of sj data (responses)
        # check nb of responses
        if len(responses_sj) != len(questionnaires):
            print("Warning: nb of responses for SJ " + str(sj_id) + " is " + str(len(responses_sj)) + " instead of " + str(len(questionnaires)))

        # Loop over responses to create dataframe
        for i_r, resp in enumerate(responses_sj):
            sub = np.append(sub, sj_id)
            q_type = np.append(q_type, questionnaires[i_r])
            q_index = np.append(q_index, idx_q[i_r])
            if pd.isna(resp):
                resp = -98  # set NA values to -98 for now, we can convert them back to NA later
            q_response = np.append(q_response, resp)

    # create post_survey dataframe with Questionnaire data
    post_survey_df = pd.DataFrame({'participant_id': sub, 'questionnaire': q_type, 'index_in_q': q_index, 'response': q_response})
    post_survey_df.sort_values(by=['participant_id', 'questionnaire', 'index_in_q'], inplace=True) # sort by sub
    post_survey_df.reset_index(drop=True, inplace=True) # reset index

    # translate all responses to Simulation Sickness Questionnaire (SSQ) from 1-7 to 0-6
    ssq = post_survey_df[(post_survey_df['questionnaire'] == 'ssq')]
    ssq.loc[:, 'response'] = ssq.loc[:, 'response'].apply(lambda x: str(int(x) - 1))  # subtract 1
    post_survey_df.loc[post_survey_df['questionnaire'] == 'ssq', 'response'] = ssq.loc[:, 'response']

    # translate all responses to SUS questionnaire from 1-7 to 0-6
    sus = post_survey_df[(post_survey_df['questionnaire'] == 'sus')]
    sus.loc[:, 'response'] = sus.loc[:, 'response'].apply(lambda x: str(int(x) - 1))  # subtract 1
    post_survey_df.loc[post_survey_df['questionnaire'] == 'sus', 'response'] = sus.loc[:, 'response']

    # translate all responses to distraction questionnaire from 1-7 to 0-6
    distraction = post_survey_df[(post_survey_df['questionnaire'] == 'distraction')]
    distraction.loc[:, 'response'] = distraction.loc[:, 'response'].apply(lambda x: str(int(x) - 1))  # subtract 1
    post_survey_df.loc[post_survey_df['questionnaire'] == 'distraction', 'response'] = distraction.loc[:, 'response']

    # translate all responses to subject experience questionnaire from 1-7 to 0-6
    subject_exp = post_survey_df[(post_survey_df['questionnaire'] == 'subject_exp')]
    subject_exp.loc[:, 'response'] = subject_exp.loc[:, 'response'].apply(lambda x: str(int(x) - 1))  # subtract 1
    post_survey_df.loc[post_survey_df['questionnaire'] == 'subject_exp', 'response'] = subject_exp.loc[:, 'response']

    # remap '-98' and '-99' values to np.nan for all questionnaires
    post_survey_df.loc[post_survey_df['response'] == '-98', 'response'] = np.nan
    post_survey_df.loc[post_survey_df['response'] == '-99', 'response'] = np.nan

    # save dataframe
    post_survey_df.to_csv(data_dir / phenotype_name / "post_survey.tsv", na_rep=raw_na_coding, sep='\t', index=False)
    # create post_survey.json
    post_survey_json = {
        "participant_id": {
            "Description": "unique identifier for the participant",
        },
        "questionnaire": {
            "Description": "name of the questionnaire",
            "Levels": {
                "distraction": "Distraction of the AffectTracker and Flubber feedback",  
                "subject_exp": "Subject experience with the AffectTracker and Flubber feedback",
                "kunin_satisfaction": "Satisfaction (Kunin Scale) with the AffectTracker and Flubber feedback",
                "sus": "System Usability Scale",
                "ssq": "Simulator Sickness Questionnaire",
                "feedback": "Open-ended feedback on the experiment",
                "strategy": "Open-ended question on the strategy used to provide continuous ratings of valence and arousal",
                "flubber_oscil_sync_heart": "Question on whether the participant synchronized their affective ratings (flubber oscillation) with their heart beats",
            }
        },
        "index_in_q": {
            "Description": "index of the question in the questionnaire",
        },
        "response": {
            "Description": "response to the question",
        },
        "response_range": {
            "Description": "range of responses for each questionnaire",
            "Levels": {
                "distraction": [0, 6],  # Distraction of the AffectTracker and Flubber feedback
                "subject_exp": [0, 6],  # Subject experience with the AffectTracker and Flubber feedback
                "kunin_satisfaction": [1, 7],  # Satisfaction (Kunin Scale) with the AffectTracker and Flubber feedback
                "sus": [0, 6],  # System Usability Scale
                "ssq": [0, 6],  # SSQ Questionnaire (0-6)
                "feedback": "Open-ended question, no predefined response range",
                "strategy": "Open-ended question, no predefined response range",
                "flubber_oscil_sync_heart": [1, 3],  # Question on whether the participant synchronized their affective ratings (flubber oscillation) with their heart beats
            }
        },
        "response_description": {
            "Description": "description of the response options for each questionnaire",
            "Levels": {
                "distraction": {
                    0: "Strongly disagree",
                    1: "Disagree",
                    2: "Somewhat disagree",
                    3: "Neither agree nor disagree",
                    4: "Somewhat agree",
                    5: "Agree",
                    6: "Strongly agree",
                },
                "subject_exp": {
                    0: "Not at all",
                    1: "",
                    2: "",
                    3: "",
                    4: "",
                    5: "",
                    6: "Completely",
                },
                "kunin_satisfaction": {
                    1: ":(((",
                    2: ":((",
                    3: ":(",
                    4: ":|",
                    5: ":)",
                    6: ":))",
                    7: ":)))",
                },
                "sus": {
                    0: "Strongly disagree",
                    1: "Disagree",
                    2: "Somewhat disagree",
                    3: "Neither agree nor disagree",
                    4: "Somewhat agree",
                    5: "Agree",
                    6: "Strongly agree",
                },
                "ssq": {
                    0: "None",
                    1: "",
                    2: "",
                    3: "",
                    4: "",
                    5: "",
                    6: "Severe",
                },
                "feedback": "Open-ended question, no predefined response options",
                "strategy": "Open-ended question, no predefined response options",
                "flubber_oscil_sync_heart": {
                    1: "yes",
                    2: "no",
                    3: "dont know",
                }
            }
        },
        "questions": {
            "Description": "questions for each questionnaire",
            "distraction": {
                1: "The feedback was distracting and/or disturbing",
            },
            "subject_exp": {
                1: "How much the rating method was representative of your inner emotions?",
                2: "How strongly did you experience these videos/situations?",
                3: "How much were you aware of the outside world?",
            },
            "kunin_satisfaction": {
                1: "Overall, how satisfied were you with the AffectTracker and Flubber feedback?",
            },
            "sus": {
                    1: "I found the rating method unnecessarily complex",
                    2: "I thought the rating method was easy to use",
                    3: "I think that I would need the support of a technical person to be able to use this rating method",
                    4: "I would imagine that most people would learn to use this rating method very quickly",
                    5: "I found the rating method very cumbersome to use",
                    6: "I felt very confident using the rating method",
                },
            "ssq": {
                1: "General discomfort",
                2: "Nausea",
                3: "Dizziness",
                4: "Headache",
                5: "Blurred vision",
                6: "Difficulty concentrating",
                7: "I needed to learn a lot of things before I could get going with this rating method",
            },
            "feedback": {
                1: "Please provide any feedback you have on the experiment, the AffectTracker, and the Flubber feedback.",
            },
            "strategy": {
                1: "Please describe the strategy you used to provide continuous ratings of valence and arousal during the video sequence.",
            },
            "flubber_oscil_sync_heart": {
                1: "Did you synchronize the Flubber oscillations to your heart beats?",
            },
        },
        "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
        "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
        "InstitutionalDepartmentName": "Department of Neurology",
    }

    with open(data_dir / phenotype_name / "post_survey.json", "w") as f:
        json.dump(post_survey_json, f, indent=4)
    
    print("Dataset description, participants file, and phenotype files created successfully.")

    

    #%% Raw data (source: xdf files)  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><<
    participants_file = data_dir / "participants.tsv"
    participants_df = pd.read_csv(participants_file, sep="\t")

    # Iterate through each participant
    for index_subject, subject_name in enumerate(subjects):
    
        # File name of the subject's xdf file to load
        file_name = f"{subject_name}_ses-S001_task-{task}_run-001_eeg.xdf"

        print(f"Processing data for {subject_name} ({index_subject + 1} / {len(subjects)}) ...")

        # Merge information into complete datapath
        sourcedata_dir = Path(data_dir) / sourcedata_name / subject_name / "ses-S001" / "eeg" / file_name

        # STEP 1: LOAD XDF FILE & CHECK STREAMS
        # Load XDF file
        streams, header = pyxdf.load_xdf(sourcedata_dir)

        # Print available streams in the XDF file
        print(f"Available streams in the XDF file of subject {subject_name}:")
        for stream in streams:
            print(stream["info"]["name"])

        # Keep per-subject copies so one missing stream does not affect later participants.
        available_streams = [stream["info"]["name"][0] for stream in streams]
        subject_selected_streams = [stream for stream in selected_streams if stream in available_streams]
        if len(subject_selected_streams) != len(selected_streams):
            print(f"Not all streams are available in the XDF file of subject {subject_name}.")
            print(f"Missing streams: {set(selected_streams) - set(available_streams)}")
        # get the unique datatype corresponding to the available streams, ignoring 'events'
        subject_datatype_names = list({stream_modality_mapping[stream] for stream in subject_selected_streams})

        # Set the raw_data directory
        rawdata_dir = data_dir / subject_name
        # Create the subject folder if it does not exist
        rawdata_dir.mkdir(parents=True, exist_ok=True)
        for datatype_name in subject_datatype_names:
            if datatype_name not in ["eyetrack", "events"]:  # eyetrack and events data will be saved in beh folder
                datatype_folder = rawdata_dir / datatype_name
            else:
                datatype_folder = rawdata_dir / "beh"
            # Create the datatype folder if it does not exist
            datatype_folder.mkdir(parents=True, exist_ok=True)
        # Create results directories if they do not exist
        subject_results_dir = results_dir / subject_name
        # Create the subject folder if it does not exist
        subject_results_dir.mkdir(parents=True, exist_ok=True)
        # Create the datatype folders if they do not exist
        for datatype_name in subject_datatype_names:
            if datatype_name not in ["eyetrack", "events"]:  # eyetrack and events data will be saved in beh folder
                datatype_folder_results = subject_results_dir / datatype_name
            else:
                datatype_folder_results = subject_results_dir / "beh"
            datatype_folder_results.mkdir(parents=True, exist_ok=True)

        # Extract indexes corresponding to certain streams
        indexes_info = get_stream_indexes(streams, subject_selected_streams)

        # initialize eye tracking dataframes dictionary
        eyetrack_data_dataframes = {
            stream: None for stream in subject_selected_streams if stream_modality_mapping[stream] == "eyetrack"
        }

        # Get the start time of the acquisition, i.e, the minimum timestamp across all streams, and convert it to seconds
        start_acq_time, ref_stream = get_start_acq_time(streams)
        # print the reference stream for the subject and check if it is the expected one
        print(f"The reference stream for subject {subject_name} is {ref_stream}.")

        # Get the summary rating in the Rating.SR stream, if it exists, and save it in the participants.tsv file
        if "Rating.SR" in available_streams:
            index_info = get_stream_indexes(streams, ["Rating.SR"])
            rating_sr_data = streams[index_info["Rating.SR"]]["time_series"]
            # split the rating_sr_data into two separate numbers for valence and arousal
            sr_valence = rating_sr_data[0][0].split(",")[0]
            sr_arousal = rating_sr_data[0][0].split(",")[1]
            # create two new columns in the participants_df dataframe for the summary rating valence and arousal, and fill them with the values from the rating_sr_data
            participants_df.loc[participants_df["participant_id"] == subject_name, "summary_rating_valence"] = sr_valence
            participants_df.loc[participants_df["participant_id"] == subject_name, "summary_rating_arousal"] = sr_arousal
            print(f"Summary rating for subject {subject_name}: valence = {sr_valence}, arousal = {sr_arousal}")
            
        # STEP 2: PLOT RAW DATA FOR QUICK INSPECTION
        for stream in subject_selected_streams:
            # Extract the stream data
            stream_data = streams[indexes_info[stream]]

            # STEP 2a: --------- EVENT MARKERS -----------
            if stream_modality_mapping[stream] == "events":
                # Extract the event markers
                event_markers = stream_data["time_series"]
                # Extract the event timestamps
                event_timestamps = stream_data["time_stamps"]

                # remove empty event markers and corresponding timestamps
                non_empty_markers_indices = [i for i, marker in enumerate(event_markers) if marker[0] != ""]
                event_markers = [event_markers[i] for i in non_empty_markers_indices]
                event_timestamps = np.array([event_timestamps[i] for i in non_empty_markers_indices])

                # Correct the LSL event marker time stamps for the known LSL-BrainAmp latency
                if lsloffset_corr:
                    event_timestamps_corrected = event_timestamps + lsloffset

                # Convert timestamps to timedelta since the start of acquisition
                event_timestamps_corrected = event_timestamps_corrected - start_acq_time
                ## Convert timestamps to hh:mm:ss[.000000] format
                #event_timestamps_corrected = pd.to_datetime(event_timestamps_corrected, unit="s").time

                # Combine event markers and timestamps into a dataframe in BIDS format
                event_data = pd.DataFrame(
                    data={
                        "onset": event_timestamps_corrected,
                        "duration": "n/a",
                        "trial_type": (marker[0] for marker in event_markers),
                    }
                )

                # Replace the event markers with the event names defined in event_names, but check first is data["trial_type"] is the same length as event_names, otherwise print a warning and keep the original event markers
                if len(event_data["trial_type"]) == len(event_names):
                    event_data["trial_type"] = event_names
                else:
                    print(f"Warning: The number of event markers for subject {subject_name} does not match the number of event names.")
                    break

                # Plot the event markers and timestamps as a vertical lines
                figure, axis = plt.subplots(1, 1, figsize=(20, 2))
                # create a random set of colors for each event type and make into a dictionary
                colors = cm.rainbow(np.linspace(0, 1, len(event_data["trial_type"].unique())))
                colors = dict(zip(event_data["trial_type"].unique(), colors, strict=True))
                # for each event in event_data, plot a vertical line at the onset time
                for event in event_data.index:
                    axis.vlines(
                        event_data["onset"][event], ymin=0, ymax=1, color=colors[event_data["trial_type"][event]]
                    )
                plt.title("Event Markers")
                axis.set_yticks([])
                axis.set_xlabel("Time Stamp")

                results_behav_dir = Path(results_dir) / subject_name / "beh"

                # Save the plot as a .png file
                event_plot_name = f"{subject_name}_task-{task}_events.png"
                event_plot_file = results_behav_dir / event_plot_name
                plt.savefig(event_plot_file)

                if show_plots:
                    plt.show()

            # STEP 2b: --------- RATING DATA -----------
            elif stream_modality_mapping[stream] == "beh":
                # Extract the rating data
                rating_data = stream_data["time_series"]

                # Replace the rating_na_coding with np.nan
                rating_data[rating_data == rating_na_coding] = np.nan

                # Extract the timestamps
                rating_timestamps = stream_data["time_stamps"]

                # Convert timestamps to timedelta since the start of acquisition
                rating_timestamps = rating_timestamps - start_acq_time
                ## Convert timestamps to hh:mm:ss[.000000] format
                #rating_timestamps = pd.to_datetime(rating_timestamps, unit="s").time

                # Combine rating data and timestamps into a dataframe in BIDS format
                rating_data_dataframe = pd.DataFrame(data=rating_data, columns=rating_bids_labels.values())
                # Make the timestamps column the first column
                rating_data_dataframe.insert(0, "timestamp", rating_timestamps)

                # Make sure the valence and arousal data are within the expected ranges (excluding NA values), and if not, print a warning
                if not rating_data_dataframe["valence"].dropna().between(valence_range[0], valence_range[1]).all():
                    print(f"Warning: Valence data for subject {subject_name} contains values outside the expected range of {valence_range}. Please check the data.")
                if not rating_data_dataframe["arousal"].dropna().between(arousal_range[0], arousal_range[1]).all():
                    print(f"Warning: Arousal data for subject {subject_name} contains values outside the expected range of {arousal_range}. Please check the data.")
                
                # Retrieve lost data for arousal
                if fix_arousal:
                    # we have a lot of lost data for arousal (Unity LSL plugin), but flubber_frequency is 1-1 mapping with arousal
                    # we know the flubber_frequency and arousal ranges, so we can use a simple linear transformation to impute the arousal data based on the flubber_frequency data:
                    # get the lost data: indices where arousal is NA but valence is not NA
                    lost_data_arousal_indices = rating_data_dataframe.index[rating_data_dataframe["arousal"].isna() & ~rating_data_dataframe["valence"].isna()]
                    # impute the arousal data based on the flubber_frequency data for these indices
                    rating_data_dataframe.loc[lost_data_arousal_indices, "arousal"] = (rating_data_dataframe.loc[lost_data_arousal_indices, "flubber_frequency"] - flubber_frequency_range[0]) * (arousal_range[1] - arousal_range[0]) / (flubber_frequency_range[1] - flubber_frequency_range[0]) + arousal_range[0]

                    # Recreate the rating_data variables after imputation for plotting
                    rating_data = rating_data_dataframe[rating_bids_labels.values()].to_numpy()

                # Plot the rating data
                fig, ax = plot_raw_data(rating_data, rating_timestamps, event_data, stream, stream_sampling_rate[stream], stream_dimensions[stream])

                results_behav_dir = Path(results_dir) / subject_name / "beh"

                # Save the plot as a .png file
                rating_plot_name = f"{subject_name}_task-{task}_beh.png"
                rating_plot_file = results_behav_dir / rating_plot_name
                fig.savefig(rating_plot_file)

                if show_plots:
                    fig.show()
                
            # STEP 2c: --------- PHYSIOLOGICAL DATA (EEG, ECG, RESPIRATION, PPG) -----------
            elif stream_modality_mapping[stream] == "eeg":

                # retrieve the channel information from the stream data
                channels = stream_data['info']['desc'][0]['channels'][0]['channel']

                channel_names   = defaultdict(list)
                channel_types   = {}
                channel_indices = defaultdict(list)
                channel_units   = {}

                eeg_types = []

                for idx, ch in enumerate(channels):
                    label  = ch['label'][0]
                    ch_type = ch['type'][0]
                    ch_unit = ch['unit'][0]

                    if ch_type == 'EEG':
                        channel_names['eeg'].append(label)
                        channel_indices['eeg'].append(idx)
                        channel_units[label] = ch_unit
                        eeg_types.append('eog' if 'EOG' in label.upper() else 'eeg')
                    elif label in label_to_category:
                        category = label_to_category[label]
                        channel_names[category].append(label)
                        channel_indices[category].append(idx)
                        channel_units[label] = ch_unit

                channel_names = dict(channel_names)
                # create channel units dictionary for each modality, assuming that all channels within a modality have the same unit
                channel_units_modality = {modality: channel_units[channel_names[modality][0]] for modality in physiological_modalities if modality in channel_names}

                channel_types['eeg'] = eeg_types
                for category in ['cardiac', 'respiratory', 'ppg', 'gsr']:
                    if category in channel_names:
                        channel_types[category] = category_to_type[category]

                # Convert EEG indices list to a range if contiguous (cleaner output)
                eeg_idx = channel_indices['eeg']
                channel_indices['eeg'] = range(eeg_idx[0], eeg_idx[-1] + 1) if eeg_idx == list(range(eeg_idx[0], eeg_idx[-1] + 1)) else eeg_idx
                channel_indices = dict(channel_indices)

                # Loop over physiological modalities
                for modality in physiological_modalities:
                    # Get channel names for the current modality
                    channels_modality = channel_names[modality]

                    # Get channel indices for the current modality
                    channel_indices_modality = channel_indices[modality]

                    # Extract the time series data for the current modality
                    data = stream_data["time_series"][:, channel_indices_modality]

                    # check the unit of the data and convert to volts if necessary (MNE expects EEG data in volts, NOT REALLY TRUE)
                    if channel_units_modality[modality] in ['microvolts']:
                        data = data * 1e-6  # Convert from microvolts to volts
                        channel_units_modality[modality] = 'V'  # Update the unit to volts

                    # Extract the timestamps
                    timestamps = stream_data["time_stamps"]

                    # Convert timestamps to timedelta since the start of acquisition
                    timestamps = timestamps - start_acq_time
                    ## Convert timestamps to hh:mm:ss[.000000] format
                    #timestamps = pd.to_datetime(timestamps, unit="s").time

                    # Get the sampling frequency
                    sampling_frequency = float(stream_data["info"]["nominal_srate"][0])

                    # Combine data and timestamps into a dataframe
                    dataframe = pd.DataFrame(
                        data=data, columns=channels_modality
                    )
                    # Make the timestamps column the first column
                    dataframe.insert(0, "timestamp", timestamps)

                    if modality == "eeg":
                        # Get the time series data in the format expected by MNE (channels x time points)
                        data_mne = data.T
                        # Create MNE info object
                        info = mne.create_info(
                            ch_names=channels_modality,
                            sfreq=sampling_frequency,
                            ch_types=channel_types[modality]
                            )
                        # Create MNE raw object
                        raw = mne.io.RawArray(data_mne, info)
                        # Separate the EOG channels from the EEG channels
                        eog_channels = [channel for channel in channel_names["eeg"] if "EOG" in channel]
                        eeg_data_raw = raw
                    elif modality == "cardiac":
                        cardiac_dataframe = dataframe
                    elif modality == "respiratory":
                        respiratory_dataframe = dataframe
                    elif modality == "ppg":
                        ppg_dataframe = dataframe
                    elif modality == "gsr":
                        gsr_dataframe = dataframe

                    # Plot the raw data for quick inspection
                    if modality == "eeg":
                        if show_plots:
                            raw.plot(n_channels=32, title=f"{stream} {modality} data", duration=20, start=14)
                            plt.show()
                    else:
                        fig, ax = plot_raw_data(data, timestamps, event_data, stream, sampling_frequency, dict(enumerate(channels_modality)), channel_units_modality[modality])  # Plot all channels

                        results_physio_dir = Path(results_dir) / subject_name / "eeg"

                        # Save the plot as a .png file
                        physio_plot_file = results_physio_dir / f"{subject_name}_task-{task}_recording-{modality}_physio.png"
                        fig.savefig(physio_plot_file)

                        if show_plots:
                            fig.show()

            # STEP 2d: --------- VR DATA (HEAD MOVEMENT & EYETRACKING) -----------
            elif stream_modality_mapping[stream] == "motion" or "eyetrack":
                # Extract the VR data
                vr_data = stream_data["time_series"]
                # Extract the timestamps
                vr_timestamps = stream_data["time_stamps"]
                # Convert timestamps to timedelta since the start of acquisition
                vr_timestamps = vr_timestamps - start_acq_time
                # Keep only the time of day as time objects.
                #vr_timestamps = pd.to_datetime(vr_timestamps, unit="s").time

                if stream_modality_mapping[stream] == "motion":
                    # Combine VR data and timestamps into a dataframe in BIDS format
                    head_movement_data_dataframe = pd.DataFrame(data=vr_data, columns=motion_bids_labels.values())
                    # Make the timestamps column the first column
                    head_movement_data_dataframe.insert(0, "timestamp", vr_timestamps)
                    # Plot the VR data
                    fig, ax = plot_raw_data(vr_data, vr_timestamps, event_data, stream, stream_sampling_rate[stream], stream_dimensions[stream])

                    results_motion_dir = Path(results_dir) / subject_name / "motion"

                    # Save the plot as a .png file
                    vr_plot_file = results_motion_dir / f"{subject_name}_task-{task}_tracksys-headmovement_motion.png"
                    fig.savefig(vr_plot_file)

                    if show_plots:
                        fig.show()

                elif stream_modality_mapping[stream] == "eyetrack":
                    # Get the eye number
                    eye_nb = eyetracking_bids_numbers[stream][1]
                    # Exclude the timestamp and confidence dimension for the eyetracking data
                    vr_data = vr_data[:, :-2]
                    values_to_keep = sorted(stream_dimensions[stream].keys())[:-2]  # Get all keys except the last two
                    eyetracking_labels = {key: stream_dimensions[stream][key] for key in values_to_keep}

                    # Plot the VR data
                    fig, ax = plot_raw_data(vr_data, vr_timestamps, event_data, stream, stream_sampling_rate[stream], eyetracking_labels)

                    results_eyetrack_dir = Path(results_dir) / subject_name / "beh"
                    # Save the plot as a .png file
                    vr_plot_file = (
                        results_eyetrack_dir / f"{subject_name}_task-{task}_recording-eye{eye_nb}_physio.png"
                    )
                    fig.savefig(vr_plot_file)

                    if show_plots:
                        fig.show()

                    # Combine VR data and timestamps into a dataframe in BIDS format
                    eyetrack_data_dataframe = pd.DataFrame(data=vr_data, columns=eyetracking_bids_labels.values())

                    # Make the timestamps column the first column
                    eyetrack_data_dataframe.insert(0, "timestamp", vr_timestamps)

                    # Replace -1 values (invalid / no data available) with np.nan in pupil_size (for dataset consistency)
                    eyetrack_data_dataframe["pupil_size"] = eyetrack_data_dataframe["pupil_size"].replace(-1, np.nan)

                    # Store the eyetracking data in dictionaries for each eye
                    eyetrack_data_dataframes[stream] = eyetrack_data_dataframe

            else:
                print(f"Stream {stream} not recognized")

        # STEP 3: CREATE BIDS-COMPATIBLE FILES & SAVE THEM IN APPROPRIATE DIRECTORY
        for datatype in subject_datatype_names:
            # STEP 3a: --------- EVENT MARKERS -----------
            if datatype == "events":
                # Create a *_events.tsv file containing the event markers
                events_filename = f"{subject_name}_task-{task}_events.tsv"
                events_file = Path(data_dir) / subject_name / 'beh' / events_filename
                # Save the event markers in a tsv file
                event_data.to_csv(events_file, sep="\t", na_rep=raw_na_coding, index=False)
                print(f"Event markers for subject {subject_name} saved in {events_file}")

                # Create a *_events.json file containing the event metadata
                events_metadata = {
                    "onset": {
                        "LongName": "Event onset", 
                        "Description": "Time of the event, since the start of the acquisition (first sample across all data streams)", 
                        "Units": "s"},
                    "duration": {
                        "LongName": "Event duration",
                        "Description": "Duration of the event",
                        "Units": "s",
                    },
                    "trial_type": {"LongName": "Event name", 
                                   "Description": "Name of the event",
                                   "Levels": {
                                       # go through all the event names in event_names and add a description for each event name in the Levels dictionary
                                        event_names[0]: "Start resting state eyes open",
                                        event_names[1]: "End resting state eyes open",
                                        event_names[2]: "Start resting state eyes closed",
                                        event_names[3]: "End resting state eyes closed",
                                        event_names[4]: "Start training block",
                                        event_names[5]: "Start training video",
                                        event_names[6]: "Start experimental block",
                                        event_names[7]: f"Start video {video_names['video1']}",
                                        event_names[8]: f"End video {video_names['video1']}",
                                        event_names[9]: f"Start video {video_names['video2']}",
                                        event_names[10]: f"End video {video_names['video2']}",
                                        event_names[11]: f"Start video {video_names['video3']}",
                                        event_names[12]: f"End video {video_names['video3']}",
                                        event_names[13]: f"Start video {video_names['video4']}",
                                        event_names[14]: f"End video {video_names['video4']}",
                                        event_names[15]: f"Start video {video_names['video5']}",
                                        event_names[16]: f"End video {video_names['video5']}",
                                        event_names[17]: f"Start video {video_names['video6']}",
                                        event_names[18]: f"End video {video_names['video6']}",
                                        event_names[19]: f"Start video {video_names['video7']}",
                                        event_names[20]: f"End video {video_names['video7']}",
                                        event_names[21]: "End experimental block",
                                        event_names[22]: "End summary rating",
                                        event_names[23]: "Start resting state eyes open",
                                        event_names[24]: "End resting state eyes open",
                                        event_names[25]: "Start resting state eyes closed",
                                        event_names[26]: "End resting state eyes closed"
                                        },
                                   },
                                   "TaskName": task,
                                   "TaskDescription": "Continuous rating of valence and arousal during sequence of stereoscopic 360 videos in VR.",
                                    "StimulusPresentation": {
                                    "ScreenSize": "3.5 inch diagonal (8.89 cm)",
                                    "ScreenResolution": "1440 x 1600 px per eye (2880 x 1600 px combined)",
                                    "ScreenRefreshRate": "90 Hz",
                                    },
                                   "Source2Raw_notes": "An offset of 10ms have been added to the original event times. The LSL markers precede the actual stimulus presentation by 10 ms in average. This latency was measured by sending a black and white screen flicker from Unity and measuring actual flickering in the VR HMD with a photodiode. The latency between the LSL markers and the actual stimulus presentation was 10 ms, with a standard deviation of 0.8 ms.",
                                    "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
                                    "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
                                    "InstitutionalDepartmentName": "Department of Neurology",
                }
                events_metadata_filename = f"{subject_name}_task-{task}_events.json"
                events_metadata_file = (
                    Path(data_dir) / subject_name / 'beh' / events_metadata_filename
                )
                # Save the event metadata in a json file
                with events_metadata_file.open("w") as f:
                    json.dump(events_metadata, f, indent=4)

            # STEP 3b: --------- RATING DATA -----------
            elif datatype == "beh":
                # Create a *_beh.tsv.gz file containing the rating data
                rating_filename = f"{subject_name}_task-{task}_beh.tsv.gz"
                rating_file = data_dir / subject_name / datatype / rating_filename
                # Save the rating data in a tsv file
                save_gzip_tsv(rating_data_dataframe, rating_file, na_rep=raw_na_coding)
                print(f"Rating data for subject {subject_name} saved in {rating_file}")

                # Create a *_beh.json file containing the rating metadata
                rating_metadata = {
                    "TaskName": task,
                    "TaskDescription": "Continuous rating of valence and arousal during sequence of stereoscopic 360 videos in VR.",
                    "StartTime": 0,
                    "Columns": list(rating_data_dataframe.columns),
                    "timestamp": {
                        "LongName": "Rating timestamp",
                        "Description": "Time of the rating, since the start of the acquisition (first sample across all data streams)",
                        "Units": "s",
                        "SamplingRate": stream_sampling_rate["RatingCR"],
                    },
                    "valence": {
                        "LongName": "Valence rating",
                        "Description": "Valence rating from the VR controller",
                        "Range": [-1, 1],
                        "SamplingRate": stream_sampling_rate["RatingCR"],
                    },
                    "arousal": {
                        "LongName": "Arousal rating",
                        "Description": "Arousal rating from the VR controller",
                        "Range": [-1, 1],
                        "SamplingRate": stream_sampling_rate["RatingCR"],
                    },
                    "flubber_frequency": {
                        "LongName": "Flubber pulse frequency",
                        "Description": "Frequency of the flubber pulses (visual feedback for participant)",
                        "Range": [0.5, 2.5],
                        "SamplingRate": stream_sampling_rate["RatingCR"],
                        "Units": "Hz",
                    },
                    "flubber_amplitude": {
                        "LongName": "Flubber amplitude",
                        "Description": "Amplitude of the flubber pulses (visual feedback for participant)",
                        "Range": [0.07, 0.0875],
                        "SamplingRate": stream_sampling_rate["RatingCR"],
                    },
                    "Source2Raw_notes": "Due to technical issues with the Unity LSL plugin, there are some lost data points for arousal and valence. These lost data points for arousal have been imputed based on the flubber_frequency data, which has a 1-1 mapping with arousal. The imputation was done using a simple linear transformation based on the known ranges of flubber_frequency and arousal.",
                    "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
                    "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
                    "InstitutionalDepartmentName": "Department of Neurology",
                }

                rating_metadata_filename = f"{subject_name}_task-{task}_beh.json"
                rating_metadata_file = (
                    Path(data_dir) / subject_name / datatype / rating_metadata_filename
                )
                # Save the rating metadata in a json file
                with rating_metadata_file.open("w") as f:
                    json.dump(rating_metadata, f, indent=4)

            # STEP 3c: --------- HEADMOVEMENT -----------
            elif datatype == "motion":
                # Create a *tracksys-headmovement_motion.tsv.gz file containing the headmovement data
                headmovement_filename = f"{subject_name}_task-{task}_tracksys-headmovement_motion.tsv.gz"
                headmovement_file = (
                    Path(data_dir) / subject_name / datatype / headmovement_filename
                )
                # Save the headmovement data in a tsv file
                save_gzip_tsv(head_movement_data_dataframe, headmovement_file, na_rep=raw_na_coding)
                print(f"Head movement data for subject {subject_name} saved in {headmovement_file}")
                # Create a *tracksys-headmovement_motion.json file containing the metadata
                headmovement_metadata = {
                    "TaskName": task,
                    "TaskDescription": "Continuous rating of valence and arousal during sequence of stereoscopic 360 videos",
                    "SamplingFrequency": stream_sampling_rate["Head.PosRot"],
                    "StartTime": 0,
                    "Columns": ['timestamp'] + list(motion_bids_labels.keys()),
                    "Manufacturer": "HTC",
                    "ManufacturersModelName": "Vive Pro Eye",
                    "TrackingSystemName": "HTC Vive Pro Eye",
                    "MotionChannelCount": len(motion_bids_labels),
                    "ORNTChannelCount": len(motion_bids_labels) / 2,
                    "POSChannelCount": len(motion_bids_labels) / 2,
                    "RecordingDuration": len(head_movement_data_dataframe) / stream_sampling_rate["Head.PosRot"],
                    "MissingValues": raw_na_coding,
                    "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
                    "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
                    "InstitutionalDepartmentName": "Department of Neurology",
                }
                headmovement_metadata_filename = f"{subject_name}_task-{task}_tracksys-headmovement_motion.json"
                headmovement_metadata_file = (
                    Path(data_dir) / subject_name / datatype / headmovement_metadata_filename
                )
                # Save the headmovement metadata in a json file
                with headmovement_metadata_file.open("w") as f:
                    json.dump(headmovement_metadata, f, indent=4)

                # Create a *tracksys-headmovement_channels.tsv file containing the channel information
                headmovement_channels_filename = f"{subject_name}_task-{task}_tracksys-headmovement_channels.tsv"
                headmovement_channels_file = (
                    Path(data_dir) / subject_name / datatype / headmovement_channels_filename
                )
                # Create a dataframe with the channel information
                headmovement_channels = pd.DataFrame(
                    data={
                        "name": ["timestamp"] + list(motion_bids_labels.keys()),
                        "component": ["n/a"] + list(motion_bids_labels.values()),
                        "type": ["MISC", "POS", "POS", "POS", "ORNT", "ORNT", "ORNT"],
                        "tracked_point": ["n/a", "Head", "Head", "Head", "Head", "Head", "Head"],
                        "units": ["s", "m", "m", "m", "deg", "deg", "deg"],
                        "reference_frame": ["n/a"] + ["global"]*len(motion_bids_labels),
                    }
                )
                # Save the channel information in a tsv file
                headmovement_channels.to_csv(headmovement_channels_file, sep="\t", index=False)

                # Create a *tracksys-headmovement_channels.json file containing the channel metadata
                headmovement_channels_metadata = {
                        "reference_frame": {
                            "Levels": {
                            "global": {
                                "SpatialAxes": "RSA",
                                "RotationOrder": "ZXY",
                                "RotationRule": "left-hand",
                                "Description": "Unity world frame for the VR tracking space: +X points to the subject's right, +Y superior (up), +Z anterior (forward) relative to the head/HMD. Euler angles are interpreted as extrinsic rotations about Z, then X, then Y, with positive angles following the left-hand rule (clockwise when looking along +axis toward the origin)."
                            }
                        }
                    },
                    "timestamps": "Time of the sample, since the start of the acquisition (first sample across all data streams), in seconds.",
                }
                # Save the channel metadata in a json file
                headmovement_channels_metadata_file = (
                    Path(data_dir) / subject_name / datatype / f"{subject_name}_task-{task}_tracksys-headmovement_channels.json"
                )
                with headmovement_channels_metadata_file.open("w") as f:
                    json.dump(headmovement_channels_metadata, f, indent=4)

            # STEP 3d: --------- EYETRACKING -----------
            elif datatype == "eyetrack":
                # select the eye tracking streams from stream_modality_mapping
                eyetrack_streams = [
                    stream for stream in subject_selected_streams if stream_modality_mapping[stream] == "eyetrack"
                ]
                # loop over the eye tracking streams
                for stream in eyetrack_streams:
                    # get the eye number and the recorded eye from eyetracking_bids_numbers
                    recorded_eye = eyetracking_bids_numbers[stream][0]
                    eye_nb = eyetracking_bids_numbers[stream][1]
                    # Create a *_recording_eye[eye_nb]_physio.tsv.gz file containing the eye tracking data for the
                    # [recorded_eye] eye
                    eyetrack_filename = f"{subject_name}_task-{task}_recording-eye{eye_nb}_physio.tsv.gz"
                    # According to BIDS specification, the eye tracking data files should be in the "beh" folder. Therefore, we save the eye tracking data in the "beh" folder.
                    eyetrack_file = (
                        Path(data_dir) / subject_name / 'beh' / eyetrack_filename
                    )
                    # Save the eye tracking data in a tsv file
                    save_gzip_tsv(eyetrack_data_dataframes[stream], eyetrack_file, na_rep=raw_na_coding)
                    print(f"Eye tracking data for subject {subject_name} saved in {eyetrack_file}")

                    # Create a *_recording_eye1_physio.json file containing the metadata
                    eyetrack_metadata = {
                        "TaskName": task,
                        "TaskDescription": "Continuous rating of valence and arousal during sequence of stereoscopic 360 videos in VR.",
                        "SamplingFrequency": stream_sampling_rate[stream],
                        "StartTime": 0,
                        "Columns": list(eyetrack_data_dataframes[stream].columns),
                        "Manufacturer": "HTC",
                        "ManufacturersModelName": "Vive Pro Eye",
                        "PhysioType": "eyetrack",
                        "EnvironmentCoordinates": "center",
                        "RecordedEye": recorded_eye,
                        "SampleCoordinateSystem": "eye-in-head",
                        "EventIdentifier": "None",
                        "RawSamples": 1,
                        "IncludedEyeMovementEvents": "None",
                        "DetectionAlgorithm": "None",
                        "CalibrationCount": 1,
                        "CalibrationType": "SteamVR 5-point",
                        "MaximalCalibrationError": 1.1,
                        "EyeCameraSettings": "FOV 110 deg",
                        "PupilFitMethod": "Unknown (SRanipal SDK method not disclosed)",
                        "StimulusPresentation": {
                            "ScreenSize": "3.5 inch diagonal (8.89 cm)",
                            "ScreenResolution": "1440 x 1600 px per eye (2880 x 1600 px combined)",
                            "ScreenRefreshRate": "90 Hz",
                        },
                        "MissingValues": raw_na_coding,
                        "Source2Raw_notes": f"-1 ( - invalid / no data available - from HTC Vive Pro Eye) was replaced by {raw_na_coding} (for dataset consistency).",
                        "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
                        "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
                        "InstitutionalDepartmentName": "Department of Neurology",
                        "timestamp": {
                            "Description": "time of the sample, since the start of the acquisition (first sample across all data streams), in seconds",
                            "Units": "s",
                            "Origin": "Acquisition start time (first sample across all data streams)",
                        },
                        "x_coordinate": {
                        "LongName": "Gaze position (x)",
                        "Description": "Gaze position x-coordinate of the recorded eye, in the coordinate units specified in the corresponding metadata sidecar.",
                        "Units": "m"
                        },
                        "y_coordinate": {
                        "LongName": "Gaze position (y)",
                        "Description": "Gaze position y-coordinate of the recorded eye, in the coordinate units specified in the corresponding metadata sidecar.",
                        "Units": "m"
                        },
                        "z_coordinate": {
                        "LongName": "Gaze position (z)",
                        "Description": "Gaze position z-coordinate of the recorded eye, in the coordinate units specified in the corresponding metadata sidecar.",
                        "Units": "m"
                        },
                        "pitch": {
                            "LongName": "Gaze orientation (pitch)",
                            "Description": "Gaze orientation pitch of the recorded eye (RotX), in the coordinate units specified in the corresponding metadata sidecar.",
                            "Units": "deg"
                        },
                        "yaw": {
                            "LongName": "Gaze orientation (yaw)",
                            "Description": "Gaze orientation yaw of the recorded eye (RotY), in the coordinate units specified in the corresponding metadata sidecar.",
                            "Units": "deg"
                        },
                        "roll": {
                            "LongName": "Gaze orientation (roll)",
                            "Description": "Gaze orientation roll of the recorded eye (RotZ), in the coordinate units specified in the corresponding metadata sidecar.",
                            "Units": "deg"
                        },
                        "pupil_size": {
                            "Description": "Pupil diameter of the recorded eye as calculated by the eye-tracker in millimeters.",
                            "Units": "mm"
                        }
                    }
                    eyetrack_metadata_filename = f"{subject_name}_task-{task}_recording-eye{eye_nb}_physio.json"
                    eyetrack_metadata_file = (
                        Path(data_dir) / subject_name / 'beh' / eyetrack_metadata_filename
                    )
                    # Save the eye tracking metadata in a json file
                    with eyetrack_metadata_file.open("w") as f:
                        json.dump(eyetrack_metadata, f, indent=4)

            # STEP 3e: --------- EEG -----------
            elif datatype == "eeg":
                # Create a *_eeg.edf file containing the EEG data
                eeg_file = (
                    Path(data_dir)
                    / subject_name
                    / datatype
                    / f"{subject_name}_task-{task}_eeg.edf"
                )
                # Export to EDF using MNE (note: hard-codes all channels physical dimension units to uV)
                mne.export.export_raw(eeg_file, eeg_data_raw, fmt="edf", physical_range="channelwise", overwrite=True)

                # Create a *_eeg.json file containing the metadata
                eeg_metadata = {
                    "TaskName": task,
                    "TaskDescription": "Continuous rating of valence and arousal during sequence of stereoscopic 360 videos",
                    "StartTime": 0,
                    "EEGReference": "FCz",
                    "SamplingFrequency": stream_sampling_rate["LiveAmpSN-054206-0127"],
                    "PowerLineFrequency": 50,
                    "SoftwareFilters": "n/a",
                    "CapManufacturer": "EasyCap",
                    "CapManufacturersModelName": "actiCAP snap 64 channels",
                    "Manufacturer": "Brain Products",
                    "ManufacturersModelName": "LiveAmp 64",
                    "EEGChannelCount": len(channel_names["eeg"]) - len(eog_channels),
                    "ECGChannelCount": len(channel_names["cardiac"]),
                    "EOGChannelCount": len(eog_channels),
                    "EMGChannelCount": 0,
                    "RESPChannelCount": len(channel_names["respiratory"]),
                    "PPGChannelCount": len(channel_names["ppg"]),
                    "GSRChannelCount": len(channel_names["gsr"]),
                    "MiscChannelCount": 0,
                    "TriggerChannelCount": 0,
                    "RecordingDuration": len(cardiac_dataframe) / stream_sampling_rate["LiveAmpSN-054206-0127"],
                    "RecordingType": "continuous",
                    "EEGGround": "FPz",
                    "EEGPlacementScheme": "10-20",
                    "HardwareFilters": {"Third order sinc low-pass filter with -3 dB frequency": 131},
                    "Timestamps": "time of the sample, since the start of the acquisition (first sample across all data streams), in seconds.",
                    "Source2Raw_notes": "EDF format requires equal-length data blocks. Therefore, for each participant, edge values (zero-order-hold interpolation, mostly < 1 s) were appended to all channels when writing the final block (see mne.export.export_raw function from mne package)",
                    "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
                    "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
                    "InstitutionalDepartmentName": "Department of Neurology",
                }
                eeg_metadata_filename = f"{subject_name}_task-{task}_eeg.json"
                eeg_metadata_file = (
                    Path(data_dir) / subject_name / datatype / eeg_metadata_filename
                )
                # Save the EEG metadata in a json file
                with eeg_metadata_file.open("w") as f:
                    json.dump(eeg_metadata, f, indent=4)

                # Create a *_channels.tsv file containing the channel information
                eeg_channels_filename = f"{subject_name}_task-{task}_channels.tsv"
                eeg_channels_file = (
                    Path(data_dir) / subject_name / datatype / eeg_channels_filename
                )

                # Create list with channel types
                list_types = list(
                    {
                        channel: "EEG" if channel not in eog_channels else channel.split("_")[0]
                        for channel in channel_names["eeg"]
                    }.values()
                )
                # Append physiological channels to the list of types
                list_types += ["ECG"]
                list_types += ["RESP"]
                list_types += ["PPG"]
                list_types += ["GSR"]

                # Create list with channel descriptions
                list_descriptions = list(
                    {
                        channel: f"EEG channel {channel} of BrainVision actiCap 64 channels"
                        if channel not in eog_channels
                        else f"EOG channel {channel} of BrainVision actiCap 64 channels"
                        for channel in channel_names["eeg"]
                    }.values()
                )
                # Append physiological channels to the list of descriptions
                list_descriptions += ["cardiac channel (electrodes placed in Lead II configuration)"]
                list_descriptions += ["respiratory channel (respiration belt)"]
                list_descriptions += ["PPG channel (photoplethysmography of blood volume pulse) placed on left hand"]
                list_descriptions += ["GSR channel (galvanic skin response), two electrodes placed on left hand"]

                # Create a dataframe with the channel information
                channels_metadata = pd.DataFrame(
                    data={
                        "name": channel_names["eeg"]
                        + channel_names["cardiac"]
                        + channel_names["respiratory"]
                        + channel_names["ppg"]
                        + channel_names["gsr"],
                        "type": list_types,
                        "units": [channel_units_modality["eeg"]] * len(channel_names["eeg"]) +
                                 [channel_units_modality["cardiac"]] * len(channel_names["cardiac"]) +
                                 [channel_units_modality["respiratory"]] * len(channel_names["respiratory"]) +
                                 [channel_units_modality["ppg"]] * len(channel_names["ppg"]) +
                                 [channel_units_modality["gsr"]] * len(channel_names["gsr"]),
                        "description": list_descriptions,
                    }
                )

                # Save the channel information in a tsv file
                channels_metadata.to_csv(eeg_channels_file, sep="\t", index=False)

                # STEP 3f: --------- PHYSIOLOGICAL DATA -----------
                # Create a *_physio.tsv.gz file containing the physiological data (cardiac, respiratory, ppg, gsr)
                physio_filename = f"{subject_name}_task-{task}_physio.tsv.gz"
                physio_file = Path(data_dir) / subject_name / datatype / physio_filename
                # Remove the timestamp column from the respiratory, ppg and gsr dataframes
                respiratory_dataframe = respiratory_dataframe.drop(columns=["timestamp"])
                ppg_dataframe = ppg_dataframe.drop(columns=["timestamp"])
                gsr_dataframe = gsr_dataframe.drop(columns=["timestamp"])
                
                if gsr_convert:
                    # Convert GSR data from V to microSiemens using the gradient
                    gsr_dataframe = gsr_dataframe / (gsr_gradient * 1e-3)
                    channel_units_modality["gsr"] = "uS"  # Update the unit to microSiemens
                
                if resp_convert:
                    # Convert respiration data from V to ARU using the gradient
                    respiratory_dataframe = respiratory_dataframe / (resp_gradient * 1e-3)
                    channel_units_modality["respiratory"] = "ARU"  # Update the unit to ARU (arbitrary respiratory units)

                if ppg_convert:
                    # Convert PPG data from V to APU using the gradient
                    ppg_dataframe = ppg_dataframe / (ppg_gradient * 1e-3)
                    channel_units_modality["ppg"] = "APU"  # Update the unit to APU (arbitrary photoplethysmography units)

                # Combine the physiological data into a single dataframe
                physio_data = pd.concat(
                    [cardiac_dataframe, respiratory_dataframe, ppg_dataframe, gsr_dataframe], axis=1
                )
                # Name the columns
                physio_data.columns = ["timestamp", "cardiac", "respiratory", "ppg", "gsr"]
                # Save the physiological data in a tsv file
                save_gzip_tsv(physio_data, physio_file, na_rep=raw_na_coding)
                print(f"Physiological data for subject {subject_name} saved in {physio_file}")

                # Create a *_physio.json file containing the metadata
                physio_metadata = {
                    "SamplingFrequency": stream_sampling_rate["LiveAmpSN-054206-0127"],
                    "StartTime": 0,
                    "Columns": list(physio_data.columns),
                    "PhysioType": "generic",
                    "Manufacturer": "Brain Products",
                    "ManufacturersModelName": "LiveAmp Sensor & Trigger Extension",
                    "timestamp": {
                        "Description": "time of the sample, since the start of the acquisition (first sample across all data streams), in seconds",
                        "Units": "s",
                    },
                    "cardiac": {
                        "Description": "continuous heart measurement with three passive electrodes placed in Lead II"
                        "configuration",
                        "Units": channel_units_modality["cardiac"],
                    },
                    "respiratory": {
                        "Description": "continuous measurements by respiration belt placed under participant's chest.",
                        "Units": channel_units_modality["respiratory"],
                    },
                    "ppg": {
                        "Description": "continuous measurements of blood volume pulse placed on left index finger",
                        "Units": channel_units_modality["ppg"],
                    },
                    "gsr": {
                        "Description": "continuous measurements of GSR, two electrodes placed on the palmar side of "
                        "the left hand (distal and proximal hypothenar)",
                        "Units": channel_units_modality["gsr"],
                    },
                    "Gradients for conversion to physical units": {
                        "Description": "The output data from the BrainProduct LiveAmp is in uV, which has been converted to V in source2raw script. Gradients for converting the raw data from mV to physical units, according to BrainProducts.",
                        "gsr_gradient": f"{gsr_gradient} mV per microSiemens",
                        "resp_gradient": f"{resp_gradient} mV per ARU (arbitrary respiratory units)",
                        "ppg_gradient": f"{ppg_gradient} mV per APU (arbitrary ppg units)",
                    },
                    "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
                    "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
                    "InstitutionalDepartmentName": "Department of Neurology",
                }
                physio_metadata_filename = f"{subject_name}_task-{task}_physio.json"
                physio_metadata_file = (
                    Path(data_dir) / subject_name / datatype / physio_metadata_filename
                )
                # Save the physiological metadata in a json file
                with physio_metadata_file.open("w") as f:
                    json.dump(physio_metadata, f, indent=4)
            else:
                print(f"Datatype {datatype} not recognized")

    # Save the participants metadata with the summary ratings in a tsv file
    participants_df.to_csv(participants_file, sep="\t", index=False)

    #%% Stimulus-related data >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >>
    vid_dur = 1396.867
    nb_frames = (90*30+1)*4+253*30+390*30+20+381*30+2+12*30
    # Path to the source data directory containing the audio and visual features data
    source_dir = data_dir / sourcedata_name
    # Load the audio features data
    audio_stim = pd.read_csv(source_dir / f"{audio_stim_filename}{file_extension}")
    audio_stim["timestamp"] = pd.to_timedelta(audio_stim["timestamp"])

    # Load the metadata for the audio features data
    audio_stim_metadata_file = source_dir / f"{audio_stim_filename}.json"
    with open(audio_stim_metadata_file, 'r') as f:
        audio_stim_metadata = json.load(f)

    # Resample the audio features data to match the sampling rate of the visual features data (video_fs)
    audio_stim_resampled = audio_stim.resample(rule=pd.to_timedelta(round(1_000_000 / video_fs), unit="us"), on="timestamp").mean()
    # crop the audio features data to fit the vid_dur
    audio_stim_resampled = audio_stim_resampled[audio_stim_resampled.index > pd.to_timedelta(0, unit="s")]
    audio_stim_resampled = audio_stim_resampled[audio_stim_resampled.index < pd.to_timedelta(vid_dur, unit="s")]
    # add a frame_idx column to the audio features data
    audio_stim_resampled["frame_idx"] = range(1, len(audio_stim_resampled) + 1)

    # Loop over participants
    for index_subject, subject_name in enumerate(subjects):
        print(f"Processing stimulus features for {subject_name} ({index_subject + 1} / {len(subjects)}) ...")

        sourcedata_dir = source_dir / subject_name / "ses-S001"
        stim_dir = sourcedata_dir / 'stim'
        rawdata_dir = data_dir / subject_name

        # Check if the raw datatype_folder exists, if not create it
        datatype_folder = rawdata_dir / datatype_stim
        datatype_folder.mkdir(parents=True, exist_ok=True)

        # Check if the file exists, if not, skip to the next subject
        if not (stim_dir / f"{subject_name}_{visual_stim_filename}{file_extension}").exists():
            print(f"Visual features data for {subject_name} not found in {stim_dir}. Skipping to the next subject.")
            continue
        # Load the visual features data
        visual_stim = pd.read_csv(stim_dir / f"{subject_name}_{visual_stim_filename}{file_extension}")
        # start frame index at 1 instead of 0
        visual_stim["frame_idx"] = visual_stim["frame_idx"] + 1
        # Create timestamp column in visual features data
        visual_stim["timestamp"] = pd.to_timedelta(visual_stim["frame_idx"] / video_fs, unit="s").astype("timedelta64[us]")
        # set the timestamp column as the index
        visual_stim.set_index("timestamp", inplace=True)

        # Are the frame_idx of the audio and visual features data aligned?
        if not visual_stim["frame_idx"].reset_index(drop=True).equals(audio_stim_resampled["frame_idx"].reset_index(drop=True)):
            print(f"Frame indices of visual and audio features data for {subject_name} are not aligned. Skipping to the next subject.")
            continue
        # Merge the audio and visual features data into a single dataframe, on frame_idx
        merged_stim = pd.merge(visual_stim, audio_stim_resampled, on="frame_idx")
        

        # add the timestamps from visual_stim
        merged_stim.index = visual_stim.index.total_seconds()
        # reset index to have timestamp as a column
        merged_stim.reset_index(inplace=True)
        # Rename the index column to timestamp
        merged_stim.rename(columns={"timestamp": "frame_timestamp"}, inplace=True)

        # Save the merged stimulus data in a tsv file 
        stim_filename = f"{subject_name}_task-{task}_stim.tsv.gz"
        save_gzip_tsv(merged_stim, datatype_folder / stim_filename, na_rep=raw_na_coding)
        print(f"Merged stimulus data for subject {subject_name} saved in {datatype_folder / stim_filename}")

        # Create a metadata json file for the merged stimulus data and save it in the appropriate BIDS format.
        # <matches>_stim.json
        # Retrieve start time from event file and add it to the index?
        # Load event data (in tsv format)
        events_file = data_dir / subject_name / 'beh' / f"{subject_name}_task-{task}_events.tsv"
        events_df = pd.read_csv(events_file, sep='\t')
        # Extract the beginning of the video sequences from the events data (first start_spaceship event)
        start_time = events_df[events_df['trial_type'] == 'start_spaceship']['onset'].min()

        stim_metadata = {
            "Description": "Time-series of extracted stimulus (visual and audio) features at each frame of the sequence of stereoscopic 360 videos in VR.",
            "SamplingFrequency": video_fs, # video frame rate
            "StartTime": start_time, # from events file
            "VideoSequence": {
                "Duration": vid_dur,
                "Units": "s",
                "Videos": {
                    video_names["video1"]: f"inside of a spaceship (neutral/baseline; custom-created); {video_links[video_names['video1']]}",
                    video_names["video2"]: f"two aliens meeting a rabbit on an iced lake; {video_links[video_names['video2']]}",
                    video_names["video4"]: f"two aliens in their spaceship where they hit asteroids but luckily survived; {video_links[video_names['video4']]}",
                    video_names["video6"]: f"horror walk through an underground bunker where strange biological experiments happened (custom-created); {video_links[video_names['video6']]}"},
                "VideoOrder": [video_names['video1'], video_names['video2'], video_names['video3'], video_names['video4'], video_names['video5'], video_names['video6'], video_names['video7']],
                "Note": "There are 2 seconds of black screen between each video (in addition to 1 second fade-in and 1 second fade-out within each video); these are all included in the video sequence duration.",
                },
            "Columns": list(merged_stim.columns),
            "FeatureList": {
                "Visual": {'ExtractionDetails': 'Features extracted from the participant\'s field of view at each frame during the sequence of stereoscopic 360 videos in VR.', 
                           'Features': {
                               'fov_luminance': 'Luminance average across the participant\'s field of view',
                               'fov_contrast': 'Contrast average across the participant\'s field of view',
                               'fov_hue': 'HSV Hue (from 0 to 360 degrees) average across the participant\'s field of view',
                               'fov_saturation': 'HSV Saturation average across the participant\'s field of view',
                               'fov_value': 'HSV Value (i.e. brightness) average across the participant\'s field of view',
                               'fov_R_mean': 'Red channel average across the participant\'s field of view',
                               'fov_G_mean': 'Green channel average across the participant\'s field of view',
                               'fov_B_mean': 'Blue channel average across the participant\'s field of view',
                               'fov_colorfulness': 'Perceived vividness of colors in the participant\'s field of view (Hasler & Suesstrunk, 2003)',
                               'fov_color_complexity': 'Diversity and uniformity of color distribution within the participant\'s field of view, quantified using the entropy of the color distribution (Liu et al., 2025)',
                               'fov_clarity': 'Sharpness of edges in the participant\'s field of view, quantified using the variance of the Laplacian (second-order spatial derivatives; Pech-Pacheco et al., 2000; Liu et al., 2025)',

                           }
                           },
                "Audio": {'ExtractionDetails': audio_stim_metadata.get('ExtractionDetails', 'Unknown'),
                          'Features': audio_stim_metadata.get('FeatureDetails', 'Unknown'),
                            },
                        },
            "frame_timestamp": f"time of the frame within the video sequence ({video_fs} fps)",
            "frame_idx": "frame index within the video sequence",
            "InstitutionName": "Max Planck Institute for Human Brain and Cognitive Sciences",
            "InstitutionAddress": "Stephanstrasse 1a, 04103 Leipzig, Germany",
            "InstitutionalDepartmentName": "Department of Neurology",
        }

        # Save the stimulus metadata in a json file
        stim_metadata_filename = f"{subject_name}_task-{task}_stim.json"
        with open(datatype_folder / stim_metadata_filename, 'w') as f:
            json.dump(stim_metadata, f, indent=4)


#%% __main__  >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
if __name__ == "__main__":
    # Run the main function
    source2raw()

# %%
