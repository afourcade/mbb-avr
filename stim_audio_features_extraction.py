'''
Audio feature extraction of the MBB-AVR video stimulus using openSMILE

See: https://github.com/audeering/opensmile

Required packages: opensmile

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 23.07.2026
Last update: 04.08.2026
'''
#%% Import necessary libraries
import opensmile
from pathlib import Path

#%% Define paths
# Path to the audio file (WAV format)
audio_file_dir = "F:/AffectiveVR/avr_physio/stimuli/"
audio_file_path = audio_file_dir + "Stimuli_Physio_study.wav"

# Save path for the extracted features CSV file
features_save_dir = "F:/AffectiveVR/avr_physio/stimuli/"
features_save_path = features_save_dir + "stim_audio_features.csv"
# %% Audio feature extraction using openSMILE

# List of features to extract
audio_features= 'all'
#audio_features = ['Loudness_sma3', 'spectralFlux_sma3', 'F0semitoneFrom27.5Hz_sma3nz', 'jitterLocal_sma3nz', 'shimmerLocaldB_sma3nz', 'HNRdBACF_sma3nz', 'mfcc1_sma3', 'mfcc2_sma3', 'mfcc3_sma3', 'mfcc4_sma3']

# Create feature extractor: eGeMAPS, low-level descriptors (LLDs)
# Note: We chose the eGeMAPS feature set (25 features) because it is designed for affective computing and emotion recognition.
# Default frame size is 20 ms with 10 ms overlap.
smile = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
)

# Process the WAV file
print(f"Extracting audio features from {audio_file_path}...")
audio_features_df = smile.process_file(audio_file_path)

# Keep only the selected features
if audio_features != 'all':
    audio_features_df = audio_features_df[audio_features]

# Remove 'file' and 'end' columns
audio_features_df = audio_features_df.reset_index().drop(columns=['file', 'end'])
# Rename 'start' column to 'timestamp'
audio_features_df = audio_features_df.rename(columns={'start': 'timestamp'})

# Save the extracted features to a CSV file
audio_features_df.to_csv(features_save_path, index=False)
print(f"Audio features extracted and saved to {features_save_path}.")

# %% JSON metadata creation
import json

metadata = {
    "Description": "Extracted audio features from the MBB-AVR video stimulus.",
    "SamplingFrequency": 100,  # step size of 10 ms corresponds to a sampling frequency of 100 Hz
    "StartTime": 0, # start at the beginning of the audio file
    "Columns": list(audio_features_df.columns),
    "ExtractionDetails": {
        "Software": "openSMILE",
        "FeatureSet": "eGeMAPSv02",
        "FeatureLevel": "LowLevelDescriptors",
        "FrameSize": 0.020,  # in seconds
        "FrameOverlap": 0.010,  # in seconds
        "Units": "s"
    },
    "FeatureDetails": {
        "Loudness_sma3": "Perceived loudness of the audio signal (sma3: simple 3-frame moving average).",
        "alphaRatio_sma3": "Ratio of the summed energy in the 50-1000 Hz band to the summed energy in the 1000-5000 Hz band (sma3: simple 3-frame moving average).", 
        "hammarbergIndex_sma3": "Ratio of the maximum spectral energy peak in the 0-2000 Hz band to the maximum spectral energy peak in the 2000-5000 Hz band (sma3: simple 3-frame moving average).",
        "slope0-500_sma3": "Slope of the power spectrum in the 0-500 Hz range (sma3: simple 3-frame moving average).", 
        "slope500-1500_sma3": "Slope of the power spectrum in the 500-1500 Hz range (sma3: simple 3-frame moving average).",
        "spectralFlux_sma3": "Measure of how quickly the power spectrum of a signal is changing (sma3: simple 3-frame moving average).",
        "mfcc1_sma3": "First Mel-frequency cepstral coefficient (sma3: simple 3-frame moving average).",
        "mfcc2_sma3": "Second Mel-frequency cepstral coefficient (sma3: simple 3-frame moving average).",
        "mfcc3_sma3": "Third Mel-frequency cepstral coefficient (sma3: simple 3-frame moving average).",
        "mfcc4_sma3": "Fourth Mel-frequency cepstral coefficient (sma3: simple 3-frame moving average).",
        "F0semitoneFrom27.5Hz_sma3nz": "Fundamental frequency (pitch) in semitones relative to 27.5 Hz. (sma3nz: non-zero simple 3-frame moving average).",
        "jitterLocal_sma3nz": "Local jitter, a measure of frequency variation (sma3nz: non-zero simple 3-frame moving average).",
        "shimmerLocaldB_sma3nz": "Local shimmer, a measure of amplitude variation (sma3nz: non-zero simple 3-frame moving average).",
        "HNRdBACF_sma3nz": "Harmonics-to-noise ratio, a measure of voice quality (sma3nz: non-zero simple 3-frame moving average).",
        "logRelF0-H1-H2_sma3nz": "Logarithmic ratio of the first and second harmonics of the fundamental frequency (sma3nz: non-zero simple 3-frame moving average).", 
        "logRelF0-H1-A3_sma3nz": "Logarithmic ratio of the energy of the first F0 harmonic (H1) to the energy of the highest harmonic located within the third formant's frequency range (A3) (sma3nz: non-zero simple 3-frame moving average).",
        "F1frequency_sma3nz": "Frequency of the first formant (sma3nz: non-zero simple 3-frame moving average).",
        "F1bandwidth_sma3nz": "Bandwidth of the first formant (sma3nz: non-zero simple 3-frame moving average).", 
        "F1amplitudeLogRelF0_sma3nz": "Logarithmic amplitude of the first formant relative to the fundamental frequency (sma3nz: non-zero simple 3-frame moving average).",
        "F2frequency_sma3nz": "Frequency of the second formant (sma3nz: non-zero simple 3-frame moving average).", 
        "F2bandwidth_sma3nz": "Bandwidth of the second formant (sma3nz: non-zero simple 3-frame moving average).", 
        "F2amplitudeLogRelF0_sma3nz": "Logarithmic amplitude of the second formant relative to the fundamental frequency (sma3nz: non-zero simple 3-frame moving average).", 
        "F3frequency_sma3nz": "Frequency of the third formant (sma3nz: non-zero simple 3-frame moving average).", 
        "F3bandwidth_sma3nz": "Bandwidth of the third formant (sma3nz: non-zero simple 3-frame moving average).", 
        "F3amplitudeLogRelF0_sma3nz": "Logarithmic amplitude of the third formant relative to the fundamental frequency (sma3nz: non-zero simple 3-frame moving average).", 
    } 
}

with open(features_save_dir + "stim_audio_features.json", "w") as f:
    json.dump(metadata, f, indent=4)

# %%
