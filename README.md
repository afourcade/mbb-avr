# MindBrainBody-AffectiveVR (MBB-AVR)

Python scripts for converting from source to raw data, preprocessing, quality-checking, and visualizing physiological and behavioral data from the [MBB-AVR dataset](https://gin.g-node.org/fourcade_a/mbb-avr).

The conversion stage produces a [BIDS](https://bids-specification.readthedocs.io/) 1.11.1-compatible raw dataset. Downstream scripts process the raw data and combine per-subject results into derivative CSV files for group-level analysis and plotting.

## Pipeline

1. Extract or copy stimulus features.
2. Convert participant XDF recordings and source questionnaires into raw BIDS data.
3. Check raw-data quality.
4. Preprocess each modality and save derivatives.
5. Create modality plots and the combined time-series overview.
6. Generate descriptive data-quality summaries.

The scripts assume the 47 participants are identified as `sub-001` through `sub-047`.

## Data layout

The scripts use a common data/results layout:

```text
<data_dir>/
├── sourcedata/
├── phenotype/
├── sub-001/
│   ├── beh/
│   ├── eeg/
│   ├── eyetrack/
│   └── motion/
└── derivatives/
    ├── allsjs_rating_data.csv
    ├── allsjs_eeg_alpha_data.csv
    ├── allsjs_ecg_hr_data.csv
    ├── allsjs_ppg_hr_data.csv
    ├── allsjs_respr_data.csv
    ├── allsjs_scl_data.csv
    ├── allsjs_pupil_data.csv
    └── allsjs_rotmov_data.csv

<results_dir>/
└── generated plots and quality summaries
```

Most paths and subjects are configured through function arguments or constants at the top of each script. The defaults are Windows paths such as `F:/AffectiveVR/avr_physio/data`; update `data_dir`, `derivatives_dir`, and `results_dir` for the local environment before running a script.

## Requirements

Python 3 is required. The repository does not currently include a package manifest, so install the packages needed by the selected pipeline stage.

A representative environment requires:

```bash
pip install numpy pandas scipy matplotlib plotly mne pyxdf neurokit2 systole \
  autoreject pyprep bokeh opensmile
```

Additional packages used by individual scripts include `IPython` and `nibabel`/MNE dependencies. Create a dedicated environment and install packages incrementally if a script reports a missing dependency.

## Usage

Functions can be called from Python or run directly when the script has a `__main__` block.

```bash
python source2raw.py
python data_quality_check.py
python preproc_plot_rating.py
python preproc_plot_ecg_hr.py
python preproc_plot_ppg_hr.py
python preproc_plot_resp_respr.py
python preproc_plot_gsr_scl.py
python preproc_plot_pupil.py
python preproc_plot_eeg_alpha.py
python preproc_plot_motion_rotmov.py
python plot_timeseries_overview.py
```

For custom paths or debugging, call a function with explicit arguments:

```python
from source2raw import source2raw

source2raw(
    subjects=["sub-001", "sub-002"],
    data_dir="/path/to/data",
    results_dir="/path/to/results",
    show_plots=True,
    debug=False,
)
```

Set `debug=True` to reduce a run to one subject or one test modality where supported. `show_plots=True` displays interactive plots; otherwise, scripts generally save static files and close figures.

## Scripts

| Script | Purpose |
| --- | --- |
| `source2raw.py` | Converts XDF source recordings, questionnaires, events, motion, eye tracking, EEG, and physiological streams into BIDS-formatted raw data. |
| `stim_audio_features_extraction.py` | Extracts eGeMAPS low-level audio descriptors from the stimulus WAV file using openSMILE. |
| `data_quality_check.py` | Evaluates ratings, ECG, PPG, respiration, GSR, pupil, and EEG quality and writes an all-subject overview table. |
| `preproc_plot_rating.py` | Preprocesses affective ratings and creates valence/arousal derivatives and plots. |
| `preproc_plot_ecg_hr.py` | Detects ECG R-peaks and writes heart-rate derivatives and plots. |
| `preproc_plot_ppg_hr.py` | Detects PPG peaks and writes heart-rate derivatives and plots. |
| `preproc_plot_resp_respr.py` | Processes respiration signals, estimates respiratory rate, and creates derivatives and plots. |
| `preproc_plot_gsr_scl.py` | Cleans GSR data and writes skin-conductance-level derivatives and plots. |
| `preproc_plot_pupil.py` | Cleans, interpolates, smooths, and resamples pupil data, then writes pupil-diameter derivatives and plots. |
| `preproc_plot_eeg_alpha.py` | Filters EEG, detects and interpolates noisy channels, applies ICA, and calculates parieto-occipital alpha power. |
| `preproc_plot_motion_rotmov.py` | Converts head rotations to angular velocity and writes rotational-movement derivatives and plots. |
| `plot_timeseries_overview.py` | Combines preprocessed modalities into a z-scored group time-series overview. |
| `descriptive_data_quality_overview.py` | Generates heatmaps and descriptive EEG-quality summaries from the quality overview CSV. |

## Outputs

The preprocessing scripts create group-level files in `<data_dir>/derivatives/`, using names such as `allsjs_ecg_hr_data.csv` and `allsjs_eeg_alpha_data.csv`. Plots and summary tables are written beneath `results_dir`.

Data-quality thresholds and exploratory category assignments are configurable in `data_quality_check.py`. The quality metrics are not a clinical or universal grading standard; interpret the resulting good/fair/poor categories as exploratory.

## License

This project is licensed under the BSD 3-Clause License. See [LICENSE](LICENSE).
