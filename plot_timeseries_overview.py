'''
Matplotlib overview plot for all preprocessed MBB-AVR time-series modalities.
'''


def plot_timeseries_overview(
    derivatives_dir="F:/AffectiveVR/avr_physio/data/derivatives",
    results_dir="F:/AffectiveVR/avr_physio/results",
    show_plots=False,
    debug=False,
):
    """Plot all modalities in separate axes."""
    from pathlib import Path

    import matplotlib.pyplot as plt
    import pandas as pd

    derivatives_path = Path(derivatives_dir)
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    videos = {
        "spaceship": {
            "start": [0, 347, 831, 1306],
            "end": [90, 437, 921, 1396],
        },
        "invasion": {"start": [92], "end": [345]},
        "asteroids": {"start": [439], "end": [829]},
        "underwood": {"start": [923], "end": [1304]},
    }
    black_transition = {
        "start": [90, 345, 437, 829, 921, 1304],
        "end": [92, 347, 439, 831, 923, 1306],
    }

    modality_specs = [
        {
            "file": "allsjs_rating_data.csv",
            "value_col": "valence",
            "title": "Ratings - Valence",
            "yaxis_title": "Valence (z-score)",
        },
        {
            "file": "allsjs_rating_data.csv",
            "value_col": "arousal",
            "title": "Ratings - Arousal",
            "yaxis_title": "Arousal (z-score)",
        },
        {
            "file": "allsjs_eeg_alpha_data.csv",
            "value_col": "alpha_power",
            "title": "EEG Parieto-occipital Alpha Power",
            "yaxis_title": "Alpha Power (z-score)",
        },
        {
            "file": "allsjs_ecg_hr_data.csv",
            "value_col": "hr",
            "title": "ECG Heart Rate",
            "yaxis_title": "HR (z-score)",
        },
        {
            "file": "allsjs_ppg_hr_data.csv",
            "value_col": "hr",
            "title": "PPG Heart Rate",
            "yaxis_title": "HR (z-score)",
        },
        {
            "file": "allsjs_respr_data.csv",
            "value_col": "respr",
            "title": "Respiratory Rate",
            "yaxis_title": "Resp. Rate (z-score)",
        },
        {
            "file": "allsjs_scl_data.csv",
            "value_col": "scl",
            "title": "Skin Conductance Level (SCL)",
            "yaxis_title": "SCL (z-score)",
        },
        {
            "file": "allsjs_pupil_data.csv",
            "value_col": "pupil_diameter",
            "title": "Pupil Diameter",
            "yaxis_title": "Pupil Diameter (z-score)",
        },
        {
            "file": "allsjs_rotmov_data.csv",
            "value_col": "rotmov",
            "title": "Rotational Angular Velocity",
            "yaxis_title": "Ang. Velocity (z-score)",
        },
    ]

    processed_data = {}
    max_timestamp = 0
    for spec in modality_specs:
        key = (spec["file"], spec["value_col"])
        if key in processed_data:
            continue

        data_file = derivatives_path / spec["file"]
        if not data_file.exists():
            print(f"Data file not found: {data_file}. Skipping '{spec['title']}'.")
            processed_data[key] = None
            continue

        df = pd.read_csv(data_file)
        value_col = spec["value_col"]
        if value_col not in df.columns:
            print(f"Column '{value_col}' not found in {data_file}. Skipping '{spec['title']}'.")
            processed_data[key] = None
            continue

        if debug:
            subjects = df["subject"].unique()[:5]
            df = df[df["subject"].isin(subjects)]

        df["timestamp"] = df.groupby("subject")["timestamp"].transform(
            lambda values: values - values.min()
        )
        df = (
            df.assign(timestamp=df["timestamp"].astype(int))
            .groupby(["subject", "timestamp"], as_index=False, observed=True)[value_col]
            .mean()
        )
        df[value_col] = df.groupby("subject")[value_col].transform(
            lambda values: (values - values.mean()) / values.std()
        )
        mean_df = (
            df.groupby("timestamp", as_index=False)[value_col]
            .mean()
            .rename(columns={value_col: f"mean_{value_col}"})
        )
        processed_data[key] = (df, mean_df)
        max_timestamp = max(max_timestamp, int(df["timestamp"].max()))

    fig, axes = plt.subplots(
        len(modality_specs),
        1,
        figsize=(16, 5 * len(modality_specs)),
        sharex=True,
        squeeze=False,
    )
    axes = axes[:, 0]

    modality_colors = ['#4E79A7', '#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F',
             "#08A0DC", '#B07AA1', "#9C755F"]

    # tableau10 = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F',
    #         '#EDC948', '#B07AA1', '#9C755F']

    # okabe_ito = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
    #          '#0072B2', '#D55E00', '#CC79A7', '#000000']
    mean_color = "#000000"
    mean_label_added = False
    for axis, spec, subject_color in zip(axes, modality_specs, modality_colors):
        axis.set_ylim(-4, 4)
        axis.set_xlim(0, max_timestamp)
        axis.set_ylabel(spec["yaxis_title"])
        axis.set_title(spec["title"], pad=28 if axis is axes[0] else 10)
        axis.grid(True, color="#D0D0D0", linewidth=0.8)
        axis.set_axisbelow(True)

        data = processed_data.get((spec["file"], spec["value_col"]))
        if data is not None:
            subject_df, mean_df = data
            for subject in subject_df["subject"].unique():
                subject_data = subject_df[subject_df["subject"] == subject]
                axis.plot(
                    subject_data["timestamp"],
                    subject_data[spec["value_col"]],
                    color=subject_color,
                    alpha=0.22,
                    linewidth=0.7,
                    clip_on=True,
                )

            axis.plot(
                mean_df["timestamp"],
                mean_df[f"mean_{spec['value_col']}"],
                color=mean_color,
                linewidth=2.0,
                label="Mean" if not mean_label_added else None,
                clip_on=True,
            )
            mean_label_added = True

        for video, events in videos.items():
            for start_time, end_time in zip(events["start"], events["end"]):
                axis.axvline(start_time, color="#E63946", linestyle="--", linewidth=0.8)
                axis.axvline(end_time, color="#2563EB", linestyle="--", linewidth=0.8)
                if axis is axes[0]:
                    axis.text(
                        (start_time + end_time) / 2,
                        1.02,
                        video,
                        transform=axis.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        clip_on=False,
                    )

        for start_time, end_time in zip(black_transition["start"], black_transition["end"]):
            axis.axvline(start_time, color="#E63946", linestyle="--", linewidth=0.8)
            axis.axvline(end_time, color="#2563EB", linestyle="--", linewidth=0.8)

    axes[-1].set_xlabel("Time (s)")
    axes[0].legend(loc="upper right")
    #fig.suptitle("Multimodal Time-Series Overview Across Subjects", fontsize=16, y=0.999)
    fig.tight_layout(rect=[0, 0, 1, 0.975])

    out_file = results_path / "timeseries_overview_plot.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    print(f"Saved Matplotlib timeseries overview plot to {out_file}.")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    return fig


if __name__ == "__main__":
    plot_timeseries_overview()