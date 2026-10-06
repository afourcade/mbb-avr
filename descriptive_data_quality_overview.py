'''
Descriptive stats for data quality overview of the MBB-AVR dataset (in BIDS format).

Required packages: pandas, matplotlib

Author: Antonin Fourcade
Contact: antonin.fourcade[at]maxplanckschools.de
Created on: 16.07.2026
Last update: 10.09.2026
'''
#%% Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, to_rgb
from matplotlib.lines import Line2D

#%% Descriptive stats for data quality across subjects

# Load data quality file
results_dir = "F:/AffectiveVR/avr_physio/results/"
data_quality_filename = "allsjs_data_quality"
data_quality_file = results_dir + data_quality_filename + "_overview.csv"
data_quality_df = pd.read_csv(data_quality_file)

# %% With avg_bad_ratio
# keep only the columns subject, modality, avg_bad_ratio
data_quality_avg = data_quality_df[['subject', 'modality', 'avg_bad_ratio']]

# wide format
data_quality_avg_wide = data_quality_avg.pivot(index='subject', columns='modality', values='avg_bad_ratio').reset_index()

# sort the dataframe by modality and quality
modality_order = ['rating', 'eeg', 'ecg', 'ppg', 'resp', 'gsr', 'pupil']
data_quality_avg_wide = data_quality_avg_wide[['subject'] + modality_order]

# save the data_quality_avg_wide to a csv file
data_quality_avg_wide.to_csv(results_dir + data_quality_filename + "_avg_bad_ratio_wide.csv", index=False)

# heatmap of avg_bad_ratio
# create a numeric matrix for the heatmap
heatmap_matrix_avg = data_quality_avg_wide.drop(columns=['subject']).to_numpy(dtype=float)

avg_bad_ratio_max = np.nanmax(heatmap_matrix_avg)


def blend_color(light_color, dark_color, fraction):
	"""Blend two RGB colors using a fraction between 0 and 1."""
	fraction = float(np.clip(fraction, 0.0, 1.0))
	light_rgb = np.array(to_rgb(light_color))
	dark_rgb = np.array(to_rgb(dark_color))
	return light_rgb + fraction * (dark_rgb - light_rgb)


def avg_bad_ratio_to_color(value):
	"""Map avg_bad_ratio values to a thresholded green/yellow/red gradient."""
	if pd.isna(value):
		return np.array(to_rgb('#8C8C8C'))
	if value < 0.05:
		fraction = value / 0.05
		return blend_color('#4C9A6B', '#EAF6EC', fraction)
	if value < 0.1:
		fraction = (value - 0.05) / 0.05
		return blend_color('#FFF6D9', '#E8B84B', fraction)
	if np.isnan(avg_bad_ratio_max) or avg_bad_ratio_max <= 0.1:
		fraction = 0.0
	else:
		fraction = (value - 0.1) / (avg_bad_ratio_max - 0.1)
	return blend_color('#FBE1E1', '#D64545', fraction)


avg_bad_ratio_colors = np.array([
	[avg_bad_ratio_to_color(value) for value in row]
	for row in heatmap_matrix_avg
])

#%% avg_bad_ratio heatmap
cell_size = 0.5
fig_width = max(6, heatmap_matrix_avg.shape[1] * cell_size)
fig_height = max(6, heatmap_matrix_avg.shape[0] * cell_size)

fig, ax = plt.subplots(figsize=(fig_width, fig_height))
ax.imshow(avg_bad_ratio_colors, aspect='equal')

for row_index in range(heatmap_matrix_avg.shape[0]):
	for col_index in range(heatmap_matrix_avg.shape[1]):
		value = heatmap_matrix_avg[row_index, col_index]*100  # convert to percentage
		if pd.isna(value):
			label = '' # 'NA' for missing values
			text_color = '#4A4A4A'
		else:
			label = f'{value:.1f}'
			background = avg_bad_ratio_colors[row_index, col_index]
			text_color = 'white' if np.dot(background, [0.299, 0.587, 0.114]) < 0.6 else '#1F1F1F'
		ax.text(col_index, row_index, label, ha='center', va='center', color=text_color, fontsize=8)

ax.set_xticks(np.arange(len(modality_order)))
ax.set_xticklabels(modality_order, rotation=45, ha='left', rotation_mode='anchor')
ax.set_yticks(np.arange(len(data_quality_avg_wide)))
ax.set_yticklabels(data_quality_avg_wide['subject'])
ax.set_xticks(np.arange(-0.5, heatmap_matrix_avg.shape[1], 1), minor=True)
ax.set_yticks(np.arange(-0.5, heatmap_matrix_avg.shape[0], 1), minor=True)
ax.grid(which='minor', color='white', linestyle='-', linewidth=0.5)
ax.tick_params(which='minor', bottom=False, left=False)
ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, pad=8)
ax.set_xlabel('Modality')
ax.set_ylabel('Subject')
ax.set_title('Data Quality Overview')

legend_colors = ['#4C9A6B', '#E8B84B', '#D64545','#8C8C8C']
legend_labels = ['< 5%', '< 10%', '>= 10%', 'Data missing']
legend_handles_main = [
	Line2D([0], [0], marker='s', linestyle='None', markerfacecolor=color, markeredgecolor='none', markersize=12)
	for color in legend_colors[:3]
]
legend_main = ax.legend(
	legend_handles_main,
	legend_labels[:3],
	title='% bad data detected',
	loc='upper left',
	bbox_to_anchor=(1.02, 1),
)
ax.add_artist(legend_main)

legend_missing = ax.legend(
	[Line2D([0], [0], marker='s', linestyle='None', markerfacecolor=legend_colors[3], markeredgecolor='none', markersize=12)],
	[legend_labels[3]],
	loc='upper left',
	bbox_to_anchor=(1.02, 0.94),
)

heatmap_filename_avg = results_dir + data_quality_filename + "_avg_bad_ratio_heatmap.png"
plt.savefig(heatmap_filename_avg, bbox_inches='tight', dpi=300)
plt.show()

#%% Do a version of the heatmap without the color gradients, just the 4 colors for the 4 categories
avg_bad_ratio_categories = np.full(heatmap_matrix_avg.shape, fill_value=3, dtype=int)
avg_bad_ratio_categories[heatmap_matrix_avg < 0.05] = 0
avg_bad_ratio_categories[(heatmap_matrix_avg >= 0.05) & (heatmap_matrix_avg < 0.1)] = 1
avg_bad_ratio_categories[heatmap_matrix_avg >= 0.1] = 2

category_colors = ['#4C9A6B', '#E8B84B', '#D64545', '#8C8C8C']
category_labels = ['< 5%', '< 10%', '>= 10%', 'Data missing']
category_cmap = ListedColormap(category_colors)
category_norm = BoundaryNorm(np.arange(len(category_colors) + 1) - 0.5, category_cmap.N)

fig, ax = plt.subplots(figsize=(fig_width, fig_height))
ax.imshow(avg_bad_ratio_categories, cmap=category_cmap, norm=category_norm, aspect='equal')

for row_index in range(heatmap_matrix_avg.shape[0]):
	for col_index in range(heatmap_matrix_avg.shape[1]):
		value = heatmap_matrix_avg[row_index, col_index] * 100
		if pd.isna(value):
			label = ''
			text_color = '#4A4A4A'
		else:
			label = f'{value:.1f}'
			background_rgb = np.array(to_rgb(category_colors[avg_bad_ratio_categories[row_index, col_index]]))
			text_color = 'white' if np.dot(background_rgb, [0.299, 0.587, 0.114]) < 0.6 else '#1F1F1F'
		ax.text(col_index, row_index, label, ha='center', va='center', color=text_color, fontsize=8)

ax.set_xticks(np.arange(len(modality_order)))
ax.set_xticklabels(modality_order, rotation=45, ha='left', rotation_mode='anchor')
ax.set_yticks(np.arange(len(data_quality_avg_wide)))
ax.set_yticklabels(data_quality_avg_wide['subject'])
ax.set_xticks(np.arange(-0.5, heatmap_matrix_avg.shape[1], 1), minor=True)
ax.set_yticks(np.arange(-0.5, heatmap_matrix_avg.shape[0], 1), minor=True)
ax.grid(which='minor', color='white', linestyle='-', linewidth=0.5)
ax.tick_params(which='minor', bottom=False, left=False)
ax.tick_params(axis='x', top=True, labeltop=True, bottom=False, labelbottom=False, pad=8)
ax.set_xlabel('Modality')
ax.set_ylabel('Subject')
ax.set_title('Data Quality Overview')

legend_handles = [
	Line2D([0], [0], marker='s', linestyle='None', markerfacecolor=color, markeredgecolor='none', markersize=12)
	for color in category_colors
]
legend_main = ax.legend(
	legend_handles[:3],
	category_labels[:3],
	title='% bad data detected',
	loc='upper left',
	bbox_to_anchor=(1.02, 1),
)
ax.add_artist(legend_main)

ax.legend(
	[legend_handles[3]],
	[category_labels[3]],
	loc='upper left',
	bbox_to_anchor=(1.02, 0.94),
)

heatmap_filename_avg_categories = results_dir + data_quality_filename + "_avg_bad_ratio_heatmap2.png"
plt.savefig(heatmap_filename_avg_categories, bbox_inches='tight', dpi=300)
plt.show()


#%% EEG data quality overview
# get the details of the EEG data quality
data_quality_eeg = data_quality_df[data_quality_df['modality'] == 'eeg']
# keep only the columns subject and details
data_quality_eeg_details = data_quality_eeg[['subject', 'details']]
# unpack the details column into a dataframe
data_quality_eeg_details_df = data_quality_eeg_details['details'].apply(eval).apply(pd.Series)
# add the subject column to the dataframe
data_quality_eeg_details_df['subject'] = data_quality_eeg_details['subject'].values
# unpack the quality_category column into a dataframe. The new columns should have a 'cat_' prefix
data_quality_eeg_details_df = data_quality_eeg_details_df.join(data_quality_eeg_details_df['quality_category'].apply(pd.Series).add_prefix('cat_'))
# unpack the quality column into a dataframe.
data_quality_eeg_details_df = data_quality_eeg_details_df.join(data_quality_eeg_details_df['quality'].apply(pd.Series))
# remove the quality_category and quality columns
data_quality_eeg_details_df = data_quality_eeg_details_df.drop(columns=['quality_category', 'quality'])
# save the data_quality_eeg_details_df to a csv file
data_quality_eeg_details_df.to_csv(results_dir + "allsjs_eeg_quality.csv", index=False)

# describe the data_quality_eeg_details_df dataframe
eeg_quality_description = data_quality_eeg_details_df.describe(include='all')
# save the eeg_quality_description to a csv file
eeg_quality_description.to_csv(results_dir + "allsjs_eeg_quality_description.csv", index=True)

# count the number of fair in cat_bad_channel_ratio
fair_count = data_quality_eeg_details_df['cat_bad_channel_ratio'].value_counts().get('fair', 0)
poor_count = data_quality_eeg_details_df['cat_bad_channel_ratio'].value_counts().get('poor', 0)
good_count = data_quality_eeg_details_df['cat_bad_channel_ratio'].value_counts().get('good', 0)
# %%
