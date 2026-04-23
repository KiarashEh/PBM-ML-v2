import pandas as pd
import os
import glob
import pickle
import numpy as np
import re

# use glob to get all the Excel files in the folder
path = r"Experiment Data(DOE)"

xlsx_files = glob.glob(os.path.join(path, "*.xlsx"))

# create lists to store DataFrames and file names
trends_list = []
stats_list = []
dist_list = []
file_list = []

for file in xlsx_files:
    file_name = os.path.basename(file)
    print(file_name)
    file_list.append(file_name)

    if "FBRM_20230412 - 10 gL lysozyme - 2 M AS - 0.1 M NaAc.xlsx" not in file:
        # Read all three sheets for other files
        trends = pd.read_excel(file, sheet_name='Trends')
        # trends = trends.set_index('Relative Time')
        stats = pd.read_excel(file, sheet_name='Statistics')
        # stats = stats.set_index('Trend')
        dist = pd.read_excel(file, sheet_name='Distribution (Primary)')
        # dist = dist.set_index('Chord Length (microns)')

        trends_list.append(trends)
        stats_list.append(stats)
        dist_list.append(dist)
    # Read only 'Trends' sheet for the specific file
    else:
        trend = pd.read_excel(file, sheet_name='Trends', index_col=None)
        trends_list.append(trend)
        stats_list.append(None)  # Append None to maintain alignment
        dist_list.append(None)   # Append None to maintain alignment

def convert_to_molar(string):
    converted_string = ""

    if '%' in string:
        if '5' in string:
            converted_string = "0.85 M NaCl"
        elif '6.25' in string:
            converted_string = "1 M NaCl"
        elif '10' in string:
            converted_string = "1.7 M NaCl"
    elif "AmSulf" in string:
        converted_string = "2 M AS"
    # for the buffer
    elif 'M' not in string:
        if '0.1' in string:
            converted_string = "0.1 M NaAc"
        if '0.05' in string:
            converted_string = "0.05 M NaAc"
    elif 'mM' in string:
        converted_string = "0.05 M Tris"
    else:
        converted_string = string
    
    return converted_string

def extract_variables_from_filename(filename):
    # Remove the '.xlsx' extension
    filename = re.sub(r'\.xlsx$', '', filename)

    x = filename.split('_')

    y = x[1].split('-')
    fbrm_number = int(y[0])
    enzyme_concentration = int(y[1].split()[0])
    enzyme_concentration_units = y[1].split()[1]
    enzyme_type = y[1].split()[2]
    enzyme_type = White_space_remover(enzyme_type)

    # Extract buffer information
    Salt_typeconcentration = y[2]
    Salt_typeconcentration = convert_to_molar(Salt_typeconcentration)
    z = Salt_typeconcentration.split(' M ')
    salt_con = float(z[0])
    salt_type = White_space_remover(z[1])
    if len(y) == 4:
            buffer_typeconcentration = y[3]
            buffer_typeconcentration = convert_to_molar(buffer_typeconcentration)
            z = buffer_typeconcentration.split(' M ')
            buffer_type = White_space_remover(z[1])
            buffer_con = float(z[0])
    else:
            buffer_type = 'NaN'
            buffer_con = 'NaN'
    
    if "NaCl" in buffer_type:
        y = salt_con
        z = salt_type
        salt_con = buffer_con
        salt_type = buffer_type
        buffer_con = y
        buffer_type = z

    return fbrm_number, enzyme_concentration, enzyme_type, salt_con, salt_type, buffer_con, buffer_type

def White_space_remover(string):
    return string.replace(" ", "")

def calculate_and_add_mean_squared(df1, df2, df3):
    for column_name in df1.columns[1:]:
        # Extract the hour, minute, and second from the column name in df1
        hours_df1, minutes_df1, seconds_df1 = map(int, column_name.split(':'))

        # Find the closest match in 'Relative Time' column of df3
        closest_match_index = None
        min_seconds_diff = float('inf')

        for idx, time_str_df3 in enumerate(df3['Relative Time']):
            # Split 'Relative Time' by '.' for df3
            hours_df3, minutes_df3, seconds_df3 = map(int, time_str_df3.split('.'))

            # Compare hours and minutes
            seconds_diff = abs(seconds_df1 - seconds_df3)
            if hours_df1 == hours_df3 and minutes_df1 == minutes_df3 and seconds_diff <= 1:
                if seconds_diff < min_seconds_diff:
                    min_seconds_diff = seconds_diff
                    closest_match_index = idx

        # Calculate mean squared values
        df2['number sq'] = df1[column_name] * df1[df1.columns[0]] ** 2
        df2['mean sq pre sum'] = df1[df1.columns[0]] * df1[column_name] / np.sum(df2['number sq'])

        # Calculate the mean
        mean_sq = np.sum(df2['mean sq pre sum'])

        # Add the calculated mean to the closest match row in df3
        df3.at[closest_match_index, 'Mean, Sqr Wt (Primary)'] = mean_sq

# Clean Trends dataframes and create DataFrames with extracted variables
Cleaned_Trends_list = []
Conditions = []

for trends_df, filename in zip(trends_list, file_list):
    if trends_df is not None:
        # Remove 'Annotations' column if it exists
        if 'Annotations' in trends_df.columns:
            trends_df = trends_df.drop('Annotations', axis=1)

        # Clean DataFrames by removing rows with NaN values
        trends_df_cleaned = trends_df.dropna()

        # Extract variables from filename
        result = extract_variables_from_filename(filename)
        temperature = np.round(np.mean(trends_df_cleaned.get('Ref:Tr', np.nan)))
        rotation_speed = np.round(np.mean(trends_df_cleaned.get('Ref:R', np.nan)))
        if result:
            fbrm_number, enzyme_concentration, enzyme_type, salt_con, salt_type, buffer_con, buffer_type = result

            # Create a new DataFrame for extracted variables
            variables_df = pd.DataFrame({
                'FBRM Number': [fbrm_number],
                'Enzyme Concentration': [enzyme_concentration],
                'Enzyme type': [enzyme_type],
                'Salt Concentration': [salt_con],
                'Salt type': [salt_type],
                'Buffer Concentration': [buffer_con],
                'Buffer type': [buffer_type],
                'Rotation Speed': [rotation_speed],
                'Temperature': [temperature]
            })

            Conditions.append(variables_df)

            # Append cleaned Trends DataFrame to its list
            Cleaned_Trends_list.append(trends_df_cleaned)

# Concatenate all DataFrames into a single DataFrame
Conditions_list = pd.concat(Conditions, ignore_index=True)

# Clean Stats dataframes
Cleaned_Stats_list = []
for stats_df in stats_list:
    if stats_df is not None:
        # Clean DataFrames by removing rows with NaN values
        stats_df_cleaned = stats_df.dropna(axis=1, how='any')
        Cleaned_Stats_list.append(stats_df_cleaned)
    else:
        Cleaned_Stats_list.append(stats_df)

# Clean Dist dataframes
Cleaned_Dist_list = []
for dist_df in dist_list:
    if dist_df is not None:
        # Clean DataFrames by removing rows with NaN values
        dist_df_cleaned = dist_df.dropna(axis=1, how='any')
        Cleaned_Dist_list.append(dist_df_cleaned)
    else:
        Cleaned_Dist_list.append(dist_df)


# Save the cleaned dataframes and the list of DataFrames to new pickle files

cleaned_data_dict = {
    'file_list': file_list,
    'Cleaned_Trends_list': Cleaned_Trends_list,
    'Cleaned_Stats_list': Cleaned_Stats_list,
    'Cleaned_Dist_list': Cleaned_Dist_list,
    'Extracted_Variables': Conditions_list  # Store the concatenated DataFrame directly
}

with open('Cleaned_Combined_Data.pkl', 'wb') as f:
    pickle.dump(cleaned_data_dict, f)
