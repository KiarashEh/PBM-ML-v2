import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import scipy.special
import pickle
from ode_system import ode_sys

# Load the cleaned combined pickle file
with open(r"Cleaned_Combined_Data.pkl", 'rb') as f:
    cleaned_data = pickle.load(f)

# Access individual cleaned dataframes
cleaned_file_list = cleaned_data['file_list']
cleaned_trends_list = cleaned_data['Cleaned_Trends_list']
cleaned_stats_list = cleaned_data['Cleaned_Stats_list']
cleaned_dist_list = cleaned_data['Cleaned_Dist_list']
cleaned_condition_list1 = cleaned_data['Extracted_Variables']

# Close the file
f.close()

indices_to_exclude = [8,14,15]


# Use list comprehension to create new lists for each type excluding the specified indices
for index in sorted(indices_to_exclude, reverse=True):
    del cleaned_file_list[index]
    del cleaned_trends_list[index]
    del cleaned_dist_list[index]
    del cleaned_stats_list[index]

cleaned_condition_list = cleaned_condition_list1.drop(indices_to_exclude).reset_index(drop=True)
print(cleaned_condition_list)

# Load the cleaned combined pickle file
with open(r"Optimized_model_parameters.pkl", 'rb') as f:
    cleaned_data = pickle.load(f)

# Access individual cleaned dataframes
optimized_parameters_listp = cleaned_data['optimized_parameters_list']
optimized_parameters_obj_valuesp = cleaned_data['optimized_parameters_obj_value']

optimized_parameters_list = np.array(optimized_parameters_listp)
optimized_parameters_obj_values = np.array(optimized_parameters_obj_valuesp)

print(optimized_parameters_obj_values)

# Close the file
f.close()


# model parametrs primary
V_L = 40  # mL
# assumptions : 2nm for primary particle , the partcile volume after colision is related to the number of particles in the
L_min = 2E-9 #meters
L_max = 1E-2 #meters

V_p = np.pi * (2E-9)**3 / 6
V_min = np.pi * (2E-9)**3 / 6   # cubed meters
V_max = np.pi * (1E-3)**3 / 6  # cubed meters


# the number of bins
m = 30
L = np.zeros(m)
v = np.zeros(m)
delta = np.zeros(m)

# calculating the geometric step
R = np.power((L_max/L_min),(1/(m-1))) - 1

# calculating the characteristic lengths or bin centers [meters]
for i in np.arange(m):
    if i == 0:
        L[i] = L_min
    elif i == m-1:
        L[i] = L_max
    else:
        L[i] = L_min * np.power((1+R),(i))

# calculating bin edges
delta = np.zeros(m)
delta = R*L/(2+R)

# the assumption that the volume of the bin is related to characterstic length and being a shape of a sphere
v = np.pi * L**3 / 6

def find_first_above_1e_6(list):
    k = 0
    for index, element in enumerate(list):
        if element > 1E-6 and k ==0:
            k = 1
            return index
    return None, None


def find_first_above_1e_4(list):
    k = 0
    for index, element in enumerate(list):
        if element > 1E-4 and k ==0:
            k = 1
            return index
    return None, None



FBRM_modified_index = find_first_above_1e_6(L)
FBRM_modified_index2 = find_first_above_1e_4(L)
cleaned_condition_list['FBRM Number'] = np.arange(1,16)
Experiment_numbers = cleaned_condition_list['FBRM Number'].values
print(Experiment_numbers)

# Set the font to Arial and increase font size
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 18,        # Adjust this value to increase or decrease the overall font size
    'axes.titlesize': 20,   # Title font size
    'axes.labelsize': 18,   # X and Y label font size
    'xtick.labelsize': 16,  # X-tick label font size
    'ytick.labelsize': 16,  # Y-tick label font size
    'legend.fontsize': 16,  # Legend font size
})

for i_it ,experiment_id in enumerate(Experiment_numbers):

    optimized_parameters = optimized_parameters_list[i_it]

    def create_experiment_data(experiment_id):
        index = cleaned_condition_list[cleaned_condition_list['FBRM Number'] == experiment_id].index
        Experiment_data = cleaned_dist_list[index[0]]

        return index, Experiment_data

    index, Experiment_data = create_experiment_data(experiment_id)

    Enzyme_concentration = cleaned_condition_list.loc[index, 'Enzyme Concentration'].values
    Rotation_speed = cleaned_condition_list.loc[index, 'Rotation Speed'].values[0]
    total_number_of_particles = Enzyme_concentration[0] * V_L * 6.022 * 10**23 / (1000*14300)

    # # use this to convert the measured data into the new bins created by discretizing the experimental data
    New_counts = np.zeros(( len(Experiment_data.columns[1:]),len(L)))	

    for k, column in enumerate(Experiment_data.columns[1:]):
        for i, (L_i, delt) in enumerate(zip(L, delta)):
            for j, (L_old, L_old_counts) in enumerate(zip(Experiment_data['Chord Length (microns)'].values, Experiment_data[column].values)):
                    if L_i - delt <= L_old/10**6 <= L_i + delt:
                        New_counts[k,i] += L_old_counts

    # model parametrs secondary
    N_init = np.zeros(m)
    # N_init = New_counts
    N_init[0] = total_number_of_particles

    
    def calculate_mean_chord_length(solution, chord_lengths, t_points): # calculates both the mean and squared length mean in microns
        mean_chord_lengths = []
        mean_chord_lengths_sq = []

        for index , t in enumerate(solution.t[::t_points]):
            chord_length_sum_sq = np.sum( solution.y[FBRM_modified_index:, t] * chord_lengths[FBRM_modified_index:] ** 3)
            total_particles_sq = np.sum(solution.y[FBRM_modified_index:, t] * chord_lengths[FBRM_modified_index:] ** 2)
            mean_chord_length_sq = chord_length_sum_sq / total_particles_sq
            mean_chord_lengths_sq.append(mean_chord_length_sq)

            chord_length_sum = np.sum( solution.y[FBRM_modified_index:, t] * chord_lengths[FBRM_modified_index:])
            total_particles = np.sum(solution.y[FBRM_modified_index:, t])
            mean_chord_length = chord_length_sum / total_particles
            mean_chord_lengths.append(mean_chord_length)
        
        mean_chord_lengths_microns = [x * 10**6 for x in mean_chord_lengths]
        mean_chord_lengths_microns_sq = [x * 10**6 for x in mean_chord_lengths_sq]

        return mean_chord_lengths_microns, mean_chord_lengths_microns_sq

    real_mean_squared_chord_lengths = np.zeros(len(Experiment_data.columns[1:]))
    real_mean_chord_lengths = np.zeros(len(Experiment_data.columns[1:]))

    for i in range(len(real_mean_chord_lengths)):
            x = Experiment_data.iloc[:, i+1].values
            y = Experiment_data.iloc[:, 0].values
            total_particles_sq = np.sum(x* y**2)
            total_particles = np.sum(x)
            chord_length_sum_sq = np.sum(x * y**3)
            chord_length_sum = np.sum(x * y)
            real_mean_squared_chord_lengths[i] = chord_length_sum_sq / total_particles_sq
            real_mean_chord_lengths[i] = chord_length_sum / total_particles

    import numpy as np
    def weighted_median(values, weights):
        """Compute the weighted median."""
        sorted_indices = np.argsort(values)  # Sort values
        values, weights = values[sorted_indices], weights[sorted_indices]  # Apply sorting
        cumulative_weights = np.cumsum(weights)  # Compute cumulative sum
        median_position = np.sum(weights) / 2  # Find median position

        # Find the first index where cumulative weight exceeds median position
        median_index = np.searchsorted(cumulative_weights, median_position)

        return values[median_index]

    def calculate_medians(solution, chord_lengths, t_points):
        """Calculate median chord lengths for simulations."""
        median_chord_lengths = []

        for t in solution.t[::t_points]:
            particle_counts = solution.y[FBRM_modified_index:, t]
            particle_lengths = chord_lengths[FBRM_modified_index:]

            # Compute median for this time point
            median_chord = weighted_median(particle_lengths, particle_counts)
            median_chord_lengths.append(median_chord)

        # Convert to microns
        median_chord_lengths_microns = [x * 10**6 for x in median_chord_lengths]
        
        return median_chord_lengths_microns

    # Calculate measured median chord lengths
    measured_median_chord_lengths = np.zeros(len(Experiment_data.columns[1:]))

    for i in range(len(measured_median_chord_lengths)):
        particle_counts = Experiment_data.iloc[:, i+1].values  # Extract counts
        particle_lengths = Experiment_data.iloc[:, 0].values  # Extract lengths

        measured_median_chord_lengths[i] = weighted_median(particle_lengths, particle_counts)

    # Convert measured median chord lengths to microns
    # measured_median_chord_lengths *= 10**6

    # parameters are  alpha_max , e, m , V_L, v, L, Rotation_speed
    param1 = [m , V_L, v, L, Rotation_speed]
    parameters_tuple = (*optimized_parameters, *param1)

    t_length = len(real_mean_chord_lengths)*1800
    t_size = 1
    t_points = int(1800/t_size)
    t_span = (0, t_length)  ## needs to be automated later ## 69209
    solution1 = solve_ivp(ode_sys, t_span, N_init,args = parameters_tuple, method = 'LSODA', t_eval=np.arange(0, t_length, t_size), rtol=1e-3, atol=1e-3)
    solution1.y[:,-1] = np.maximum(0, solution1.y[:,-1])
    solution = solution1

    # should continue to plot the kernels for every bin 
    plt.title("Bar chart of model kernel for each discretized bin in experiment " + str(experiment_id))
    plt.savefig("kernels_plot_" + str(experiment_id) + ".png")  

    # Calculate the mean chord length over time
    mean_chord_lengths, mean_chord_lengths_sq = calculate_mean_chord_length(solution, L, t_points)

    # Calculate simulated median chord lengths
    simulated_median_chord_lengths = calculate_medians(solution, L, t_points)

    # Plot the mean chord length over time
    plt.figure(figsize=(10, 6))
    plt.plot(solution.t[::t_points], mean_chord_lengths, label=' Simulated Mean Chord Length')
    plt.plot(np.arange(len(real_mean_chord_lengths))*1800, real_mean_chord_lengths, label='Measured mean chord length')
    plt.xlabel('Time')
    plt.ylabel('Mean chord length')
    plt.title(f'Mean chord length over time for experiment {experiment_id} \nusing PBM parameters [alpha_max, E] [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]' )
    plt.legend()
    plt.grid(True)

    # Define the path to the folder where you want to save the file
    folder_path = 'PBM modeling graphs'

    # Define the name of the file
    file_name = f'Mean chord length over time for experiment {experiment_id}.png'

    # Combine the folder path and file name to get the full file path
    file_path = folder_path + '/' + file_name

    # Save the plot to the specified file path
    plt.savefig(file_path)

    # Compute error (5% of measured values)
    measured_error = 0.05 * real_mean_squared_chord_lengths

    # Create the figure
    plt.figure(figsize=(10, 6))

    # Plot simulated data (without error bars)
    plt.plot(solution.t[::t_points], mean_chord_lengths_sq, label='Simulated mean squared weight chord length')

    # Plot measured data with error bars
    plt.errorbar(np.arange(len(real_mean_squared_chord_lengths)) * 1800, 
                real_mean_squared_chord_lengths, 
                yerr=measured_error, 
                fmt='s-', 
                label='Measured mean squared chord length', 
                capsize=3)

    # Labels and title
    plt.xlabel('Time')
    plt.ylabel('Mean chord length')
    plt.title(f'Mean chord length over time for experiment {experiment_id} \nusing PBM parameters [alpha_max, E] [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]')

    # Legend and grid
    plt.legend()
    plt.grid(True)

    # Define the path to the folder where you want to save the file
    folder_path = 'PBM modeling graphs'

    # Define the name of the file
    file_name = f'Mean chord length squared over time for experiment {experiment_id}.png'

    # Combine the folder path and file name to get the full file path
    file_path = folder_path + '/' + file_name

    # Save the plot to the specified file path
    plt.savefig(file_path)

    # Compute error (4% of measured median values)
    measured_median_error = 0.04 * measured_median_chord_lengths

    # Create the figure
    plt.figure(figsize=(11, 10))

    # Plot simulated median chord lengths (without error bars)
    plt.plot(solution.t[4*t_points::t_points]/3600, simulated_median_chord_lengths[4:], label='Simulated median chord length')

    # Plot measured median chord lengths with error bars
    plt.errorbar((np.arange(len(measured_median_chord_lengths))*1800/3600)[4:], 
                measured_median_chord_lengths[4:], 
                yerr=measured_median_error[4:], 
                fmt='s-', 
                label='Measured median chord length', 
                capsize=3)

    # Labels and title
    plt.xlabel('Time')
    plt.ylabel('Median chord length (µm)')
    # Set the y-axis range to [0, 1]
    plt.ylim(0 , 27)
    plt.title(f'Median chord length over time for experiment {experiment_id}\n'
            f'using PBM coefficients [ $\\alpha_{{max}}$, E] [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]')


    # Legend and grid
    plt.legend()
    plt.grid(True)

    # Define the path to save the file
    folder_path = 'PBM modeling graphs'
    file_name = f'Median chord length over time for experiment {experiment_id}.png'
    file_path = folder_path + '/' + file_name

    # Save the plot
    plt.savefig(file_path)

    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from scipy.interpolate import interp1d
    from scipy.ndimage import gaussian_filter1d
    # Define the colors for the plots
    colors = cm.plasma(np.linspace(0, 1, len(solution.t[::t_points*12])))

    # First Figure: Simulated Particle Distribution Over Time
    plt.figure(figsize=(11, 10))

    selected_t = np.append(solution.t[t_points*2::t_points*12], solution.t[-1])
    selected_t = np.unique(selected_t)  # Remove duplicates if any
    
    for index, (t, color) in enumerate(zip(selected_t, colors)):
        # 1. Log-transform the x values for semilog plotting
        log_x = np.log10(L[FBRM_modified_index:FBRM_modified_index2])
        
        # 2. Normalize the distribution at time t
        y_t = solution.y[FBRM_modified_index:FBRM_modified_index2, t]
        y_t_normalized = y_t / np.sum(y_t)  # Normalize by sum
        
        # 3. Interpolate the data to create a finer grid on the log scale
        log_x_fine = np.linspace(log_x.min(), log_x.max(), 500)
        interpolator = interp1d(log_x, y_t_normalized, kind='linear', fill_value="extrapolate")  
        y_interpolated = interpolator(log_x_fine)

        # 4. Smooth the y data using a Gaussian filter
        y_smooth = gaussian_filter1d(y_interpolated, sigma=20)

        # 5. Convert the log scale back to the original x scale for plotting
        x_fine = 10 ** log_x_fine
        plt.semilogx(x_fine, y_smooth, 
                    label=f't = {t/3600} hours', color=color)

    plt.xlabel('Particle length')
    plt.ylabel('Normalized particle count')
    plt.title(f'Simulated particle distribution over time for experiment {experiment_id}\n'
            f'using PBM coefficients [ $\\alpha_{{max}}$, E] [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]')
    plt.legend()
    plt.grid(True)

    # Define the path to save the file
    folder_path = 'PBM modeling graphs'
    file_name = f'simulated_particle_distribution_experiment_{experiment_id}.png'
    file_path = folder_path + '/' + file_name

    # Save and close the plot
    plt.savefig(file_path)
    plt.close()

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.interpolate import interp1d
    from scipy.ndimage import gaussian_filter1d

    # Second Figure: Measured Particle Distribution Over Time
    plt.figure(figsize=(11, 10))

    for i in range(2, len(New_counts), 12):
        # 1. Log-transform the x values for semilog plotting
        log_x = np.log10(L[FBRM_modified_index:FBRM_modified_index2])
        log_x_fine = np.linspace(log_x.min(), log_x.max(), 500)  # Fine grid for smoothing

        # 2. Normalize the distribution at index i
        y_i = New_counts[i, FBRM_modified_index:FBRM_modified_index2]
        y_i_normalized = y_i / np.sum(y_i)  # Normalize by sum

        # 3. Interpolate the data to create a smoother curve
        interpolator = interp1d(log_x, y_i_normalized, kind='linear', fill_value="extrapolate")
        y_interpolated = interpolator(log_x_fine)

        # 4. Smooth the y data using a Gaussian filter
        y_smooth = gaussian_filter1d(y_interpolated, sigma=10)

        # 5. Convert the log scale back to the original x scale for plotting
        x_fine = 10 ** log_x_fine

        # Plot raw data points
        t_label = f't = {i/2} hours'
        plt.semilogx(10**log_x, y_i_normalized, 
                    marker='o', linestyle='None', color=colors[i//12], label="_nolegend_")

        # Plot smoothed curves in dashed lines
        plt.semilogx(x_fine, y_smooth, 
                    linestyle='--', color=colors[i//12], label=t_label)

    plt.xlabel('Particle Length')
    plt.ylabel('Normalized Particle Count')
    plt.title(f'Measured particle distribution over time for experiment {experiment_id}')
    plt.legend()
    plt.grid(True)

    # Save the figure
    folder_path = 'PBM modeling graphs'
    file_name = f'measured_particle_distribution_experiment_{experiment_id}.png'
    file_path = f"{folder_path}/{file_name}"
    plt.savefig(file_path)
    plt.close()

    # # plotting both graphs in one figure
    # plt.figure(figsize=(11, 10))

    # colors = cm.plasma(np.linspace(0, 1, len(solution.t[::t_points*12])))

    # for index, (t, color) in enumerate(zip(solution.t[t_points*2::t_points*12], colors)):
    #     # 1. Log-transform the x values for semilog plotting
    #     log_x = np.log10(L[FBRM_modified_index:FBRM_modified_index2])
        
    #     # 2. Normalize the distribution at time t
    #     y_t = solution.y[FBRM_modified_index:FBRM_modified_index2, t]
    #     y_t_normalized = y_t / np.sum(y_t)  # Normalize by sum
        
    #     # 3. Interpolate the data to create a finer grid on the log scale
    #     log_x_fine = np.linspace(log_x.min(), log_x.max(), 500)
    #     interpolator = interp1d(log_x, y_t_normalized, kind='linear', fill_value="extrapolate")  
    #     y_interpolated = interpolator(log_x_fine)

    #     # 4. Smooth the y data using a Gaussian filter
    #     y_smooth = gaussian_filter1d(y_interpolated, sigma=20)

    #     # 5. Convert the log scale back to the original x scale for plotting
    #     x_fine = 10 ** log_x_fine
    #     plt.semilogx(x_fine, y_smooth, 
    #                 label=f't = {t/3600} hours, Simulated', color=color)

    # for i in range(2, len(New_counts), 12):
    #     # 1. Log-transform the x values for semilog plotting
    #     log_x = np.log10(L[FBRM_modified_index:FBRM_modified_index2])
    #     log_x_fine = np.linspace(log_x.min(), log_x.max(), 500)  # Fine grid for smoothing

    #     # 2. Normalize the distribution at index i
    #     y_i = New_counts[i, FBRM_modified_index:FBRM_modified_index2]
    #     y_i_normalized = y_i / np.sum(y_i)  # Normalize by sum

    #     # 3. Interpolate the data to create a smoother curve
    #     interpolator = interp1d(log_x, y_i_normalized, kind='linear', fill_value="extrapolate")
    #     y_interpolated = interpolator(log_x_fine)

    #     # 4. Smooth the y data using a Gaussian filter
    #     y_smooth = gaussian_filter1d(y_interpolated, sigma=10)

    #     # 5. Convert the log scale back to the original x scale for plotting
    #     x_fine = 10 ** log_x_fine

    #     # Plot raw data points
    #     t_label = f't = {i/2} hours, measured' # because i is in every 30 minutes and we are converting to hours
    #     plt.semilogx(10**log_x, y_i_normalized, 
    #                 marker='o', linestyle='None', color=colors[i//12], label=t_label)

    #     # # # Plot smoothed curves in dashed lines
    #     # plt.semilogx(x_fine, y_smooth, 
    #     #             linestyle='--', color=colors[i//4], label=t_label)


    # plt.xlabel('Particle length')
    # plt.ylabel('Normalized particle count')
    # plt.title(f'Modeled and measured particle distribution over time for experiment {experiment_id}\n'
    #         f'using PBM coefficients [ $\\alpha_{{max}}$, E] [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]')
    # plt.legend()
    # plt.grid(True)

    # # Define the path to save the file
    # folder_path = 'PBM modeling graphs'
    # file_name = f'modelled_and_measured_particle_distribution_experiment_{experiment_id}.png'
    # file_path = folder_path + '/' + file_name

    # # Save and close the plot
    # plt.savefig(file_path)
    # plt.close()

    # Create the figure
    plt.figure(figsize=(11, 10))

    # Get a color palette based on the number of simulation time slices
    colors = cm.plasma(np.linspace(0, 1, len(solution.t[::t_points*12])))

    # ------------------
    # Plot simulated distributions
    # ------------------
    for index, (t, color) in enumerate(zip(solution.t[t_points*2::t_points*12], colors)):
        # 1. Log-transform the x values for semilog plotting
        log_x = np.log10(L[FBRM_modified_index:FBRM_modified_index2])
        
        # 2. Normalize the distribution at time t from simulation data
        y_t = solution.y[FBRM_modified_index:FBRM_modified_index2, t]
        y_t_normalized = y_t / np.sum(y_t)
        
        # 3. Create a fine grid on the log scale and interpolate
        log_x_fine = np.linspace(log_x.min(), log_x.max(), 500)
        interpolator = interp1d(log_x, y_t_normalized, kind='linear', fill_value="extrapolate")  
        y_interpolated = interpolator(log_x_fine)
        
        # 4. Smooth the data using a Gaussian filter
        y_smooth = gaussian_filter1d(y_interpolated, sigma=20)
        
        # 5. Convert back to the original x scale
        x_fine = 10 ** log_x_fine
        
        # Plot the simulated smoothed distribution
        plt.semilogx(x_fine, y_smooth, label=f't = {t/3600:.1f} hours, Simulated', color=color)

    # ------------------
    # Plot measured distributions and add highlights when the condition is met
    # ------------------
    # Loop over measured time slices; we use 'j' as index for the medians arrays.
    for j, i in enumerate(range(2, len(New_counts), 12)):
        # 1. Log-transform the x values for semilog plotting
        log_x = np.log10(L[FBRM_modified_index:FBRM_modified_index2])
        log_x_fine = np.linspace(log_x.min(), log_x.max(), 500)
        
        # 2. Normalize the distribution at this measured time slice
        y_i = New_counts[i, FBRM_modified_index:FBRM_modified_index2]
        y_i_normalized = y_i / np.sum(y_i)
        
        # 3. Interpolate the measured data
        interpolator = interp1d(log_x, y_i_normalized, kind='linear', fill_value="extrapolate")
        y_interpolated = interpolator(log_x_fine)
        
        # 4. Smooth the measured data
        y_smooth = gaussian_filter1d(y_interpolated, sigma=10)
        
        # 5. Convert the log scale back to the original x scale for plotting
        x_fine = 10 ** log_x_fine

        # Define a time label (measured data: i is every 30 minutes; i/2 gives hours)
        t_label = f't = {i/2:.1f} hours, Measured'
        
        # Plot the raw measured data points
        plt.semilogx(10**log_x, y_i_normalized, 
                    marker='o', linestyle='None', color=colors[i//12], label=t_label)
        
        # # ---- Check median condition and add highlight if satisfied ----
        # # Retrieve medians for this time slice.
        # # (Ensure that your measured_median_chord_lengths and simulated_median_chord_lengths arrays 
        # # are in the same units as the x-axis values being plotted.)
        # measured_med = measured_median_chord_lengths[j]
        # simulated_med = simulated_median_chord_lengths[j]
        
        # # Calculate 4% error range based on the measured median
        # error_range = 0.04 * measured_med

        # # Debug: Print out values to verify the condition
        # print(f"Time slice {i/3600:.2f} hours: measured_med = {measured_med}, simulated_med = {simulated_med}, error_range = {error_range}")
        
        # # Check if the simulated median is within the measured median ± error_range.
        # if measured_med - error_range <= simulated_med <= measured_med + error_range:
        #     # Draw a vertical shaded region covering the error bounds.
        #     plt.axvspan(measured_med - error_range, measured_med + error_range, 
        #                 color='green', alpha=0.3, label='Good fit' if j == 0 else None)
        #     print(f"--> Highlight added at time slice {i/3600:.2f} hours")
        # else:
        #     print(f"--> No highlight at time slice {i/3600:.2f} hours")

    # ------------------
    # Finalize the plot
    # ------------------
    plt.xlabel('Particle length')
    plt.ylabel('Normalized particle count')
    plt.title(f'Modeled and measured particle distribution over time for experiment {experiment_id}\n'
            f'using PBM coefficients [ $\\alpha_{{max}}$, E] [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]')
    plt.legend()
    plt.grid(True)

    # Save the figure
    folder_path = 'PBM modeling graphs'
    file_name = f'modelled_and_measured_particle_distribution_experiment_{experiment_id}.png'
    file_path = folder_path + '/' + file_name
    plt.savefig(file_path)
    plt.close()
    


    # Set the same y-axis limits for both subplots
    # y_min = min(axs[0].get_ylim()[0], axs[1].get_ylim()[0])
    # y_max = max(axs[0].get_ylim()[1], axs[1].get_ylim()[1])
    # axs[0].set_ylim(y_min, y_max)
    # axs[1].set_ylim(y_min, y_max)

    # # Define the name of the file
    # file_name = f'Measured Particle distribution and Simulated Particle distribution over time for experiment {experiment_id}.png'

    # # Combine the folder path and file name to get the full file path
    # file_path = folder_path + '/' + file_name

    # # Save the plot to the specified file path
    # plt.savefig(file_path)

    plt.figure(figsize=(10, 6))

    # Assuming solution.t is an array of time points and solution.y is a 2D array with particle counts
    particle_sums = np.zeros(len(np.arange(0, t_length, t_points)))

    for index, t in enumerate(solution.t[::t_points]):
        particle_sums[index] = np.sum(solution.y[:, t])

    # Plot with black bullets connected by lines
    plt.semilogy(np.arange(0, t_length, t_points)/3600, particle_sums, 
                marker='o', color='black', linestyle='-', label='Total Particles')

    plt.xlabel('Time')
    plt.ylabel('Total particles over time')
    plt.title(f'Total sum of particles over time for experiment {experiment_id}\n'
          f'using PBM coefficients $[\\alpha_{{max}}, E]$ = '
          f'$[{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]$')

    plt.grid(True)

    # Add legend
    plt.legend()

    # Define the name of the file
    file_name = f'total_particles_over_time_experiment_{experiment_id}.png'

    # Combine the folder path and file name to get the full file path
    file_path = folder_path + '/' + file_name

    # Save the plot to the specified file path
    plt.savefig(file_path)

    # Close the plot
    plt.close()

    plt.figure(figsize=(10, 6))  # Keep the figure size

    particle_volumes = np.zeros(len(np.arange(0, t_length, t_points)))
    # Every 2 hrs
    for index, t in enumerate(solution.t[::t_points]):
        particle_volumes[index] = np.sum(solution.y[:, t] * (np.pi / 6) * L**3)
        plt.plot(t / 3600, np.log10(particle_volumes[index]), marker='o', color='black', linestyle='-')

    # Set the y-axis range to [0, 1]
    plt.ylim(-8, -6)

    plt.xlabel('Time (hours)')
    plt.ylabel('Total volume of particles ($m^3$) log scale')
    plt.title(
        f"Particle volume over time for experiment {experiment_id}\n"
        f"Model parameters [$\\alpha_{{\\text{{max}}}}$, $E$] are "
        f"[{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]"
    )
    plt.grid(True)

    # Save the plot
    file_name = f'total_particle_volume_over_time_exp_{experiment_id}.png'
    file_path = f"{folder_path}/{file_name}"
    plt.savefig(file_path)


