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
Experiment_numbers = [5,7,9,14]

predicted_parameters_list = np.array([
    [3.76E-8, 0.25],
    [4.58E-8, 0.24],
    [7.99E-8, 0.51],
    [5.67E-8, 0.27],
])

Enzyme_concentration_list = np.array([10,5,10,10])

Rotation_speed_list = np.array([200,300,100,300])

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


for i_it ,(optimized_parameters, experiment_id) in enumerate(zip(predicted_parameters_list, Experiment_numbers)):

    def create_experiment_data(experiment_id):
        index = cleaned_condition_list[cleaned_condition_list['FBRM Number'] == experiment_id].index
        Experiment_data = cleaned_dist_list[index[0]]

        return index, Experiment_data

    index, Experiment_data = create_experiment_data(experiment_id)

    Enzyme_concentration = Enzyme_concentration_list[i_it]
    Rotation_speed = Rotation_speed_list[i_it]
    total_number_of_particles = Enzyme_concentration * V_L * 6.022 * 10**23 / (1000*14300)

    # model parametrs secondary
    N_init = np.zeros(m)
    # N_init = New_counts
    N_init[0] = total_number_of_particles

        # # use this to convert the measured data into the new bins created by discretizing the experimental data
    New_counts = np.zeros(( len(Experiment_data.columns[1:]),len(L)))	

    for k, column in enumerate(Experiment_data.columns[1:]):
        for i, (L_i, delt) in enumerate(zip(L, delta)):
            for j, (L_old, L_old_counts) in enumerate(zip(Experiment_data['Chord Length (microns)'].values, Experiment_data[column].values)):
                    if L_i - delt <= L_old/10**6 <= L_i + delt:
                        New_counts[k,i] += L_old_counts
    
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


    # parameters are  alpha_max , e, m , V_L, v, L, Rotation_speed
    param1 = [m , V_L, v, L, Rotation_speed]
    parameters_tuple = (*optimized_parameters, *param1)

    t_length = len(Experiment_data.columns[1:])*1800
    t_size = 1
    t_points = int(1800/t_size)
    t_span = (0, t_length)  ## needs to be automated later ## 69209
    solution1 = solve_ivp(ode_sys, t_span, N_init,args = parameters_tuple, method = 'LSODA', t_eval=np.arange(0, t_length, t_size), rtol=1e-3, atol=1e-3)
    solution1.y[:,-1] = np.maximum(0, solution1.y[:,-1])
    solution = solution1

    # Calculate the mean chord length over time
    mean_chord_lengths, mean_chord_lengths_sq = calculate_mean_chord_length(solution, L, t_points)

    # Plot the mean chord length over time
    plt.figure(figsize=(10, 6))
    plt.plot(solution.t[::t_points], mean_chord_lengths, label=' Simulated Mean Chord Length')
    plt.xlabel('Time')
    plt.ylabel('Mean Chord Length')
    plt.title(f'Mean Chord Length Over Time \nusing PBM parameters [alpha_max, $E$] [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]' )
    plt.legend()
    plt.grid(True)

    # Define the path to the folder where you want to save the file
    folder_path = 'PBM_guessed_parameters'

    # Define the name of the file
    file_name = f'Mean chord length over time for {i_it}.png'

    # Combine the folder path and file name to get the full file path
    file_path = folder_path + '/' + file_name

    # Save the plot to the specified file path
    plt.savefig(file_path)

    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    # Define the colors for the plots
    colors = cm.plasma(np.linspace(0, 1, len(solution.t[::t_points*12])))

    # First Figure: Simulated Particle Distribution Over Time
    plt.figure(figsize=(11, 10))

    for index, (t, color) in enumerate(zip(solution.t[t_points*2::t_points*12], colors)):
        from scipy.interpolate import interp1d
        from scipy.ndimage import gaussian_filter1d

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
                    label=f't = {t/3600} hours, Simulated', color=color)
        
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
        t_label = f't = {i/2} hours, measured' # because i is in every 30 minutes and we are converting to hours
        plt.semilogx(10**log_x, y_i_normalized, 
                    marker='o', linestyle='None', color=colors[i//12], label=t_label)

        
    plt.xlabel('Particle Length')
    plt.ylabel('Particle count')
    plt.title(f'Measured and Simulated PSD Over Time from ANN model for experiment {experiment_id}\n'
            f'Using PBM Coefficients [$\\alpha_{{max}}$, $E$] [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]')
    plt.legend()
    plt.grid(True)

    # Save the first figure

    # Define the name of the file
    file_name = f'simulated_particle_distribution_experiment_{i_it}.png'

    # Combine the folder path and file name to get the full file path
    file_path = folder_path + '/' + file_name

    # Save the plot to the specified file path
    plt.savefig(file_path)
    plt.close()

    plt.figure(figsize=(10, 6))

    # Assuming solution.t is an array of time points and solution.y is a 2D array with particle counts
    particle_sums = np.zeros(len(np.arange(0, t_length, t_points)))

    for index, t in enumerate(solution.t[::t_points]):
        particle_sums[index] = np.sum(solution.y[:, t])

    # Plot with black bullets connected by lines
    plt.semilogy(np.arange(0, t_length, t_points)/3600, particle_sums, 
                marker='o', color='black', linestyle='-', label='Total Particles')

    plt.xlabel('Time')
    plt.ylabel('Total Particles Over Time')
    plt.title(f'Total Sum of Particles Over Time \n'
            f'Using PBM Coefficients [\\alpha_{{max}}, $E$] [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]')
    plt.grid(True)

    # Add legend
    plt.legend()

    # Define the name of the file
    file_name = f'total_particles_over_time_experiment_changing_{i_it}.png'

    # Combine the folder path and file name to get the full file path
    file_path = folder_path + '/' + file_name

    # Save the plot to the specified file path
    plt.savefig(file_path)

    # Close the plot
    plt.close()

    plt.figure(figsize=(10, 6))

    particle_volumes = np.zeros(len(np.arange(0,t_length,t_points)))
    # every 2 hrs
    for index , t in enumerate(solution.t[::t_points]):
        particle_volumes[index] = np.sum(solution.y[:,t]* (np.pi/ 6) * L**3 )
        plt.plot(t/3600, particle_volumes[index],marker='o', color='black', linestyle='-', label=f't = {0 + 30 * index}')

    plt.xlabel('time')
    plt.ylabel('total Volume of Particles m^3')
    plt.title(f'Particle volume over time\n parameters are [{optimized_parameters[0]:.2e}, {optimized_parameters[1]:.2e}]')
    plt.grid(True)

    # Define the name of the file
    file_name = f'total  particle volume over time {i_it}.png'

    # Combine the folder path and file name to get the full file path
    file_path = folder_path + '/' + file_name

    # Save the plot to the specified file path
    plt.savefig(file_path)

    plt.close()