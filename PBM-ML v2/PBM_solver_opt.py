import numpy as np
from scipy.integrate import solve_ivp
import pickle
import time
from ode_system import ode_sys
from scipy.special import rel_entr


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
# # not using experiments that will not lead to agglomeration otherwise modeling makes no sense or we dont have measured data to compare
indices_to_exclude = [8, 14, 15]


# Use list comprehension to create new lists for each type excluding the specified indices
for index in sorted(indices_to_exclude, reverse=True):
    del cleaned_file_list[index]
    del cleaned_trends_list[index]
    del cleaned_dist_list[index]
    del cleaned_stats_list[index]

cleaned_condition_list = cleaned_condition_list1.drop(indices_to_exclude).reset_index(drop=True)

print(cleaned_condition_list)
print(len(cleaned_file_list))
print(len(cleaned_trends_list))
print(len(cleaned_dist_list))
print(len(cleaned_stats_list))
Experiment_numbers = cleaned_condition_list['FBRM Number'].values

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

# calculating the characteristic lengths or bin centers
start_time = time.time()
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

FBRM_modified_index = find_first_above_1e_6(L)
# defining an empty list to be filled with the result from the loop
optimized_parameters_list = []
optimized_parameters_obj_value = []

for experiment_id in Experiment_numbers:
    print("calculating for experiment id : ", experiment_id)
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
            chord_length_sum_sq = np.sum( solution.y[FBRM_modified_index:, index] * chord_lengths[FBRM_modified_index:] ** 3)
            total_particles_sq = np.sum(solution.y[FBRM_modified_index:, index] * chord_lengths[FBRM_modified_index:] ** 2)
            mean_chord_length_sq = chord_length_sum_sq / total_particles_sq
            mean_chord_lengths_sq.append(mean_chord_length_sq)

            chord_length_sum = np.sum( solution.y[FBRM_modified_index:, index] * chord_lengths[FBRM_modified_index:])
            total_particles = np.sum(solution.y[FBRM_modified_index:, index])
            mean_chord_length = chord_length_sum / total_particles
            mean_chord_lengths.append(mean_chord_length)
        
        mean_chord_lengths_microns = [x * 10**6 for x in mean_chord_lengths]
        mean_chord_lengths_microns_sq = [x * 10**6 for x in mean_chord_lengths_sq]

        return mean_chord_lengths_microns, mean_chord_lengths_microns_sq

    real_mean_squared_chord_lengths = np.zeros(len(Experiment_data.columns[1:]))
    real_mean_chord_lengths = np.zeros(len(Experiment_data.columns[1:]))

    # for i in range(len(real_mean_chord_lengths)):
    #         x = Experiment_data.iloc[:, i+1].values
    #         y = Experiment_data.iloc[:, 0].values
    #         total_particles_sq = np.sum(x* y**2)
    #         total_particles = np.sum(x)
    #         chord_length_sum_sq = np.sum(x * y**3)
    #         chord_length_sum = np.sum(x * y)
    #         real_mean_squared_chord_lengths[i] = chord_length_sum_sq / total_particles_sq
    #         real_mean_chord_lengths[i] = chord_length_sum / total_particles

    def population_balance_model(parameters):
        
        # Unpack the parameters
        # x, y, alpha_max, e = parameters
        alpha_max, e = parameters


        # parameters_tuple = ( x, y, alpha_max , e, m , V_L, v, L, Rotation_speed)
        parameters_tuple = (alpha_max , e, m , V_L, v, L, Rotation_speed)

        
        t_length = len(real_mean_chord_lengths)*1800
        t_size = 1
        t_points = int(1800/t_size)
        t_span = (0, t_length)
        solution = solve_ivp(ode_sys, t_span, N_init,args = parameters_tuple, method = 'LSODA', t_eval=np.arange(0, t_length, t_size), rtol=1e-6, atol=1e-3)
        solution.y = np.maximum(0, solution.y)
        # solution.y = np.where(solution.y < 0, 0, solution.y)

        # Calculate the mean chord length from the solution
        # mean_chord_lengths, mean_chord_lengths_sq = calculate_mean_chord_length(solution, L, t_points)

        # normizling to probility distribution

        kl_divergences_list = []
        loss_list = []
        for index , time in enumerate(solution.t[::t_points]):
            if index < 4:
                continue

            sim_value = solution.y[FBRM_modified_index:, time]
            real_value = New_counts[index,FBRM_modified_index:]

            # Add a small value to avoid division by zero
            sim_value = np.clip(sim_value, a_min=1e-10, a_max=None)
            real_value = np.clip(real_value, a_min=1e-10, a_max=None)

            # Normalize the values
            sim_value /= sim_value.sum()
            real_value /= real_value.sum()

            # Calculate KL divergence for each time step
            kl_divergences = sum(rel_entr(sim_value, real_value))
            kl_divergences_list.append(kl_divergences)

            # loss = np.sqrt(np.mean((sim_value - real_value)**2))
            # loss_list.append(loss)

            # Aggregate the KL divergences (e.g., average)
        obj_value = np.sum(kl_divergences_list)
        # obj_value = np.sum(loss_list)

        # # Calculate the objective value (sum of squared differences of mean chord lengths) # Combine both means for better representation of the solution # optimizing only to be accurate after 4*30 mins to avoid the error of FBRM in the begining of process
        # obj_value = np.sqrt(np.mean((mean_chord_lengths[4:] - real_mean_chord_lengths[4:])**2)) + np.sqrt(np.mean((mean_chord_lengths_sq[4:] - real_mean_squared_chord_lengths[4:])**2))

        opt_par_sci = [np.format_float_scientific(param, precision=5) for param in parameters]
        obj_value1 = np.format_float_scientific(obj_value, precision=5)
        print(f"optimized parameters: {opt_par_sci}")
        print(f"objective value: {obj_value1}")
        print("====================================================")	

        return obj_value

    # initial_guess = [3.47402e-01, 7.04802e-01, 3.02291e-01, 1.00528e+03]

    # Define bounds for each optimization variable in logarithmic scale
    # x_bounds = (1E-3, 1)
    # y_bounds = (1E-3, 1)
    alpha_max = (1E-10, 1E-6)
    e_bounds = (0, 3)

    # Combine bounds for all variables
    # bounds = [x_bounds, y_bounds, alpha_max, e_bounds]
    bounds = [ alpha_max, e_bounds]


    from scipy.optimize import differential_evolution

    rng = np.random.default_rng(seed=7)

    result_de =differential_evolution(
        population_balance_model,
        bounds,
        maxiter=3,       # Limit the number of iterations
        popsize=40,        # Population size multiplier
        disp=True,
        polish=False,
        strategy='randtobest1bin',
        mutation=(0.5, 1.5),       # Higher mutation range for more exploration
        recombination=0.7,         # Standard recombination
        seed = rng
    )

    print("Global Optimization Result (Differential Evolution):", result_de.x, ', fun(x)=', result_de.fun, sep='')

    optimized_parameters_list.append(result_de.x)
    optimized_parameters_obj_value.append(result_de.fun)

data_to_save = {'optimized_parameters_list': optimized_parameters_list,
                'optimized_parameters_obj_value': optimized_parameters_obj_value
}

with open('Optimized_model_parameters.pkl', 'wb') as file:
    pickle.dump(data_to_save, file)
