import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os

# Load the cleaned combined pickle file
with open(r"Cleaned_Combined_Data.pkl", 'rb') as f:
    cleaned_data = pickle.load(f)

# Access individual cleaned dataframes
file_list = cleaned_data['file_list']
trends_list = cleaned_data['Cleaned_Trends_list']
stats_list = cleaned_data['Cleaned_Stats_list']
dist_list = cleaned_data['Cleaned_Dist_list']
cleaned_condition_list = cleaned_data['Extracted_Variables']

print(cleaned_condition_list)

# Load the cleaned combined pickle file
with open(r"Optimized_model_parameters.pkl", 'rb') as f:
    cleaned_data = pickle.load(f)

# Access individual cleaned dataframes
optimized_parameters_listp = cleaned_data['optimized_parameters_list']
optimized_parameters_obj_valuesp = cleaned_data['optimized_parameters_obj_value']

indices_to_exclude = [8,14,15] # experiments where no precipitatiom data is available


# Use list comprehension to create new lists for each type excluding the specified indices
for index in sorted(indices_to_exclude, reverse=True):
    del file_list[index]
    del trends_list[index]
    del dist_list[index]
    del stats_list[index]

cleaned_condition_list1 = cleaned_condition_list.drop(indices_to_exclude).reset_index(drop=True)

# Define the neural network
class FFANN(nn.Module):
    def __init__(self):
        super(FFANN, self).__init__()
        self.fc1 = nn.Linear(4, 64)    # First hidden layer with 64 neurons
        self.dropout1 = nn.Dropout(p=0.1)  # Dropout layer
        self.fc2 = nn.Linear(64, 32)   # Second hidden layer with 32 neurons
        self.dropout2 = nn.Dropout(p=0.1)  # Dropout layer
        self.fc3 = nn.Linear(32, 2)    # Output layer
        self.relu = nn.ReLU()           # ReLU activation function
    def forward(self, x):
        x = torch.relu(self.fc1(x))    # Apply ReLU activation function
        x = self.dropout1(x)           # Apply Dropout
        x = torch.relu(self.fc2(x))    # Apply ReLU activation function
        x = self.dropout2(x)           # Apply Dropout
        x = self.fc3(x)                # Linear output layer
        x = self.relu(x)               # Apply ReLU activation function
        return x

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.reset_parameters()

# Directory to save models and losses
save_dir = 'saved_models'
os.makedirs(save_dir, exist_ok=True)

# Generate training data
x_train = np.array(cleaned_condition_list1[['Enzyme Concentration', 'Salt Concentration', 'Rotation Speed', 'Temperature']].values)
y_train = np.array(optimized_parameters_listp)
y_train[:,0] = y_train[:,0]*1e8 # to make it easier for regression otherwise bad output

# Convert to PyTorch tensors
x_train_tensor = torch.tensor(x_train, dtype=torch.float32).view(-1, 4)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 2)

# Set up K-Fold Cross-Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)  # 5 folds

# Prepare to collect predictions from each fold
all_predictions = np.zeros_like(y_train)

# Prepare to collect loss values for plotting
all_train_losses = []
all_val_losses = []

fold = 1
for train_index, val_index in kf.split(x_train_tensor):
    # Split the data
    x_train_fold, x_val_fold = x_train_tensor[train_index], x_train_tensor[val_index]
    y_train_fold, y_val_fold = y_train_tensor[train_index], y_train_tensor[val_index]
    
    # Scale the inputs
    input_scaler = MinMaxScaler()
    x_train_fold_np = x_train_fold.numpy()
    x_val_fold_np = x_val_fold.numpy()

    # Fit the scaler on training data and transform both training and validation data
    x_train_fold_scaled = input_scaler.fit_transform(x_train_fold_np)
    x_val_fold_scaled = input_scaler.transform(x_val_fold_np)

    # Convert scaled data back to tensors
    x_train_fold_tensor = torch.tensor(x_train_fold_scaled, dtype=torch.float32)
    x_val_fold_tensor = torch.tensor(x_val_fold_scaled, dtype=torch.float32)
    
    # Initialize and reset model
    model = FFANN()
    model.reset_parameters()
    criterion = nn.MSELoss()         # Mean Squared Error Loss
    optimizer = optim.Adam(model.parameters(), lr=0.01)  # Adam optimizer

    num_epochs = 10000

    # Lists to track loss values for this fold
    train_losses = []
    val_losses = []

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(x_train_fold_tensor)
        loss = criterion(outputs, y_train_fold)
        loss.backward()
        optimizer.step()

        # Track training loss
        train_losses.append(loss.item())
        
        # Validation loss
        model.eval()
        with torch.no_grad():
            val_outputs = model(x_val_fold_tensor)
            val_loss = criterion(val_outputs, y_val_fold)
            val_losses.append(val_loss.item())

    # Save model
    model_path = os.path.join(save_dir, f'model_fold_{fold}.pth')
    torch.save(model.state_dict(), model_path)
    print(f'Saved model for fold {fold} to {model_path}')
    
    # Collect loss values
    all_train_losses.append(train_losses)
    all_val_losses.append(val_losses)
    
    # Evaluate and collect predictions
    model.eval()
    with torch.no_grad():
        # Scale the entire dataset before prediction
        x_train_scaled = input_scaler.transform(x_train)
        x_train_scaled_tensor = torch.tensor(x_train_scaled, dtype=torch.float32)
        # predictions_scaled = model(x_train_scaled_tensor).numpy()
        # predictions = output_scaler.inverse_transform(predictions_scaled)  # Inverse transform to original scale
        predictions = model(x_train_scaled_tensor).numpy()
        all_predictions += predictions
        fold += 1


# Average predictions
all_predictions /= kf.get_n_splits()
cleaned_condition_list1[r'Optimized \alpha_max'] = np.array(optimized_parameters_listp)[:, 0]
cleaned_condition_list1[' Optimized e'] = np.array(optimized_parameters_listp)[:, 1]
cleaned_condition_list1[r'Predicted \alpha_max'] = all_predictions[:, 0]/1e8
cleaned_condition_list1['Predicted e'] = all_predictions[:, 1]

from sklearn.metrics import r2_score, mean_squared_error

# Extract true and predicted values
true_alpha = cleaned_condition_list1[r'Optimized \alpha_max']
pred_alpha = cleaned_condition_list1[r'Predicted \alpha_max']

true_e = cleaned_condition_list1[' Optimized e']
pred_e = cleaned_condition_list1['Predicted e']

# Calculate R² and MSE for alpha_max
r2_alpha = r2_score(true_alpha, pred_alpha)
mse_alpha = mean_squared_error(true_alpha, pred_alpha)

# Calculate R² and MSE for e
r2_e = r2_score(true_e, pred_e)
mse_e = mean_squared_error(true_e, pred_e)

print(f"Alpha_max: R² = {r2_alpha:.4f}, MSE = {mse_alpha:.4e}")
print(f"E:         R² = {r2_e:.4f}, MSE = {mse_e:.4e}")

print(cleaned_condition_list1)
print(cleaned_condition_list1.drop(['Buffer Concentration','Buffer type','Average Turbidity','Turbidity at End','Enzyme type','Salt type'], axis=1))
cleaned_condition_list1.to_excel('output.xlsx', index=False)

# Set the font to Arial and increase font size
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 19,        # Adjust this value to increase or decrease the overall font size
    'axes.titlesize': 20,   # Title font size
    'axes.labelsize': 18,   # X and Y label font size
    'xtick.labelsize': 16,  # X-tick label font size
    'ytick.labelsize': 16,  # Y-tick label font size
    'legend.fontsize': 16,  # Legend font size
})


# Plot loss curves in subplots
fig, axs = plt.subplots(5, 1, figsize=(12, 20), sharex=True)
fig.suptitle('Training and Validation Losses for Each Fold', fontsize=16)

for i in range(5):
    axs[i].plot(all_train_losses[i], label='Training Loss', color='blue')
    axs[i].plot(all_val_losses[i], label='Validation Loss', color='red', linestyle='--')
    axs[i].set_ylabel('Loss')
    axs[i].set_title(f'Fold {i + 1}')
    axs[i].legend()

axs[-1].set_xlabel('Epoch')

plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig('kinetics_Predictions_loss_each_fold.png')

# 8 figures to show the change in alpha and E based on the process conditions
# nominal conditions  C = 5 , S = 1.5, R = 200 , T = 25

# Define the fixed values 
fixed_values = [5, 1.5, 200]  # These remain constant

# Define a range for the 4th input (Temperature)
temperature_range = np.linspace(20, 30, 1000)  # 100 values between 20 and 30 degrees

# Create new_data where the first three inputs are fixed, and the 4th input varies
new_data = np.array([[fixed_values[0], fixed_values[1], fixed_values[2], temp] for temp in temperature_range])

# Scale the new unseen data using the same MinMaxScaler used during training
input_scaler = MinMaxScaler()
input_scaler.fit(x_train)  # Fit the scaler on the original training data

# Transform the new data
new_data_scaled = input_scaler.transform(new_data)

# Convert the scaled new data into PyTorch tensor
new_data_tensor = torch.tensor(new_data_scaled, dtype=torch.float32)

# Prepare to collect predictions from each fold
all_predictions = np.zeros((new_data.shape[0], 2))  # For two output features

# Load each model and make predictions
for fold in range(1, 6):  # 5 folds (adjust if different)
    model = FFANN()  # Initialize the model
    model_path = os.path.join(save_dir, f'model_fold_{fold}.pth')
    model.load_state_dict(torch.load(model_path))  # Load saved model weights
    model.eval()  # Set the model to evaluation mode
    
    # Make predictions on the new data
    with torch.no_grad():
        predictions = model(new_data_tensor).numpy()  # Get predictions
        all_predictions += predictions  # Add predictions from this fold

# Average predictions across all folds
mean_predictions = all_predictions / 5  # Assuming 5-fold cross-validation

# figures for alpha and E 

plt.figure(figsize=(8, 5))
plt.plot(temperature_range, mean_predictions[:, 0] / 1e8, label=r'Predicted $\alpha_{max}$', linewidth=2)
plt.title(r'Effect of Temperature on $\alpha_{max}$ (R=200, C=5, S=1.5)', fontsize=14)
plt.xlabel('Temperature (°C)', fontsize=12)
plt.ylabel(r'Predicted $\alpha_{max}$', fontsize=12)
plt.grid(visible=True, which='both', linestyle='--', linewidth=0.5, color='grey')
plt.tight_layout()
plt.savefig('alpha_predictions_temperature.png', dpi=300)

plt.figure(figsize=(8, 5))
plt.plot(temperature_range, mean_predictions[:, 1], label='Predicted E', color='tab:orange', linewidth=2)
plt.title(r'Effect of Temperature on E (R=200, C=5, S=1.5)', fontsize=14)
plt.xlabel('Temperature (°C)', fontsize=12)
plt.ylabel('Predicted E (units)', fontsize=12)
plt.grid(visible=True, which='both', linestyle='--', linewidth=0.5, color='grey')
plt.tight_layout()
plt.savefig('E_predictions_temperature.png', dpi=300)


# Define the fixed values 
fixed_values = [5, 1.5, 25]  # These remain constant

# Define a range for the 4th input (Temperature)
Rotation_range = np.linspace(0, 300, 1000)  

# Create new_data where the first three inputs are fixed, and the 4th input varies
new_data = np.array([[fixed_values[0], fixed_values[1],  Rot, fixed_values[2]] for Rot in Rotation_range])

# Scale the new unseen data using the same MinMaxScaler used during training
input_scaler = MinMaxScaler()
input_scaler.fit(x_train)  # Fit the scaler on the original training data

# Transform the new data
new_data_scaled = input_scaler.transform(new_data)

# Convert the scaled new data into PyTorch tensor
new_data_tensor = torch.tensor(new_data_scaled, dtype=torch.float32)

# Prepare to collect predictions from each fold
all_predictions = np.zeros((new_data.shape[0], 2))  # For two output features

# Load each model and make predictions
for fold in range(1, 6):  # 5 folds (adjust if different)
    model = FFANN()  # Initialize the model
    model_path = os.path.join(save_dir, f'model_fold_{fold}.pth')
    model.load_state_dict(torch.load(model_path))  # Load saved model weights
    model.eval()  # Set the model to evaluation mode
    
    # Make predictions on the new data
    with torch.no_grad():
        predictions = model(new_data_tensor).numpy()  # Get predictions
        all_predictions += predictions  # Add predictions from this fold

# Average predictions across all folds
mean_predictions = all_predictions / 5  # Assuming 5-fold cross-validation

# Figures for alpha and E vs rotation speed

plt.figure(figsize=(8, 5))
plt.plot(Rotation_range, mean_predictions[:, 0] / 1e8, label=r'Predicted $\alpha_{max}$', linewidth=2)
plt.title(r'Effect of Rotation Speed on $\alpha_{max}$ (C=5, S=1.5, T=25)', fontsize=14)
plt.xlabel('Rotation Speed (rpm)', fontsize=12)
plt.ylabel(r'Predicted $\alpha_{max}$', fontsize=12)
plt.grid(visible=True, which='both', linestyle='--', linewidth=0.5, color='grey')
plt.tight_layout()
plt.savefig('alpha_predictions_rotation.png', dpi=300)

plt.figure(figsize=(8, 5))
plt.plot(Rotation_range, mean_predictions[:, 1], label='Predicted E', color='tab:orange', linewidth=2)
plt.title(r'Effect of Rotation Speed on $E$ (C=5, S=1.5, T=25)', fontsize=14)
plt.xlabel('Rotation Speed (rpm)', fontsize=12)
plt.ylabel('Predicted E (units)', fontsize=12)
plt.grid(visible=True, which='both', linestyle='--', linewidth=0.5, color='grey')
plt.tight_layout()
plt.savefig('E_predictions_rotation.png', dpi=300)

# Define the fixed values
fixed_values = [5, 200, 25]  # C=5, R=200, T=25

# Define a range for salt concentration
Salt_range = np.linspace(1, 2, 1000)

# Create new_data where the first three inputs are fixed, and the 4th input varies
new_data = np.array([[fixed_values[0], salt, fixed_values[1], fixed_values[2]] for salt in Salt_range])

# Scale the new unseen data using the same MinMaxScaler used during training
input_scaler = MinMaxScaler()
input_scaler.fit(x_train)  # Fit the scaler on the original training data

# Transform the new data
new_data_scaled = input_scaler.transform(new_data)

# Convert the scaled new data into PyTorch tensor
new_data_tensor = torch.tensor(new_data_scaled, dtype=torch.float32)

# Prepare to collect predictions from each fold
all_predictions = np.zeros((new_data.shape[0], 2))  # For two output features

# Load each model and make predictions
for fold in range(1, 6):  # 5 folds (adjust if different)
    model = FFANN()  # Initialize the model
    model_path = os.path.join(save_dir, f'model_fold_{fold}.pth')
    model.load_state_dict(torch.load(model_path))  # Load saved model weights
    model.eval()  # Set the model to evaluation mode
    
    # Make predictions on the new data
    with torch.no_grad():
        predictions = model(new_data_tensor).numpy()  # Get predictions
        all_predictions += predictions  # Add predictions from this fold

# Average predictions across all folds
mean_predictions = all_predictions / 5  # Assuming 5-fold cross-validation

# Figures for alpha and E vs salt concentration

plt.figure(figsize=(8, 5))
plt.plot(Salt_range, mean_predictions[:, 0] / 1e8, label=r'Predicted $\alpha_{max}$', linewidth=2)
plt.title(r'Effect of Salt Concentration on $\alpha_{max}$ (C=5, R=200, T=25)', fontsize=14)
plt.xlabel('Salt Concentration (mg/mL)', fontsize=12)
plt.ylabel(r'Predicted $\alpha_{max}$', fontsize=12)
plt.grid(visible=True, which='both', linestyle='--', linewidth=0.5, color='grey')
plt.tight_layout()
plt.savefig('alpha_predictions_salt.png', dpi=300)

plt.figure(figsize=(8, 5))
plt.plot(Salt_range, mean_predictions[:, 1], label='Predicted E', color='tab:orange', linewidth=2)
plt.title(r'Effect of Salt Concentration on $E$ (C=5, R=200, T=25)', fontsize=14)
plt.xlabel('Salt Concentration (mg/mL)', fontsize=12)
plt.ylabel('Predicted E (units)', fontsize=12)
plt.grid(visible=True, which='both', linestyle='--', linewidth=0.5, color='grey')
plt.tight_layout()
plt.savefig('E_predictions_salt.png', dpi=300)

# Define the fixed values
fixed_values = [1.5, 200, 25]  # S=1.5, R=200, T=25

# Define a range for protein concentration
protein_range = np.linspace(2, 10, 1000)

# Create new_data where the first three inputs are fixed, and the 4th input varies
new_data = np.array([[pro, fixed_values[0], fixed_values[1], fixed_values[2]] for pro in protein_range])

# Scale the new unseen data using the same MinMaxScaler used during training
input_scaler = MinMaxScaler()
input_scaler.fit(x_train)  # Fit the scaler on the original training data

# Transform the new data
new_data_scaled = input_scaler.transform(new_data)

# Convert the scaled new data into PyTorch tensor
new_data_tensor = torch.tensor(new_data_scaled, dtype=torch.float32)

# Prepare to collect predictions from each fold
all_predictions = np.zeros((new_data.shape[0], 2))  # For two output features

# Load each model and make predictions
for fold in range(1, 6):  # 5 folds (adjust if different)
    model = FFANN()  # Initialize the model
    model_path = os.path.join(save_dir, f'model_fold_{fold}.pth')
    model.load_state_dict(torch.load(model_path))  # Load saved model weights
    model.eval()  # Set the model to evaluation mode
    
    # Make predictions on the new data
    with torch.no_grad():
        predictions = model(new_data_tensor).numpy()  # Get predictions
        all_predictions += predictions  # Add predictions from this fold

# Average predictions across all folds
mean_predictions = all_predictions / 5  # Assuming 5-fold cross-validation

# Figures for alpha and E vs protein concentration

plt.figure(figsize=(8, 5))
plt.plot(protein_range, mean_predictions[:, 0] / 1e8, label=r'Predicted $\alpha_{max}$', linewidth=2)
plt.title(r'Effect of Protein Concentration on $\alpha_{max}$ (S=1.5, R=200, T=25)', fontsize=14)
plt.xlabel('Protein Concentration (mg/mL)', fontsize=12)
plt.ylabel(r'Predicted $\alpha_{max}$', fontsize=12)
plt.grid(visible=True, which='both', linestyle='--', linewidth=0.5, color='grey')
plt.tight_layout()
plt.savefig('alpha_predictions_protein.png', dpi=300)

plt.figure(figsize=(8, 5))
plt.plot(protein_range, mean_predictions[:, 1], label='Predicted E', color='tab:orange', linewidth=2)
plt.title(r'Effect of Protein Concentration on $E$ (S=1.5, R=200, T=25)', fontsize=14)
plt.xlabel('Protein Concentration (mg/mL)', fontsize=12)
plt.ylabel('Predicted E (units)', fontsize=12)
plt.grid(visible=True, which='both', linestyle='--', linewidth=0.5, color='grey')
plt.tight_layout()
plt.savefig('E_predictions_protein.png', dpi=300)

plt.show()