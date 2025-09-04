# -*- coding: utf-8 -*-
"""
Created on Thu Jan 16 23:03:32 2025

@author: ronay
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from io import BytesIO
from matplotlib.colors import ListedColormap
import gc
import math as math
from scipy.ndimage import gaussian_filter1d

##############################################################################
                          #   Initialising   #
###############################################################################
num_seeds =20

 #All of the relevant values for each seed are added here so that they can be averaged over to reove the influence of outliers
all_ns = [] #Number of rods on a percolating plane
all_ratios = [] #Filled Pixel Ratios
all_N = [] #Rod density on percolating plane
all_sizes = [] #Percolating cluster size
all_phis = [] #area fraction


#a second code was set up due to inconsistent results in R_N_L, but these were useful to have on hand so I kept them
results = {} #Holds {(W, n): List of Booleans True= percolates at this W,n combo, False= does not percolate }
percolation_instances = {}  #Holds {Width : (critical number density, scaled critical number density)}
R_N_L_data = {} #Holds {Width : (Critical Number density, probability of percolating at this combination of Widths, Number density) }

 ##The box widths
initial_n = 300     #Initial number of rods
l = 10    #Length of rods
D = 2    # Width of rods
max_n = 10000000 #A maximum number of rods to create a cap so that too much power isnt used
Widths = np.linspace(400, 1000, 20)
Widths = np.append(Widths, [1100, 1200, 1300])

cmap = plt.get_cmap('gist_rainbow')   #A custom color map had to be made as the given ones often had issues with blending into the background
new_colors = cmap(np.linspace(0, 1, cmap.N))
new_colors[0] = [0, 0, 0, 1]  

for i in range(1, len(new_colors)): 
    if np.mean(new_colors[i][:3]) < 0.2: 
        new_colors[i][:3] = np.minimum(new_colors[i][:3] + 0.5, 1.0)
        
custom_cmap = ListedColormap(new_colors)

def x2y2(x, y, theta):  # Find rod endpoints
    return x + l * np.cos(theta), y + l * np.sin(theta)

def calculate_overflow(xx, yy, W):  # Reflect overflowing rods
    xx = np.where(xx < 0, -xx, np.where(xx > W, 2 * W - xx, xx))
    yy = np.where(yy < 0, -yy, np.where(yy > W, 2 * W - yy, yy))
    return xx, yy

def intersection(lst1, lst2):
    return list(set(lst1).intersection(lst2))

def binary_search_percolation(x_rods, y_rods, theta, W, l, D, n, max_n):
    #A binary search function was added to ensure that the number of rods at percolation wasn't overshot
    min_rods = int(n * 0.8)  # Starting lower bound (1% below percolating value)
    max_rods = int(n*1.01)  # Upper bound slightly over the upper value found earlier, to fix a bug that was found
    final_data = None

    while max_rods - min_rods > 1:
        mid_rods = (max_rods + min_rods) // 2
        # Check percolation at mid_rods count
        percolates, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size ,nr_objects = run_percolation(x_rods[:mid_rods], y_rods[:mid_rods], theta[:mid_rods], W, l, D)
        
        if (mid_rods, W) not in results:
            results[(mid_rods, W)] = []
        results[(mid_rods, W)].append(percolates)
        
        if percolates:
            max_rods = mid_rods  # Narrow down to fewer rods
            final_data = (percolates, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects)
        else:
            min_rods = mid_rods  # Narrow up if percolation hasn't occurred
    if labeled is None or nr_objects == 0: #Checking if the simulation worked
        print(f"No clusters found for W={W}, n={n}")
        return False, None, [], [], None, 0, 0
    else:
        return max_rods,final_data
    
def calculate_R_n_L(results):
    R_n_L_values = {}
    for (n, W), outcomes in results.items():
        R_n_L_values[(n, W)] = np.mean(outcomes)  # Fraction of True values for each combination of W, n

    return R_n_L_values

def calculate_R_N_L(R_n_L_values): #Spanning probability at different values of n, W
    R_N_L = {}
    
    for (n, W), R_n_L in R_n_L_values.items():
        N = n / (W**2)
        lamb = N * (W**2)

        # Log found as there was overflow errors
        log_poisson_factor = n * np.log(lamb) - lamb - math.lgamma(n + 1)

        # Exponentiate to get the actual factor
        poisson_factor = np.exp(log_poisson_factor)

        # Multiply the factor with R_n_L
        contribution = poisson_factor * R_n_L

        # Accumulate the result for the (N, W) pair
        if (N, W) not in R_N_L:
            R_N_L[(N, W)] = 0 
        R_N_L[(N, W)] += contribution

    return R_N_L



def smooth_curve(values, sigma=1):
    return gaussian_filter1d(values, sigma=sigma)



def run_percolation(x_rods, y_rods, theta, W, l, D):
    #This function generates the images of the rods in the box and checks if percolation has occured
    
    #finding the second points of the rods and storing them to be plotted
    x2, y2 = x2y2(x_rods, y_rods, theta)
    xx = np.vstack((x_rods.astype(np.float32), x2.astype(np.float32)))
    yy = np.vstack((y_rods.astype(np.float32), y2.astype(np.float32)))
    x2, y2 = calculate_overflow(xx, yy, W) ##using the overflow function to account for rods that go beyond the boundaries of the box
    


###############################################################################
#              # Plotting the randomly generated rods in the box #            #
###############################################################################

    fig, ax = plt.subplots(figsize=(W/l, W/l)) ##Scaling to reduce computational power
    ax.plot(x2, y2, color='white', linewidth=D)
    plt.xlim(0, W)
    plt.ylim(0, W)

    plt.gca().set_facecolor('black')
    ax.get_xaxis().set_visible(False)  #Everything is removed except the rods as this image will be read later
    ax.get_yaxis().set_visible(False)
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    img = np.array(Image.open(buf).convert('L'), dtype=np.uint8)
    ax.set_aspect('equal')
    #plt.show(fig) #### This line is un-commented to show the black/white image of the rods. Slows the code a LOT
    plt.close(fig)
   
    del buf #
    
    
    labeled, nr_objects = ndimage.label(img > 0.3) #Creating a matrix describing the image above
    del img  # Free memory
    gc.collect()

##############################################################################
#                 # Checking for Percolation #                               #
##############################################################################

    #Lists are generated to show the numbered labels of the clusters that touch the top, bottom, left and right of the box
    touches_left, touches_right, touches_top, touches_bottom = [], [], [], []
    for cluster in range(1, nr_objects + 1):
        region_coords = np.argwhere(labeled == cluster)
        if any(region_coords[:,1] == 1):
            touches_left.append(cluster)
        if any(region_coords[:,1] == labeled.shape[1] - 1):
            touches_right.append(cluster)
        if any(region_coords[:,0] == 1):
            touches_top.append(cluster)
        if any(region_coords[:,0] == labeled.shape[0] - 1):
            touches_bottom.append(cluster)


    #If there are common elements between the top and bottom, or left and right lists then one cluster has crossed the box
    touches_both = intersection(touches_left, touches_right)
    top_bottom = intersection(touches_top, touches_bottom)
    connection_made = len(touches_both) > 0 or len(top_bottom) > 0
    
    if labeled is None or nr_objects == 0: #for bug fixine
        cluster_sizes = np.array([])  # Empty array
        largest_cluster_size = 0
    else:
        cluster_sizes = np.bincount(labeled.ravel())[1:]  # Skip the background (label 0)
        largest_cluster_size = cluster_sizes.max()  # Percolating cluster

        
    del xx, yy  
    gc.collect()
    return connection_made, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects



###############################################################################
#                         #   Main Loop  #                                    #
###############################################################################

#The simulation is run over a number of seeds
def run_simulation(seed, results):
    np.random.seed(seed)
    print(seed)
    n = initial_n
    ns, ratios, Ns, sizes, phis = [], [], [], [], []
    
    for W in Widths:  #For each box width
        connection_made = False #pre-setting that percolation hasnt yet occured
    
        #Creating the random rods in the box
        x_rods = np.random.uniform(0, W, n)   
        y_rods = np.random.uniform(0, W, n)
        theta = np.random.uniform(0, 2 * np.pi, n)
    
        while not connection_made and n < max_n:
            #running the percolation check to see if there is percolation at these values
            connection_made, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects= run_percolation(x_rods, y_rods, theta, W, l, D)
            
            if (n, W) not in results: #This is appended every time an n, w combination is used for the percolation probability
                results[(n, W)] = []
            results[(n, W)].append(connection_made)
            
            if connection_made: 
                #When a cluster percolates across the box
                
                #Gathering the data of the percolating box
                n, final_data = binary_search_percolation(x_rods, y_rods, theta, W, l, D, n, max_n)  
                connection_made, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects = final_data
                
                if labeled is None: ##Added for bug fixing
                    print(f"Skipping W={W}, seed={seed} due to invalid results.")
                    break  # Skip to the next width
                    
                ## Data analysis
                total_pixels = labeled.size  
                non_zero_pixels = np.count_nonzero(labeled) 
                ratio = non_zero_pixels/total_pixels

                
                N = (n/(W**2)) #number density of rods
                ns.append(n) #number of rods
                ratios.append(ratio) #ratio of filled pixels
                Ns.append(N) #^^^
                sizes.append(np.sum(np.isin(labeled, touches_both if touches_both else top_bottom)))#percolating cluster size
                phis.append((n * l * D) / W**2)#area fraction
            
                
                
                #Plotting the clusters that generate the final box
                fig, ax = plt.subplots(figsize=(W/50, W/50))
                ax.set_facecolor('k')
                ax.imshow(labeled, origin='lower', interpolation='nearest', cmap=custom_cmap)
                plt.title('Clustered Rods')
                ax.set_xlabel('Position (pixels)')
                ax.set_ylabel('Position (pixels)')
                

           
                plt.show()
                plt.close(fig)  # Close figure explicitly to free memory
                del fig, ax
                gc.collect()
                
                del x_rods, y_rods, theta  # These are large arrays, need to be deleted
                gc.collect()
                
                del labeled, #
                gc.collect()
                break

            else:    #Incrementing the number of wires in the box so the percolation chck can be run again
                increment = round(0.15 * n)
                x_rods = np.concatenate((x_rods, np.random.uniform(0, W, increment)))
                y_rods = np.concatenate((y_rods, np.random.uniform(0, W, increment)))
                theta = np.concatenate((theta, np.random.uniform(0, 2 * np.pi, increment)))
                n += increment
      
    return ns, ratios, Ns, sizes, phis


for seed in range(num_seeds):
    ns, ratios, Ns, sizes, phis = run_simulation(seed, results)
    all_ns.append(ns) #The values are added to a list that contains all the values across all seeds
    all_ratios.append(ratios)
    all_N.append(Ns)
    all_sizes.append(sizes)
    all_phis.append(phis)
    
    

    for (n, W), percolation_outcomes in results.items(): ## Described in initialisation. This has Booleans to say if each n,W combo percolates
        if W not in percolation_instances:
            percolation_instances[W] = None

        R = np.mean(percolation_outcomes)  # Average percolation outcome

        # Initialising R_N_L_data for W if it doesn't exist
        if W not in R_N_L_data:
            R_N_L_data[W] = []

        # Append (N, R) to R_N_L_data
        R_N_L_data[W].append((n / (W**2), R))

        N = n / (W**2) #number density
        if any(percolation_outcomes):
            if percolation_instances[W] is None or n < percolation_instances[W][0]:
                N_c = N  # Rod density at first percolation
                N_cl2 = N_c * (l**2)  # Multiply by l^2
                percolation_instances[W] = (N_c, N_cl2)
#%%

avg_ns = np.mean(all_ns, axis=0)
std_ns = np.std(all_ns, axis=0)

avg_ratios = np.mean(all_ratios, axis=0)
std_ratios = np.std(all_ratios, axis=0)

avg_N = np.mean(all_N, axis=0)
std_N = np.std(all_N, axis=0)

avg_sizes = np.mean(all_sizes, axis=0)
std_sizes = np.std(all_sizes, axis=0)

avg_phis = np.mean(all_phis, axis=0)
std_phis = np.std(all_phis, axis=0)
#%%
#Runs take a long time so these were added to reduce the number of runs necessary
results_backup = results.copy()
all_ns_backup = all_ns.copy()
all_ratios_backup = all_ratios.copy()
all_N_backup = all_N.copy()
all_sizes_backup = all_sizes.copy()
all_phis_backup = all_phis.copy()
Widths_backup = Widths.copy()
#%%

#This is mainly added so that the whole code doesnt need to be changed in order to add a few values where data is sparse
Widths = np.linspace(72, 390, 15)  
new_results = {}  # To store results for smaller widths
initial_n = 5
# Run simulations for the smaller widths
new_ns, new_ratios, new_N, new_sizes, new_phis = [],[],[],[],[]
for seed in range(num_seeds):
    print(seed)
    ns, ratios, Ns, sizes, phis = run_simulation(seed, results)
    new_ns.append(ns)
    new_ratios.append(ratios)
    new_N.append(Ns)
    new_sizes.append(sizes)
    new_phis.append(phis)

small_R_N_L_data = calculate_R_n_L(new_results)
#%%
# Combine existing and new results if needed
#All the means and standard deviations need to be processed separately due to different sizes
avg_ns = np.mean(all_ns_backup, axis=0)
std_ns = np.std(all_ns_backup, axis=0)
avg_ratios = np.mean(all_ratios_backup, axis=0)
std_ratios = np.std(all_ratios_backup, axis=0)
avg_N = np.mean(all_N_backup, axis=0)
std_N = np.std(all_N_backup, axis=0)
avg_sizes = np.mean(all_sizes_backup, axis=0)
std_sizes = np.std(all_sizes_backup, axis=0)
avg_phis = np.mean(all_phis_backup, axis=0)
std_phis = np.std(all_phis_backup, axis=0)



combined_results = {**results_backup, **new_results}
new_avg_ns = np.mean(new_ns, axis=0)
new_std_ns = np.std(new_ns, axis = 0)
new_avg_N = np.mean(new_N, axis=0)
new_std_N = np.std(new_N, axis = 0)
new_avg_sizes = np.mean(new_sizes, axis=0)
new_std_sizes = np.std(new_sizes, axis = 0)
new_avg_phis = np.mean(new_phis, axis=0)
new_std_phis = np.std(new_phis, axis = 0)
new_avg_ratios = np.mean(new_ratios, axis=0)
new_std_ratios = np.std(new_ratios, axis = 0)


##Appending new results to the old ones
combined_avg_ns = new_avg_ns.tolist() + avg_ns.tolist()
combined_std_ns = (new_std_ns.tolist() + std_ns.tolist())
combined_avg_ratios = new_avg_ratios.tolist() + avg_ratios.tolist()
combined_std_ratios = (new_std_ratios.tolist() + std_ratios.tolist())
combined_avg_N = new_avg_N.tolist() + avg_N.tolist()
combined_std_N = (new_std_N.tolist() + std_N.tolist())
combined_avg_sizes = new_avg_sizes.tolist() + avg_sizes.tolist()
combined_std_sizes = (new_std_sizes.tolist() + std_sizes.tolist())
combined_avg_phis = new_avg_phis.tolist() + avg_phis.tolist()
combined_std_phis = (new_std_phis.tolist() + std_phis.tolist())
combined_Widths = Widths.tolist() + Widths_backup.tolist() 


resolutions = [(W*(100/70))**2 for W in combined_Widths] ##Scaling factor for the ratio of spanning cluster pixels to all pixels. DPI is automatically 100 and the image is scaled by 70
combined_avg_sizes = [combined_avg_sizes[i]/resolutions[i] for i in range(len(resolutions))]
combined_std_sizes = [0.5*combined_std_sizes[i]/resolutions[i] for i in range(len(resolutions))]

W_L = [p / l for p in combined_Widths] #Scaling W with l
filtered_results = {key: value for key, value in results.items() if len(value) > 1} #Using only results that had multiple additions

new_R_N_L_data = {}
for (n, W), percolation_outcomes in filtered_results.items():
    R = np.mean(percolation_outcomes)  # Average percolation outcome
    if W not in new_R_N_L_data:
        new_R_N_L_data[W] = []
    new_R_N_L_data[W].append((n / (W**2), R))


# Plot 1: Rod Density vs Box Width
plt.figure(figsize = (10,6))
plt.errorbar(W_L, combined_avg_N, yerr=combined_std_N, fmt='-o', capsize=5)
plt.xlabel('Grid Width / Rod Length', fontsize = 20)
plt.ylabel('Rod Density at Percolation', fontsize = 20)
plt.title('Rod Density vs Grid Width', fontsize = 20)
plt.grid(True)
plt.show()

# Plot 2: Filled Pixel Ratio vs Grid Width
plt.figure(figsize = (10,6))
plt.errorbar(W_L, combined_avg_ratios, yerr=combined_std_ratios, fmt='-o', capsize=5)
plt.xlabel('Grid Width / Rod Length', fontsize = 20)
plt.ylabel('Filled Pixel Ratio at Percolation', fontsize = 20)
plt.title('Filled Pixel Ratio vs Grid Width', fontsize = 20)
plt.grid(True)
plt.show()

# Plot 3: Cluster Size vs Grid Width
plt.figure(figsize = (10,6))
plt.errorbar(W_L, combined_avg_sizes, yerr=combined_std_sizes, fmt='-o', capsize=5)
plt.xlabel('Grid Width / Rod Length', fontsize = 20)
plt.ylabel('Cluster Size at Percolation', fontsize = 20)
plt.title('Cluster Size vs Grid Width', fontsize = 20)
plt.grid(True)
plt.show()

# Plot R(N, L) for selected widths
selected_W_indices = [0, len(Widths) // 3, 2 * len(Widths) // 3, -1]
selected_Widths = Widths[selected_W_indices]

plt.figure(figsize=(10, 6))
selected_W_indices = [ 20, 30, 41]
selected_Widths = Widths[selected_W_indices]


##Note: a second code was set up to perform this instead because of inconsistent results here
for W in selected_Widths:
    if W in R_N_L_data:
        new_R_N_L_values = new_R_N_L_data[W]
        N_values = []
        R_values = []
        stop_collecting = False  

        for N, R in new_R_N_L_values:
            if R == 1:
                stop_collecting = True
            if not stop_collecting or R == 1:  # Collect only up to the first 1
                N_values.append(N)
                R_values.append(R)

        plt.plot(N_values, R_values, label=f"W = {W:.2f}", marker="o")

plt.xlabel("N (Rod Density)")
plt.ylabel("R(N, L) (Spanning Probability)")
plt.title("Spanning Probability vs Rod Density for Selected Grid Widths")
plt.legend(title="Grid Widths")
plt.grid(True)
plt.show()