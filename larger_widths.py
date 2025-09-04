# -*- coding: utf-8 -*-
"""
Created on Mon Jan 13 16:36:31 2025

@author: ronay
"""

#for display purposes 


#For a larger w value
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from io import BytesIO
from matplotlib.colors import ListedColormap
import gc
import math as math
from scipy.ndimage import gaussian_filter1d
import json

##############################################################################
                          #   Initialising   #
###############################################################################
num_seeds =6

 #All of the relevant values for each seed are added here so that they can be averaged over to reove the influence of outliers
all_ns = [] #Number of rods on a percolating plane
all_ratios = [] #Filled Pixel Ratios
all_N = [] #Rod density on percolating plane
all_sizes = [] #Percolating cluster size
all_phis = [] #area fraction
results = {} #for collecting whether or not a specific n, W realisation percolates for calculating R_n,L
percolation_instances = {}  
R_N_L_data = {}

 ##The box widths
initial_n = 800   #1500  #Initial number of rods
l = 10    #Length of rods
D = 2    # Width of rods
max_n = 10000000 #A maximum number of rods to create a cap so that too much power isnt used
Widths =  np.linspace(300, 1000, 10) 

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
    #A binary search function was added to ensure that the number of rods at percolation wasnt overshot
    min_rods = int(n * 0.85)  # Starting lower bound (1% below percolating value)
    max_rods = int(n*1.01)  # Upper bound is the percolating value found earlier
    final_data = None

    while max_rods - min_rods > 1:
        mid_rods = (max_rods + min_rods) // 2
        # Check percolation at mid_rods count
        percolates, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size ,nr_objects = run_percolation(x_rods[:mid_rods], y_rods[:mid_rods], theta[:mid_rods], W, l, D)
        if percolates:
            max_rods = mid_rods  # Narrow down to fewer rods
            final_data = (percolates, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects)
        else:
            min_rods = mid_rods  # Narrow up if percolation hasn't occurred
    if labeled is None or nr_objects == 0:
        print(f"No clusters found for W={W}, n={n}")
        return False, None, [], [], None, 0, 0
    else:
        return max_rods, final_data
    
def calculate_R_n_L(results):
    R_n_L_values = {}
    for (n, W), outcomes in results.items():
        R_n_L_values[(n, W)] = np.mean(outcomes)  # Fraction of True values

    return R_n_L_values

def calculate_R_N_L(R_n_L_values):
    R_N_L = {}
    
    for (n, W), R_n_L in R_n_L_values.items():
        # Calculate N
        N = n / (W**2)
        lamb = N * (W**2)

        # Compute the log of the Poisson factor to avoid overflow
        log_poisson_factor = n * np.log(lamb) - lamb - math.lgamma(n + 1)

        # Exponentiate to get the actual factor
        poisson_factor = np.exp(log_poisson_factor)

        # Multiply the factor with R_n_L
        contribution = poisson_factor * R_n_L

        # Accumulate the result for the (N, W) pair
        if (N, W) not in R_N_L:
            R_N_L[(N, W)] = 0  # Initialize if not already present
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

    fig, ax = plt.subplots(figsize=(W/50, W/50))
    ax.plot(x2, y2, color='white', linewidth=D)
    plt.xlim(0, W)
    plt.ylim(0, W)
    plt.gca().set_facecolor('black')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    img = np.array(Image.open(buf).convert('L'), dtype=np.uint8)
    ax.set_aspect('equal')
    plt.show(fig)
    plt.close(fig)
    # Close the figure to free memory
    del buf 
    
    
    labeled, nr_objects = ndimage.label(img > 0.3)
    del img  # Free memory
    gc.collect()

    #img = np.zeros((int(W), int(W)), dtype=np.uint8)
    #labeled, nr_objects = ndimage.label(img > 0.3)
    
    #del img
    #gc.collect()
##############################################################################
#                 # Checking for Percolation #                               #
##############################################################################

    #Lists are generated to show the numbered labels of the clusters that touch the top, bottom, left and right of the box
    touches_left, touches_right, touches_top, touches_bottom = [], [], [], []
    for cluster in range(1, nr_objects + 1):
        mask = labeled == cluster  # Create a binary mask for the cluster
        region_coords = np.array(np.argwhere(mask))
        if region_coords.size == 0:
            continue
        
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
    
    if labeled is None or nr_objects == 0:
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

#The code is run for a number of seeds so that any outliers can be neutralised
def run_simulation(seed, results):
    np.random.seed(seed)
    print(seed)
    n = initial_n
    ns, ratios, Ns, sizes, phis = [], [], [], [], []
    
    for W in Widths:  #For each box width
        connection_made = False
    
        #Creating the random rods in the box
        x_rods = np.random.uniform(0, W, n)   
        y_rods = np.random.uniform(0, W, n)
        theta = np.random.uniform(0, 2 * np.pi, n)
    
        while not connection_made and n < max_n:
            #running the percolation check to see if there is percolation at these values
            connection_made, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects= run_percolation(x_rods, y_rods, theta, W, l, D)
        
            if connection_made:
                #When a cluster percolates across the box
                
                #Gathering the data of the percolating box
                n, final_data = binary_search_percolation(x_rods, y_rods, theta, W, l, D, n, max_n)  # Refine to exact count
                connection_made, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects = final_data
                
                if labeled is None:
                    print(f"Skipping W={W}, seed={seed} due to invalid results.")
                    break  # Skip to the next width
                    
                
                total_pixels = labeled.size  
                non_zero_pixels = np.count_nonzero(labeled) 
                ratio = non_zero_pixels/total_pixels

                
                N = (n/(W**2))
                ns.append(n)
                ratios.append(ratio)
                Ns.append(N)
                sizes.append(np.sum(np.isin(labeled, touches_both if touches_both else top_bottom)))
                phis.append((n * l * D) / W**2)
            
                
                if (n, W) not in results:
                       results[(n, W)] = []
                       results[(n, W)].append(connection_made)
            
                #Plotting the clusters that generate the final box
                fig, ax = plt.subplots(figsize=(W/50, W/50))
                ax.set_facecolor('k')
                ax.imshow(labeled, interpolation='nearest', cmap=custom_cmap)
                plt.show()
                plt.close(fig)  # Close figure explicitly to free memory
                del fig, ax
                gc.collect()
                
                del x_rods, y_rods, theta  # Free large coordinate arrays
                gc.collect()
                
                del labeled, #mask
                gc.collect()
                break

            else:    #Incrementing the number of wires in the box
                increment = round(0.1 * n)
                x_rods = np.concatenate((x_rods, np.random.uniform(0, W, increment)))
                y_rods = np.concatenate((y_rods, np.random.uniform(0, W, increment)))
                theta = np.concatenate((theta, np.random.uniform(0, 2 * np.pi, increment)))
                n += increment
      
    return ns, ratios, Ns, sizes, phis






new_all_ns, new_all_ratios, new_all_N, new_all_sizes, new_all_phis = [], [], [], [], []
for seed in range(num_seeds):
    ns, ratios, N, sizes, phis = run_simulation(seed, results)  # Use your existing run_simulation function
    new_all_ns.append(ns)
    new_all_ratios.append(ratios)
    new_all_N.append(N)
    new_all_sizes.append(sizes)
    new_all_phis.append(phis)
    for (n, W), percolation_outcomes in results.items():
        if W not in percolation_instances:
            percolation_instances[W] = None
        R = np.mean(percolation_outcomes)  # Average percolation outcome
        if R > 0 or W in R_N_L_data: 
            R_N_L_data.setdefault(W, []).append((n / (W**2), R)) 
    
        R = np.mean(percolation_outcomes)
        N = n/(W**2)
        if any(percolation_outcomes):
            if (percolation_instances[W] is None or n < percolation_instances[W][0]):
                N_c = N  # Rod density at first percolation
                N_cl2 = N_c * (l ** 2)  # Multiply by l^2
                percolation_instances[W] = (N_c, N_cl2) 
        if R > 0 or len(R_N_L_data[W]) > 0:
            R_N_L_data[W].append((N, R))     
# Save new results to a file
output_data = {
    "all_ns": [list(map(int, ns)) for ns in new_all_ns],  # Convert nested numpy ints to Python ints
    "all_ratios": [list(map(float, ratios)) for ratios in new_all_ratios],  # Convert to Python floats
    "all_N": [list(map(float, N)) for N in new_all_N],  # Ensure Python floats
    "all_sizes": [list(map(int, sizes)) for sizes in new_all_sizes],  # Ensure Python ints
    "all_phis": [list(map(float, phis)) for phis in new_all_phis],  # Convert to Python floats
    "R_N_L": {str(W): [[float(n), float(r)] for n, r in R] for W, R in R_N_L_data.items()},  # Convert R_N_L
    "Widths": list(map(int, Widths)),  # Ensure Widths are Python ints
    "parameters": {
        "initial_n": int(initial_n),  # Ensure Python int
        "l": float(l),  # Ensure Python float
        "D": float(D),  # Ensure Python float
        "max_n": int(max_n),  # Ensure Python int
        "num_seeds": int(num_seeds)  # Ensure Python int
    }
}

# Overwrite the JSON file with the new data
json_file = 'large_widths_results.json'
with open(json_file, 'w') as f:
    json.dump(output_data, f, indent=4)

print(f"Results saved to {json_file} and old data overwritten.")