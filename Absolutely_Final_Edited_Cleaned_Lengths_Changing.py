# -*- coding: utf-8 -*-
"""
Created on Thu Jan 16 23:31:16 2025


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
from scipy.stats import linregress
import json
from scipy.optimize import curve_fit

##############################################################################
                          #   Initialising   #
###############################################################################
num_seeds = 5



all_ns = [] #Number of rods on a percolating plane
all_ratios = [] #Filled Pixel Ratios
all_N = [] #Rod density on percolating plane
all_sizes = [] #Percolating cluster size
all_phis = [] #area fraction


W = 200##The box width
initial_n = 12    #Initial number of rods
Lengths = np.linspace(10, 1, 40)   #Length of rods
D = 1  # Width of rods
max_n = 20000    #Max rods before a crash    


cmap = plt.get_cmap('gist_rainbow')
new_colors = cmap(np.linspace(0, 1, cmap.N))
new_colors[0] = [0, 0, 0, 1] 

for i in range(1, len(new_colors)): ##Making a colour map for plotting clearly
    if np.mean(new_colors[i][:3]) < 0.2: 
        new_colors[i][:3] = np.minimum(new_colors[i][:3] + 0.5, 1.0)
        
custom_cmap = ListedColormap(new_colors)

ns = []   #Number of rods on a percolating plane
n_w = []  #Rod density on percolating plane
ratios = []  #Filled Pixel Ratios
sizes = []  #Percolating cluster size
phis = [] #area fraction

def power_law_model(aspect_ratio, C, m): #I tried a few models to fit various data sets
    return C * (aspect_ratio **-m)

def pc_model(aspect_ratio, A, B):
    y = (aspect_ratio + (1/aspect_ratio))
    return (A + y) / (B + y)

def nc_model(aspect_ratio, A, B):
    y = (aspect_ratio + (1/aspect_ratio))
    return (A + y) / (B + y)

def asymptotic_model(x, A, B, k):
    return A - B * np.exp(-k * x)

def x2y2(x, y, theta, l):    #Fn for finding the endpoints of the rods
    x2 = x + l * np.cos(theta)
    y2 = y + l * np.sin(theta)
    return x2, y2

def calculate_overflow(xx, yy): #For rods that go beyond the boundaries of the grid
    xx = np.where(xx < 0, -xx, np.where(xx > W, 2 * W - xx, xx))
    yy = np.where(yy < 0, -yy, np.where(yy > W, 2 * W - yy, yy))
    return xx, yy


def intersection(lst1, lst2):
    return list(set(lst1).intersection(lst2))

def binary_search_percolation(x_rods, y_rods, theta, W, l, D, n, max_n): #to find exact n for percolation
    # A binary search function was added to ensure that the number of rods at percolation wasn't overshot
    min_rods = int(n * 0.8)  # Starting lower bound (80% of the initial value)
    max_rods = int(n * 1.11)  # Upper bound is the percolating value found earlier
    final_data = None #Initialising as none when percolation hasnt occured

    while max_rods - min_rods > 1:
        mid_rods = (max_rods + min_rods) // 2
        # Check percolation at mid_rods count
        percolates, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects = run_percolation(
            x_rods[:mid_rods], y_rods[:mid_rods], theta[:mid_rods], W, l, D
        )##Runs the simulation to check if percolation has occured
        
        
    # Return the number of rods at percolation and the final data
    if final_data is None:#Added for bug fixing
        return False, None
    else:
        return max_rods, final_data
  # Exact number for percolation

def smooth_curve(values, sigma=1):
    return gaussian_filter1d(values, sigma=sigma)

def calculate_R_n_L(results):
    R_n_L_values = {}
    for (n, l), outcomes in results.items():
        R_n_L_values[(n, l)] = np.mean(outcomes)  # Fraction of True values

    return R_n_L_values

def calculate_R_N_L(R_n_L_values):
    R_N_L = {}
    
    for (n, l), R_n_L in R_n_L_values.items():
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
        if (N, l) not in R_N_L:
            R_N_L[(N, W)] = 0  # Initialize if not already present
        R_N_L[(N, W)] += contribution

    return R_N_L


def run_percolation(x_rods, y_rods, theta, W, l, D):#Creates the rods on the grid and checks for clusters
    


###############################################################################
#              # Plotting the randomly generated rods in the box #            #
###############################################################################



    x2, y2 = x2y2(x_rods, y_rods, theta, l)   #Finding the endpoints
    xx = np.vstack((x_rods, x2))
    yy = np.vstack((y_rods, y2))
    x2, y2 = calculate_overflow(xx, yy)  #Overflow handling
    
    
    fig, ax = plt.subplots(figsize=(W/20, W/20)) ##Plotting a black/white imafe of random sticks on the board
    ax.plot(x2, y2, color='white', linewidth=D)
    plt.xlim(0, W)
    plt.ylim(0, W)
    plt.gca().set_facecolor('black')
    ax.get_xaxis().set_visible(False)##Removing everything except a black background and the sticks
    ax.get_yaxis().set_visible(False)
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    img = np.array(Image.open(buf).convert('L'), dtype=np.uint8)
    ax.set_aspect('equal')
    #plt.show(fig)   #Uncommenting this line slows things down, but its good for debugging
    plt.close(fig)
    # Close the figure to free memory
    del buf 

    labeled, nr_objects = ndimage.label(img > 0.3)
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
    if labeled is None or nr_objects == 0: #Added to fix a bug
        cluster_sizes = np.array([])  # Empty array
        largest_cluster_size = 0
    else:
        cluster_sizes = np.bincount(labeled.ravel())[1:]  # Skip the background (label 0)
        largest_cluster_size = cluster_sizes.max()  # Percolating cluster

        
    del xx, yy  #Large arrays, delete when theyre not needed anymore
    gc.collect()
    return connection_made, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects

###############################################################################
#                   # Checking for Percolation #                              #
###############################################################################
def run_simulation(seed): ##This runs the run_percolation and processes results from the percolating cluster
    np.random.seed(seed)
    n = initial_n
    ns, ratios, Ns, sizes, phis = [], [], [], [], [] ##Initialise empty lists for data storage
    
    for l in Lengths:
        connection_made = False #Percolation hasnt yet occured
        
        # Generate initial rods
        x_rods = np.random.uniform(0, W, n)   #Creating the random rods in the box
        y_rods = np.random.uniform(0, W, n)
        theta = np.random.uniform(0, 2 * np.pi, n)
        
        while not connection_made and n < max_n: #Continue to run the percolation until percolation has occured, or n maxes out
            connection_made, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects = run_percolation(x_rods, y_rods, theta, W, l, D)
            
            if connection_made: #Percolation has occured
                n, final_data = binary_search_percolation(x_rods, y_rods, theta, W, l, D, n, max_n)   #Goes into a binary search to refine n
                if final_data is None: #added to fix a bug
                    print(f"Warning: No valid final_data for seed={seed}, l={l}, W={W}")
                    break
                
                #data from percolating scenario
                connection_made, labeled, touches_both, top_bottom, cluster_sizes, largest_cluster_size, nr_objects = final_data
                
                if final_data is None or final_data[0] is False: #bug fixing
                    print(f"Binary search failed for W={W}, l={l}. Skipping.")
                    break  # Skip to the next width
           
               #Collecting data from the percolating scenario
                total_pixels = labeled.size  
                non_zero_pixels = np.count_nonzero(labeled) 
                zero_pixels = total_pixels-non_zero_pixels
                ratio = non_zero_pixels/total_pixels
                
                                
                N = (n/(W**2)) #Number density
                ns.append(n) #number of rods
                ratios.append(ratio) #filled pixel ratio
                Ns.append(N) #number density... again
                sizes.append(np.sum(np.isin(labeled, touches_both if touches_both else top_bottom))) #filled pixel size
                phis.append((n * l * D) / W**2) #area fraction 1 rod
                
                
                #Plotting the grid collected into its clusters
                fig, ax = plt.subplots(figsize=(W/30, W/30)) # Mainly added for updates while the code is running
                
                ax.set_facecolor('k')
                ax.imshow(labeled, origin='lower', interpolation='nearest', cmap=custom_cmap)
                plt.show()
                
                del fig, ax
                gc.collect()
                
                del x_rods, y_rods, theta  # Free large coordinate arrays
                gc.collect()
                
                del labeled, #mask
                gc.collect()
                break #Dont continue to increment if percolation has occured

            else:    #Incrementing the number of wires in the box if percolation hasnt occured
                increment = round(0.1 * n)
                x_rods = np.concatenate((x_rods, np.random.uniform(0, W, increment)))
                y_rods = np.concatenate((y_rods, np.random.uniform(0, W, increment)))
                theta = np.concatenate((theta, np.random.uniform(0, 2 * np.pi, increment)))
                n += increment
    return ns, ratios, N, sizes, phis


#### This actually runs thode simulations for a number of seeds
for seed in range(num_seeds):
    print(seed)
    ns, ratios, Ns, sizes, phis = run_simulation(seed)
    all_ns.append(ns) #The lists made in each simulation is added to the collective lists
    all_ratios.append(ratios)
    all_N.append(Ns)
    all_sizes.append(sizes)
    all_phis.append(phis)

    

#%%
##############################################################################
#                     # Data Analysis #                                      #
##############################################################################
avg_ns = np.mean(all_ns, axis=0)
std_ns = np.std(all_ns, axis=0)
avg_ratios = np.mean(all_ratios, axis=0)
std_ratios = np.std(all_ratios, axis=0)
avg_n_w = np.mean(all_N, axis=0)
std_n_w = np.std(all_N, axis=0)
avg_sizes = np.mean(all_sizes, axis=0)
std_sizes = np.std(all_sizes, axis=0)
avg_phis = np.mean(all_phis, axis=0)
std_phis = np.std(all_phis, axis=0)
Nc_values = [(phi_c/(l*D) )for l, phi_c in zip(Lengths, avg_phis)] #Calculating the critical density from area fraction
Nc_l2_values = [Nc*(l**2) for Nc,l in zip(Nc_values, Lengths) ]
Nc_errors = [(std_phi ) / (l * D) for l, std_phi in zip(Lengths, std_phis)]
Nc_l2_errors = [(std_phi * l) / D for l, std_phi in zip(Lengths, std_phis)]




valid_indices = ~np.isnan(avg_phis) & ~np.isinf(avg_phis) & ~np.isnan(Lengths) & ~np.isinf(Lengths) ##This was done for bug fixing
avg_phis = np.array(avg_phis)[valid_indices]
avg_phis = np.array(avg_phis)[valid_indices]
Lengths = np.array(Lengths)[valid_indices]
Nc_values = np.array(Nc_values)[valid_indices]
Nc_errors = np.array(Nc_errors)[valid_indices]


aspect_ratios = [l/D for l in Lengths]
# Fit asymptotic_model for log-log plot
log_lengths = np.log(Lengths)
log_avg_phis = np.log(avg_phis)
slope, intercept, r_value, p_value, std_err = linregress(log_lengths, log_avg_phis) ###Fitting to the linear of the loglog. I think there were errors in log fitting. This was done early


popt, pcov = curve_fit(power_law_model, aspect_ratios, Nc_values, p0=[0.1, 1])##I tried a few models to fit to my data
C_fit, m_fit = popt
fit_errors = np.sqrt(np.diag(pcov))

# Generate fit line
aspect_ratios_fit = np.linspace(min(aspect_ratios), max(aspect_ratios), 500)
Nc_fit = nc_model(aspect_ratios_fit, *popt)


###############################################################################
#                     #  Plotting #                                           #
###############################################################################

#Plot 1:Area fraction vs Aspect Ratios
plt.errorbar(aspect_ratios, avg_phis, yerr=std_phis, fmt='o', color = 'blue', label='Data', capsize=2)
plt.xlabel('Aspect Ratios ($l/D$)', fontsize = 20)
plt.ylabel('Critical Area Fraction ($\phi _c$)', fontsize = 20)
plt.title('Critical Area Fraction Dependence on Aspect Ratio', fontsize = 20)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Plot 2: Log-Log Plot of Area Fraction vs Aspect Ratios with Error Bars
plt.errorbar(Lengths, avg_phis, yerr=std_phis, fmt='o', capsize=4, label='Simulation Data', color='blue')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Aspect Ratios (l/D)', fontsize = 20)
plt.ylabel('Critical Area Fraction $\phi _c$', fontsize = 20)
plt.title('Log-Log Plot: Area Fraction vs Aspect Ratios', fontsize = 20)
plt.grid(True, linestyle='--', alpha=0.7)
#plt.legend(fontsize=10)
plt.tight_layout()
plt.show()

# Plot 3: Log-Log Plot with Linear Fit
plt.errorbar(log_lengths, log_avg_phis, yerr=std_phis / avg_phis, fmt='o', capsize=4, label='Log-Transformed Data', color='purple')
plt.plot(log_lengths, slope * log_lengths + intercept, 'r--', label=f'Linear Fit: y={slope:.2f}x + {intercept:.2f}')
plt.xlabel('log(Aspect Ratios)', fontsize = 20)
plt.ylabel('log(Critical Area Fraction)', fontsize = 20)
plt.title('Linear Fit in Log-Log Space', fontsize = 20)
plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

plt.errorbar(aspect_ratios, Nc_values, yerr=Nc_errors, fmt='o', capsize=4, label='Simulation Data')
plt.plot(aspect_ratios_fit, Nc_fit, label = 'Empirical Fit $N_c = {')
#plt.plot(aspect_ratios_fit, Nc_fit, 'r--', label=f'Fit: $N_c = \\frac{{A + x}}{{B + x}}$\n$A={A_fit:.4f} \\pm {fit_errors[0]:.4f}$\n$B={B_fit:.4f} \\pm {fit_errors[1]:.4f}$')
plt.xlabel('Aspect Ratios ($l/D$)', fontsize = 20)
plt.ylabel('Critical Density ($N_c$)', fontsize = 20)
plt.title('Critical Density vs Aspect Ratios', fontsize = 20)
plt.grid(True, linestyle='--', alpha=0.7)
#plt.legend(fontsize=10)
plt.tight_layout()
plt.show()

plt.errorbar(aspect_ratios, Nc_values, yerr=Nc_errors, fmt='o', capsize=4, label='Simulation Data')
#plt.plot(aspect_ratios_fit, Nc_fit, 'r--', label=f'Fit: $N_c = \\frac{{A + x}}{{B + x}}$\n$A={A_fit:.4f} \\pm {fit_errors[0]:.4f}$\n$B={B_fit:.4f} \\pm {fit_errors[1]:.4f}$')
plt.xlabel('Aspect Ratios ($l/D$)', fontsize = 20)
plt.ylabel('Critical Density ($N_c$)', fontsize = 20)
plt.title('Critical Density vs Aspect Ratios', fontsize = 20)
plt.xscale('log')
plt.yscale('log')
plt.grid(True, linestyle='--', alpha=0.7)
#plt.legend(fontsize=10)
plt.tight_layout()
plt.show()

plt.errorbar(Lengths, Nc_l2_values, yerr=Nc_l2_errors, fmt='o', capsize=4, label='$N_c l^2$', color='red')
#plt.axhline(5.63726, color='black', linestyle='--', label='Theoretical $N_c l^2$')
plt.xlabel('Aspect Ratios ($l/D$)', fontsize=20)
plt.ylabel('$N_c l^2$', fontsize=20)
plt.title('Normalized Critical Density ($N_c l^2$) vs Aspect Ratios', fontsize=20)
plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

plt.errorbar(ns, avg_phis, yerr = std_phis, capsize = 4, fmt = 'o')
plt.xlabel('Critical Rod Number Density (N/L at percolation)', fontsize = 20)
plt.ylabel('Critical Area Fraction $\phi_c$')
plt.title('Divergence between Critical Area Fraction and Number Density', fontsize = 20)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()