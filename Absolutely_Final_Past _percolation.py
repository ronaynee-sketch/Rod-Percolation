# -*- coding: utf-8 -*-
"""
Created on Fri Jan 17 00:02:07 2025

@author: ronay
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from io import BytesIO
from matplotlib.colors import ListedColormap

################################################################################
#                          # Initialising #                                    #
################################################################################
num_seeds = 20#Number of seeds

initial_N = 5000 
max_n = 100000
W = 500 #Grid Width
l = 5 #Rod Length
D = 0.5 #Rod Diameter

#Lists to hold all data across all seeds 
area_fracs_all = []  #Area fraction    
avg_sizes_all = [] #Cluster Size
perc_sizes_all = []   #Percolating Cluster Size    
num_clusters_all = [] #Number of Clusters
N_cls = [] #N_{c}*l^2
ratios_all = []    #Filled pixel ratio
Perc_ars = []  #Percolating aspect ratio
perc_ratios = [] # Filled pixel ratio at percolation


cmap = plt.get_cmap('gist_rainbow') #Creating a colormap for plotting
new_colors = cmap(np.linspace(0, 1, cmap.N))
new_colors[0] = [0, 0, 0, 1] 

for i in range(1, len(new_colors)): 
    if np.mean(new_colors[i][:3]) < 0.2: 
        new_colors[i][:3] = np.minimum(new_colors[i][:3] + 0.5, 1.0)
        
custom_cmap = ListedColormap(new_colors)



def pad_list(lst, length): #
    return lst + [np.nan] * (length - len(lst))

def x2y2(x, y, theta, l):    #Fn for finding the endpoints of the rods
    x2 = x + l * np.cos(theta)
    y2 = y + l * np.sin(theta)
    return x2, y2

def calculate_overflow(xx, yy):   #Reflecting overflowing rods onto the opposite side of the box
    # Handling X-axis overflow
    if np.any(xx < 0) or np.any(xx > W):
        for i in range(len(xx)):
            if any(xx[i]) < 0:
                # Rod crosses the left boundary, bounce it back
                xx[i] = -xx[i]  # Reflect
            elif any(xx[i]) > W:
                # Rod crosses the right boundary, bounce it back
                xx[i] = 2*W - xx[i]  # Reflect from the right

    # Handling Y-axis overflow
    if np.any(yy < 0) or np.any(yy > W):
        for i in range(len(yy)):
            if any(yy[i]) < 0:
                # Rod crosses the bottom boundary, bounce it back
                yy[i] = -yy[i]  # Reflect
            elif any(yy[i]) > W:
                # Rod crosses the top boundary, bounce it back
                yy[i] = 2*W - yy[i]  # Reflect from the top
    
    return xx, yy

def intersection(lst1, lst2):
    return list(set(lst1).intersection(lst2))


max_length = 0

for Seed in range(0, num_seeds):
    N = initial_N
    first_percolation = False #Hasnt yet percolated
    
    avg_sizes = [] #Lists for local variables in this seed
    perc_sizes = []
    Ns = []
    non_percolating_sizes = []
    num_clusters = []
    area_fracs = []
    ratios = []
    
    # Initialize rods outside the while loop
    x_rods = np.random.uniform(0, W, initial_N)
    y_rods = np.random.uniform(0, W, initial_N)
    theta = np.random.uniform(0, 2 * np.pi, initial_N)

    while N <= max_n: #This doesnt stop at percolation, just when n > max_n
        x2, y2 = x2y2(x_rods, y_rods, theta, l)
        xx, yy = calculate_overflow(np.vstack((x_rods, x2)), np.vstack((y_rods, y2)))

        fig, ax = plt.subplots(figsize=(W/30, W/30)) #Plotting the black/white image of rods on the board
        ax.plot(xx, yy, color='white', linewidth=D)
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
        plt.show(fig) #Uncomment to see black/white image, but very computationally wasteful
        
        labeled, nr_objects = ndimage.label(img > 0.3) #labeled is the matrix representing the image above, sorted into clusters
        
        
        #Checking for percolation. If an object touches both left and right, or top and bottom, percolation has occured
        touches_left, touches_right, touches_top, touches_bottom = [], [], [], []
        cluster_sizes = []
        for cluster in range(1, nr_objects + 1):
            region_coords = np.argwhere(labeled == cluster)
            cluster_sizes.append(len(region_coords))
            if any(region_coords[:,1] == 1):
                touches_left.append(cluster)
            if any(region_coords[:,1] == labeled.shape[1] - 1):
                touches_right.append(cluster)
            if any(region_coords[:,0] == 1):
                touches_top.append(cluster)
            if any(region_coords[:,0] == labeled.shape[0] - 1):
                touches_bottom.append(cluster)
                
        touches_both = intersection(touches_left, touches_right)
        top_bottom = intersection(touches_top, touches_bottom)
        connection_made = len(touches_both) > 0 or len(top_bottom) > 0
        
        
        
        area_fraction = (N * l * D) / W**2
        area_fracs.append(area_fraction)
        
        total_pixels = labeled.size  
        non_zero_pixels = np.count_nonzero(labeled) 
        zero_pixels = total_pixels-non_zero_pixels
        ratio = non_zero_pixels/total_pixels
        
        if connection_made and not first_percolation: #Just holding data from percolating scenatio
            Perc_ars.append((N * l * D) / W**2)
            N_cl = (N/W**2)*((l**2)/D)
            perc_ratios.append(ratio)
            N_cls.append(N_cl)
            first_percolation = True
        
        avg_cluster = sum(cluster_sizes) / len(cluster_sizes) #average cluster size
        perc_sizes.append(np.sum(np.isin(labeled, touches_both if touches_both else top_bottom)))
        num_clusters.append(nr_objects)
        avg_sizes.append(avg_cluster)
        Ns.append(N)
        ratios.append(ratio)
        
        increment = int(np.ceil(0.03 * N)) #rounding up to next n to increment
        new_x_rods = np.random.uniform(0, W, increment)
        new_y_rods = np.random.uniform(0, W, increment)
        new_theta = np.random.uniform(0, 2 * np.pi, increment)
        x_rods = np.concatenate((x_rods, new_x_rods)) #Adding new rods to the board
        y_rods = np.concatenate((y_rods, new_y_rods))
        theta = np.concatenate((theta, new_theta))
        N += increment
        
    max_length = max(max_length, len(area_fracs))
    
    area_fracs_all.append(area_fracs)   
    avg_sizes_all.append(avg_sizes)        
    perc_sizes_all.append(perc_sizes)       
    num_clusters_all.append(num_clusters) 
    ratios_all.append(ratios)   


# Data analysis
area_fracs_all = np.array([pad_list(lst, max_length) for lst in area_fracs_all])
avg_sizes_all = np.array([pad_list(lst, max_length) for lst in avg_sizes_all])
perc_sizes_all = np.array([pad_list(lst, max_length) for lst in perc_sizes_all])
num_clusters_all = np.array([pad_list(lst, max_length) for lst in num_clusters_all]) 
ratios_all = np.array([pad_list(lst, max_length) for lst in ratios_all]) 

area_fracs_all = [n/D for n in area_fracs_all]
avg_N_cl = np.mean(N_cls)
print("N_c l^2 value is " , avg_N_cl)



area_fracs_mean = np.nanmean(area_fracs_all, axis=0)
avg_sizes_mean = np.nanmean(avg_sizes_all, axis=0)
perc_sizes_mean = np.nanmean(perc_sizes_all, axis=0)
num_clusters_mean = np.nanmean(num_clusters_all, axis=0)
area_fracs_std = np.nanstd(area_fracs_all, axis=0)
avg_sizes_std = np.nanstd(avg_sizes_all, axis=0)
perc_sizes_std = np.nanstd(perc_sizes_all, axis=0)
num_clusters_std = np.nanstd(num_clusters_all, axis=0)
ratios_mean = np.nanmean(ratios_all, axis=0)
ratios_std = np.nanstd(ratios_all, axis=0)
#%%

avg_N_cl = np.mean(N_cls)
std_N_cl = np.std(N_cls, ddof=1)


avg_perc_ar = (np.mean(Perc_ars)/D)
std_perc_ar = np.std(Perc_ars, ddof=1)  # Sample standard deviation (ddof=1)
sem_perc_ar = std_perc_ar / np.sqrt(len(Perc_ars))
N_cl_percs = avg_perc_ar*l/D
error_N_cl_percs = sem_perc_ar *l/D

avg_perc_ratios = np.mean(perc_ratios)
std_perc_ratio = np.std(perc_ratios, ddof=1)  # Sample standard deviation
sem_perc_ratio = std_perc_ratio / np.sqrt(len(perc_ratios))  # Standard Error of Mean
N_cl_ratios = avg_perc_ratios*l/D
error_N_cl_ratios = sem_perc_ratio*l/D


sem_N_cl = std_N_cl / np.sqrt(len(N_cls))
print(f"Mean N_cl (avg_N_cl): {avg_N_cl}")
print(f"Standard Deviation of N_cl: {std_N_cl}")
print(f"Standard Error of Mean N_cl (SEM): {sem_N_cl}")

# Plot 1: Average Cluster Size with error bars
plt.errorbar(area_fracs_mean, avg_sizes_mean, xerr=area_fracs_std, yerr=avg_sizes_std, fmt='.', capsize=5)
plt.axvline(x=avg_perc_ar, color='red', linestyle='--', linewidth=1, label="Average First Percolation")
plt.xlabel('Rod Density (Area Fraction)')
plt.ylabel('Mean Cluster Size (Pixels)')
plt.title("Mean Cluster Growth with Increasing Rod Density")
plt.legend()
plt.show()

plt.errorbar(ratios_mean, avg_sizes_mean, xerr=ratios_std, yerr=avg_sizes_std, fmt='.', capsize=5)
plt.axvline(x=avg_perc_ratios, color='red', linestyle='--', linewidth=1, label="Average First Percolation")
plt.xlabel('Fraction of Pixels filled with Rods')
plt.ylabel('Mean Cluster Size (Pixels)')
plt.title("Mean Cluster Size vs Filled Area Ratio")
plt.legend()
plt.show()

# Plot 2: Percolating Cluster Size with error bars
plt.errorbar(area_fracs_mean, perc_sizes_mean, xerr=area_fracs_std, yerr=perc_sizes_std, fmt='.', capsize=5)
plt.axvline(x=avg_perc_ar, color='red', linestyle='--', linewidth=1, label="Average First Percolation")

plt.xlabel('Rod Density (Area Fraction)')
plt.ylabel('Percolating Cluster Size (Pixels)')
plt.title("Percolation Cluster Growth with Rod Density")
plt.legend()
plt.show()

plt.errorbar(ratios_mean, perc_sizes_mean, xerr=ratios_std, yerr=perc_sizes_std, fmt='.', capsize=5)
plt.axvline(x=avg_perc_ratios, color='red', linestyle='--', linewidth=1, label="Average First Percolation")

plt.xlabel('Fraction of Pixels filled with Rods')
plt.ylabel('Percolating Cluster Size (pixels)')
plt.title("Percolating Cluster Size vs Area Fraction in Pixels")
plt.legend()
plt.show()

# Plot 3: Number of Clusters with error bars
plt.errorbar(area_fracs_mean, num_clusters_mean, xerr=area_fracs_std, yerr=num_clusters_std, fmt='.', capsize=5)
plt.axvline(x=avg_perc_ar, color='red', linestyle='--', linewidth=1, label="Average First Percolation")
plt.xlim(0, 1)
plt.xlabel('Rod Density (Area Fraction)')
plt.ylabel('Number of Clusters Detected')
plt.title("Cluster Count Variation with Rod Density")
plt.show()

plt.errorbar(ratios_mean, num_clusters_mean, xerr=ratios_std, yerr=num_clusters_std, fmt='.', capsize=5)
plt.axvline(x=avg_perc_ratios, color='red', linestyle='--', linewidth=1, label="Average First Percolation")
plt.xlim(0, 0.7 )
plt.xlabel('Fraction of Pixels filled with Rods')
plt.ylabel('Number of Clusters Detected')
plt.title("Cluster Count Variation vs Filled Area Ratio")
plt.show()