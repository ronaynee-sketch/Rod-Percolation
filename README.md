# Overview
This project explores rod percolation in two-dimensional systems. Rods are placed randomly on a grid, and the simulation analyses the critical point at which enough rods are present to form a spanning cluster that connects opposite edges of the system.

## How It's Made
Tech Used: Python, Numpy, Scipy
A blank LxL grid is made, and the dimensions of the rods are initialised. A number of (x,y) coordinates are then generated between (0,L). The same number of angles between (0, 2 $\pi$) are also generated all using numpy.random.
An image of this grid with the placed rods is then generated, and analysed using scipy.ndimage.label to label the clusters of rods on the grid. After this, a list of the rods touching the left, right, top and bottom edges of the grid is made.
If there is a common cluster that touvhes both the top and bottom, or left and right edges of the grid, then percolation has occured. 
If there is no common clusters then the number of rods increases by 10% and the simulation is run again
A binary search function is run between the first instance where percolation occurs and the previous highest non-percolating number of rods in the grid to find the exact number of rods needed to create a percolating cluster
Once the critical threshold is found the simulation is repeated for larger grid sizes.
Each simulation is run over 5 seeds

# Optimizations
A line is commented out that will produce and print the image of the grid as it changes the number of rods, as producing this image slows down the project tremendously, however for tracking purposes it can be uncommented.



