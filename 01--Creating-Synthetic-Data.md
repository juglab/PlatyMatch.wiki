To reproduce Figure  **`4B`** (plot showing **`Matching Accuracy`** in percent vs Increasing **`Gaussian Noise`**) from the **[publication](https://link.springer.com/chapter/10.1007/978-3-030-66415-2_30)**, we used code such as the following:

```python
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from glob import glob

# import in-situ detections
moving_filename = glob('../02_nuclei-detections/02/nuclei.csv') # list
moving_pc=pd.read_csv(moving_filename[0], header=None, delimiter=' ')
moving_detections = moving_pc.to_numpy()[:, 1:4] # xyz
moving_ids = moving_pc.to_numpy()[:, 0]
fixed_detections = moving_detections.copy()



# translate com of simulated live embryo (`fixed`) to origin 
fixed_center = np.mean(fixed_detections, 0)  # 1 x 3 (xyz)
fixed_detections -= fixed_center 

pca = PCA(n_components=3)
pca.fit(fixed_detections)  # 3 x 3 matrix
fixed_rotation_matrix = pca.components_
fixed_detections = np.matmul(fixed_rotation_matrix, fixed_detections.transpose()).transpose()  

# apply a random scaling factor to the simulated live embryo
scale_factor = np.random.uniform(0.5, 2, 1)  
fixed_detections *= scale_factor

# apply a random rotation to the simulated live embryo
x= np.random.randn(3)
x/= np.linalg.norm(x)
y = np.random.rand(3)
y -= y.dot(x) * x
y /= np.linalg.norm(y)
z = np.cross(x, y)
R = np.vstack((x, y, z))
fixed_detections = np.matmul(R, fixed_detections.transpose()).transpose() # N x 3

# apply translation back to its origin center of mass 
fixed_detections += fixed_center
# add individual gaussian noise
for i in range(fixed_detections.shape[0]):
	fixed_detections[i, ...] += np.random.normal(0, 20, 3)
fixed_pc = np.concatenate((moving_ids[:, np.newaxis], fixed_detections), 1)

# shuffle the rows of the detections of the simulated live embryo
np.random.shuffle(fixed_pc)
np.savetxt('simulated.csv', fixed_pc, delimiter=' ', fmt='%1.3f') 
```