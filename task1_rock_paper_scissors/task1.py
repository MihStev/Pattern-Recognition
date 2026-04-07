#%%
import os
from altair import X2
import numpy as np
import matplotlib.pyplot as plt
import skimage as ski
from skimage import morphology, measure
import scipy
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split


# Crop function - crop image to the bounding box of the hand, and invert colors (white to black, black to white)
def crop(imgbin):

    # We find the coordinates of all non-zero pixels (white pixels in the binary image)
    coords = np.argwhere(imgbin > 0)

    if coords.size == 0:
        return imgbin 

    # Extreme coordinates (min i max red/kolona)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    # Crop the image to the bounding box defined by these coords
    cropped_img = imgbin[y_min:y_max+1, x_min:x_max+1]
    # Inverting colors
    cropped_img =  255 - cropped_img
    return cropped_img

# Features function - extracts three features from the cropped image of the hand
def features(img):
    f = np.zeros((3, )) 

    M, N = np.shape(img) 
    if M == 0 or N == 0:
        return f
    
    Cx = round(M/2)
    Cy = round(N/2)
    
    # FEATURE 0: Percent of black pixels in the left and right halves of the image
    left_black = np.sum(img[:, :Cy] == 0)
    right_black = np.sum(img[:, N-Cy:N] == 0)
    total_black = left_black + right_black
    
    f[0] = (left_black / (total_black + 1)) * 100.0

    # FEATURE 1: Aspect Ratio 
    f[1] = M / N

    # FEATURE 2: Extent 
    # How much of the bounding box is filled by the hand
    white_hand = np.sum(img == 0)
    image_area = M * N
    f[2] = (white_hand / image_area) * 100.0

    return f
# plots the features for rock, paper and scissors in a 2D scatter plot
def plot_features(rock_x, rock_y, paper_x, paper_y, scissors_x, scissors_y,
                  xlabel='Feature 1', ylabel='Feature 2'):
    plt.figure(figsize=(8, 6))

    plt.plot(rock_x, rock_y, 'rx', label='Rock')
    plt.plot(paper_x, paper_y, 'gx', label='Paper')
    plt.plot(scissors_x, scissors_y, 'bx', label='Scissors')

    plt.title('Feature Comparison for Rock, Paper, Scissors')

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.show()


def process_image_chroma(image_path):

    img = ski.io.imread(image_path)
    
    img_hsv = ski.color.rgb2hsv(img)
    H, S, V = img_hsv[:, :, 0], img_hsv[:, :, 1], img_hsv[:, :, 2]
    
    # creating a mask
    bg_mask = (H > 0.15) & (H < 0.45) & (S > 0.15) & (V > 0.1)
    
    # inverting the mask to get the hand
    arm_mask = ~bg_mask
    
    # clearing the mask
    arm_mask = morphology.remove_small_objects(arm_mask, max_size=500)
    # filling holes in the mask
    arm_mask = morphology.remove_small_holes(arm_mask, max_size=5000)
    smoothed_mask = morphology.opening(arm_mask, morphology.disk(5))
    smoothed_mask = morphology.closing(smoothed_mask, morphology.disk(5))

    # taking the largest connected component
    labels = measure.label(arm_mask)
    if labels.max() > 0:  
        # looking for the largest cc
        largest_cc_label = np.argmax(np.bincount(labels.flat)[1:]) + 1
        arm_mask = (labels == largest_cc_label)
    
    # mask
    filled = (smoothed_mask * 255).astype(np.uint8)
    cropped = crop(filled)
    return {
        'path': image_path,
        'original': img,
        'bg_mask': bg_mask,
        'filled': cropped,
    }
# Show results function 
def show_results(results):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(results['original'])
    plt.title('Original image')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    
    plt.imshow(results['bg_mask'], cmap='gray')
    plt.title('Background mask (Green)')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(results['filled'], cmap='gray')
    plt.title('Filled and Cropped (Hand)')
    plt.axis('off')

    plt.tight_layout()
    plt.show()
    return
# Main function 
if __name__ == "__main__":
    data_dir_scissors= 'data/Rock_Paper_Scissors/scissors'
    data_dir_rock = 'data/Rock_Paper_Scissors/rock'
    data_dir_paper = 'data/Rock_Paper_Scissors/paper'
    supported_ext = {'.png'}
    scissors = []
    rock = []
    paper = []
    for root, _, files in os.walk(data_dir_scissors):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in supported_ext:
                continue

            full_path = os.path.join(root, fname)
            result = process_image_chroma(full_path)
            pic = result['filled']
            scissors.append(features(pic))
            #show_results(result)

    for root, _, files in os.walk(data_dir_rock):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in supported_ext:
                continue

            full_path = os.path.join(root, fname)
            result = process_image_chroma(full_path)
            pic = result['filled']
            rock.append(features(pic))
            #show_results(result)
    for root, _, files in os.walk(data_dir_paper):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in supported_ext:
                continue

            full_path = os.path.join(root, fname)
            result = process_image_chroma(full_path)
            pic = result['filled']
            paper.append(features(pic))
            #show_results(result)
            
# Convert lists to numpy arrays for easier manipulation
    paper = np.array(paper)
    rock = np.array(rock)
    scissors = np.array(scissors)
    print(paper.shape, rock.shape, scissors.shape)
    plot_features(rock[:,0], rock[:,1], paper[:,0], paper[:,1],
                   scissors[:,0], scissors[:,1], xlabel='Feature 1', ylabel='Feature 2')
    plot_features(rock[:,1], rock[:,2], paper[:,1], paper[:,2],
                   scissors[:,1], scissors[:,2], xlabel='Feature 2', ylabel='Feature 3')
    plot_features(rock[:,0], rock[:,2], paper[:,0], paper[:,2],
                   scissors[:,0], scissors[:,2], xlabel='Feature 1', ylabel='Feature 3')

out_rock = np.zeros(len(rock))
out_paper = np.ones(len(paper))
out_scissors = np.ones(len(scissors))*2

out_data = np.concatenate((rock[:,0:2], paper[:,0:2], scissors[:,0:2]), axis=0)
out_labels = np.concatenate((out_rock, out_paper, out_scissors), axis=0)


X_train, X_test, y_train, y_test = train_test_split(out_data, out_labels, test_size=0.2, random_state=42,stratify=out_labels)
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
print(f"Training set - Rock: {np.sum(y_train==0)}, Paper: {np.sum(y_train==1)}, Scissors: {np.sum(y_train==2)}")
print(f"Test set - Rock: {np.sum(y_test==0)}, Paper: {np.sum(y_test==1)}, Scissors: {np.sum(y_test==2)}")
print(X_train[:5], y_train[:5])

rock_train = X_train[y_train == 0]

paper_train = X_train[y_train == 1]

scissors_train = X_train[y_train == 2]


M1 = np.mean(X_train[y_train == 0], axis=0)
M2 = np.mean(X_train[y_train == 1], axis=0)
M3 = np.mean(X_train[y_train == 2], axis=0)
print(f"Estimation M1: {M1}, Estimation M2: {M2}, Estimation M3: {M3}")
S1 = np.cov(X_train[y_train == 0], rowvar=False)
S2 = np.cov(X_train[y_train == 1], rowvar=False)
S3 = np.cov(X_train[y_train == 2], rowvar=False)

P1 = len(X_train[y_train == 0]) / len(X_train)
P2 = len(X_train[y_train == 1]) / len(X_train)
P3 = len(X_train[y_train == 2]) / len(X_train)


x = np.arange(np.min(X_train[:, 0]) - 1, np.max(X_train[:, 0]) + 1, 0.05) 
y = np.arange(np.min(X_train[:, 1]) - 1, np.max(X_train[:, 1]) + 1, 0.05)

X_grid, Y_grid = np.meshgrid(x, y, indexing='ij')
pos = np.dstack((X_grid, Y_grid))

score0 = P1 * scipy.stats.multivariate_normal.pdf(pos, mean=M1, cov=S1)
score1 = P2 * scipy.stats.multivariate_normal.pdf(pos, mean=M2, cov=S2)
score2 = P3 * scipy.stats.multivariate_normal.pdf(pos, mean=M3, cov=S3)

all_scores = np.dstack((score0, score1, score2))

# argmax returns the index of the maximum score along the last axis
predictions_grid = np.argmax(all_scores, axis=2)

# Visualization of decision boundaries
plt.figure(figsize=(10, 8))
plt.contourf(X_grid, Y_grid, predictions_grid, alpha=0.3, cmap='viridis')
plt.plot(X_train[y_train == 0][:, 0], X_train[y_train == 0][:, 1], 'rx', label='Rock (Train)')
plt.plot(X_train[y_train == 1][:, 0], X_train[y_train == 1][:, 1], 'gx', label='Paper (Train)')
plt.plot(X_train[y_train == 2][:, 0], X_train[y_train == 2][:, 1], 'bx', label='Scissors (Train)')

plt.title("Boundaries of the parametric classifier")
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()
result_predicted = []
for x in X_test:
    probabilities = [P1 * scipy.stats.multivariate_normal.pdf(x, mean=M1, cov=S1), P2 * scipy.stats.multivariate_normal.pdf(x, mean=M2, cov=S2), P3 * scipy.stats.multivariate_normal.pdf(x, mean=M3, cov=S3)]
    result_predicted.append(np.argmax(probabilities))

result_predicted = np.array(result_predicted).reshape(-1, 1)
cm = confusion_matrix(y_test,result_predicted)
ConfusionMatrixDisplay(cm, display_labels=['Rock', 'Paper', 'Scissors']).plot(cmap='Blues')
plt.show()
# accuracy
accuracy = np.trace(cm) / np.sum(cm) *100
print(f"Accuracy of classification is: {accuracy:.2f}%")

#  Choosing two features and two classes 
h1 = np.histogram2d(rock[:,0], rock[:,1], bins=30,  density=True)[0]
h2 = np.histogram2d(scissors[:,0], scissors[:,1], bins=30, density=True)[0]
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
im1 = axs[0].imshow(h1.T, origin='lower', aspect='auto')
axs[0].set_title('Histogram of distribution of rock')
axs[0].set_xlabel('x1')
axs[0].set_ylabel('x2')
fig.colorbar(im1, ax=axs[0])
im2 = axs[1].imshow(h2.T, origin='lower', aspect='auto')
axs[1].set_title('Histogram of distribution of scissors')
axs[1].set_xlabel('x1')
axs[1].set_ylabel('x2') 
fig.colorbar(im2, ax=axs[1])
plt.tight_layout()
plt.show()

print(f"Estimation M1: {M1},\n Estimation S1: {S1}\n")
print(f"Estimation M3: {M3},\n Estimation S3: {S3}\n")
# Projecting the parametric classifier for rock and scissors, using the first two features (x1 and x2)
rock12 = rock[:,0:2]
scissors12 = scissors[:,0:2]

M1_est = np.mean(rock12, axis=0).reshape(2,1)
M2_est = np.mean(scissors12, axis=0).reshape(2,1)

S1_est = np.cov(rock12.T)
S2_est = np.cov(scissors12.T)


s_vals = np.arange(0,1,0.001)

Neps_s = [] 
v0_opt = [] 

for s in s_vals:
    V = np.linalg.inv(s*S1_est + (1-s)*S2_est)@(M2_est-M1_est)
    
    Y1 = V.T@rock12.T
    Y2 = V.T@scissors12.T

    # Concatenate Y1 and Y2, sort them, and flatten to 1D
    Y = np.sort(np.concatenate((Y1,Y2),axis=1))  # Flatten to 1D
    
    N = len(Y1[0]) + len(Y2[0])
    v0 = np.zeros(N-1) # optimal values of v0
    Neps = np.zeros(N-1) # optimal N_epsilon for fixed s 

    for j in range(0, N-1):
        v0[j] = -(Y[0,j] + Y[0,j+1]) / 2
        # Error: Y1 values greater than -v0 (no values in 1. region) + Y2 values less than -v0 (no values in 2. region)
        Neps[j] += np.sum(Y1[0] > -v0[j]) 
        Neps[j] += np.sum(Y2[0] < -v0[j])
    Neps_s.append(np.min(Neps))
    v0_opt.append(v0[np.argmin(Neps)])

# Global minimum for Neps
i = np.argmin(Neps_s)
s_best = s_vals[i]
V = np.linalg.inv(s_best*S1_est + (1-s_best)*S2_est)@(M2_est-M1_est)
V = V.flatten() 
v0 = v0_opt[i] 

xmin = min(np.min(rock12[:,0]), np.min(scissors12[:,0])) - 1
xmax = max(np.max(rock12[:,0]), np.max(scissors12[:,0])) + 1
x1 = np.arange(xmin, xmax, 0.01) 
print(v0)
print(V)
x2 = -(v0+V[0]*x1)/V[1]

plt.figure()
plt.plot(rock12[:, 0], rock12[:, 1], 'rx')
plt.plot(scissors12[:, 0], scissors12[:, 1], 'gx')
plt.plot(x1, x2, 'm')
plt.title('Linear classifier obtained by substitution')
plt.show()


