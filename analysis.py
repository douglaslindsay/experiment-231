import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

RED_DISTANCE = 0.849  # Distance for red light in meters
GREEN_DISTANCE = 1.042  # Distance for green light in meters

RED_WAVELENGTH = 650e-9  # Wavelength for red light in meters
GREEN_WAVELENGTH = 532e-9  # Wavelength for green light in meters

def load_data(file_path, distance):
    df = pd.read_csv(file_path, skiprows=10, names=['Position', 'Intensity'])
    pos = df['Position']
    int_exp = df['Intensity']

    pos_scaled = pos * 5.474e-6 * 11.57 # spatial resolution, and then a correction factor
    max_pos = np.where(int_exp == int_exp.max())[0][0]
    angle = np.arctan((pos_scaled - pos_scaled[max_pos]) / distance)

    return angle, int_exp

def diffract(theta,w,s,N,lmbda): # calculate the diffraction pattern
    k = 2 * np.pi / lmbda
    u = k * w * np.sin(theta) / 2
    v = k * s * np.sin(theta) / 2
    # account for the not-being-defined at 0 by setting the output to w**2 * N**2
    output = np.where(u == 0, w**2 * N**2, w**2*(np.sin(u)/u * np.sin(N*v) / np.sin(v))**2)
    return output

# # Photodetector slit width tests
angle_0_1mm, int_exp_0_1mm = load_data('1 Photodetector Slit Width Tests/0_1mm.txt', RED_DISTANCE)
angle_0_2mm, int_exp_0_2mm = load_data('1 Photodetector Slit Width Tests/0_2mm.txt', RED_DISTANCE)
angle_0_3mm, int_exp_0_3mm = load_data('1 Photodetector Slit Width Tests/0_3mm.txt', RED_DISTANCE)
angle_0_5mm, int_exp_0_5mm = load_data('1 Photodetector Slit Width Tests/0_5mm.txt', RED_DISTANCE)
angle_1_0mm, int_exp_1_0mm = load_data('1 Photodetector Slit Width Tests/1_0mm.txt', RED_DISTANCE)
angle_1_5mm, int_exp_1_5mm = load_data('1 Photodetector Slit Width Tests/1_5mm.txt', RED_DISTANCE)

# # Normalize the intensity data so all their max values are the same
int_exp_0_1mm /= int_exp_0_1mm.max()
int_exp_0_2mm /= int_exp_0_2mm.max()
int_exp_0_3mm /= int_exp_0_3mm.max()
int_exp_0_5mm /= int_exp_0_5mm.max()
int_exp_1_0mm /= int_exp_1_0mm.max()
int_exp_1_5mm /= int_exp_1_5mm.max()

# # Plotting the results
plt.figure()
plt.plot(angle_0_1mm, int_exp_0_1mm, label='0.1 mm')
plt.plot(angle_0_2mm, int_exp_0_2mm, label='0.2 mm')
plt.plot(angle_0_3mm, int_exp_0_3mm, label='0.3 mm')
plt.plot(angle_0_5mm, int_exp_0_5mm, label='0.5 mm')
plt.plot(angle_1_0mm, int_exp_1_0mm, label='1.0 mm')
plt.plot(angle_1_5mm, int_exp_1_5mm, label='1.5 mm')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.legend()
plt.title('Photodetector Slit Width Tests')
plt.show()

# Load different slit widths data
angle_green_0_08mm, int_exp_green_0_08mm = load_data('2 Different Slit Widths/green 0_08mm.txt', GREEN_DISTANCE)
angle_green_0_16mm, int_exp_green_0_16mm = load_data('2 Different Slit Widths/green 0_16mm.txt', GREEN_DISTANCE)
angle_red_0_08mm, int_exp_red_0_08mm = load_data('2 Different Slit Widths/red 0_08mm.txt', RED_DISTANCE)
angle_red_0_16mm, int_exp_red_0_16mm = load_data('2 Different Slit Widths/red 0_16mm.txt', RED_DISTANCE)

# Plot the green slit widths from -0.002 to 0.002 radians
plt.figure()
plt.plot(angle_green_0_08mm, int_exp_green_0_08mm, label='Green 0.08 mm')
plt.plot(angle_green_0_16mm, int_exp_green_0_16mm, label='Green 0.16 mm')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Green Measured Data (Corrected)')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()

# Plot the theoretical diffraction patterns for both green slit widths
w_green_08 = 0.08e-3
w_green_16 = 0.16e-3
s = 1 # does not matter for the single slit diffraction pattern
N = 1  # single slit
plt.figure()
theta = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta, diffract(theta, w_green_08, s, N, GREEN_WAVELENGTH), label='Theoretical Green 0.08 mm') 
plt.plot(theta, diffract(theta, w_green_16, s, N, GREEN_WAVELENGTH), label='Theoretical Green 0.16 mm')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.legend()
plt.title('Theoretical Diffraction Patterns for Green Slit Widths')
plt.xlim(-0.02, 0.02)
plt.show()

# Plot the measured data for the 0.08mm slit width next to the theoretical green diffraction pattern
plt.figure()
plt.plot(angle_green_0_08mm, int_exp_green_0_08mm, color='green', label='Measured Green 0.08 mm')
w_green_08 = 0.08e-3
s = 1  # does not matter for the single slit diffraction pattern
N = 1  # single slit
scale = np.max(int_exp_green_0_08mm)/(N*w_green_08)**2
theta = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta, scale*diffract(theta, w_green_08, s, N, GREEN_WAVELENGTH), color='green', linestyle='--', label='Theoretical Green 0.08 mm')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Measured vs Theoretical Diffraction Pattern for Green 0.08 mm')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()

# Plot the measured data for the 0.16mm slit width next to the theoretical green diffraction pattern
plt.figure()
plt.plot(angle_green_0_16mm, int_exp_green_0_16mm, color='green', label='Measured Green 0.16 mm')
w_green_16 = 0.16e-3
s = 1  # does not matter for the single slit diffraction pattern
N = 1  # single slit
scale = np.max(int_exp_green_0_16mm)/(N*w_green_16)**2
theta = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta, scale*diffract(theta, w_green_16, s, N, GREEN_WAVELENGTH), color='green', linestyle='--', label='Theoretical Green 0.16 mm')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Measured vs Theoretical Diffraction Pattern for Green 0.16 mm')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()

# Plot the measured data for the 0.08mm slit width next to the theoretical red diffraction pattern
plt.figure()
plt.plot(angle_red_0_08mm, int_exp_red_0_08mm, color='red', label='Measured Red 0.08 mm')
w_red_08 = 0.08e-3
s = 1  # does not matter for the single slit diffraction pattern
N = 1  # single slit
scale = np.max(int_exp_red_0_08mm)/(N*w_red_08)**2
theta_red = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta_red, scale*diffract(theta_red, w_red_08, s, N, RED_WAVELENGTH), color='red', linestyle='--', label='Theoretical Red 0.08 mm')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Measured vs Theoretical Diffraction Pattern for Red 0.08 mm')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()

# Plot the measured data for the 0.16mm slit width next to the theoretical red diffraction pattern
plt.figure()
plt.plot(angle_red_0_16mm-0.0008, int_exp_red_0_16mm/3.5, color='red', label='Measured Red 0.16 mm') # the plateau messed up the plot so some manual tweaks are necessary
w_red_16 = 0.16e-3
s = 1  # does not matter for the single slit diffraction pattern
N = 1  # single slit
scale = np.max(int_exp_red_0_16mm)/(N*w_red_16)**2
theta_red = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta_red, scale*diffract(theta_red, w_red_16, s, N, RED_WAVELENGTH), color='red', linestyle='--', label='Theoretical Red 0.16 mm')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Measured vs Theoretical Diffraction Pattern for Red 0.16 mm')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()

# Plot the measured data for both the 0.08mm and 0.16mm slit widths together, and their theoretical diffraction patterns
plt.figure()
plt.plot(angle_red_0_08mm, int_exp_red_0_08mm, color='red', label='Measured Red 0.08 mm')
plt.plot(angle_red_0_16mm-0.0008, int_exp_red_0_16mm, color='orange', label='Measured Red 0.16 mm') # the plateau messed up the plot so some manual tweaks are necessary
w_red_08 = 0.08e-3
w_red_16 = 0.16e-3
s = 1  # does not matter for the single slit diffraction pattern
N = 1  # single slit
scale_08 = np.max(int_exp_red_0_08mm)/(N*w_red_08)**2
scale_16 = np.max(int_exp_red_0_16mm)/(N*w_red_16)**2
theta_red = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta_red, scale_08*diffract(theta_red, w_red_08, s, N, RED_WAVELENGTH), color='red', linestyle='--', label='Theoretical Red 0.08 mm')
plt.plot(theta_red, scale_16*diffract(theta_red, w_red_16, s, N, RED_WAVELENGTH)*3.5, color='orange', linestyle='--', label='Theoretical Red 0.16 mm')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Measured vs Theoretical Diffraction Patterns for Red Slit Widths')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()

# Load varying slit widths data
angle_0_04mm_0_25mm_apart, int_0_04mm_0_25mm_apart = load_data('3 Red Multiple Slits/0_04mm 0_25mm apart.txt', RED_DISTANCE)
angle_0_04mm_0_50mm_apart, int_0_04mm_0_50mm_apart = load_data('3 Red Multiple Slits/0_04mm 0_50mm apart.txt', RED_DISTANCE)
angle_0_08mm_0_25mm_apart, int_0_08mm_0_25mm_apart = load_data('3 Red Multiple Slits/0_08mm 0_25mm apart.txt', RED_DISTANCE)
angle_0_08mm_0_50mm_apart, int_0_08mm_0_50mm_apart = load_data('3 Red Multiple Slits/0_08mm 0_50mm apart.txt', RED_DISTANCE)

# Plot red 0.04mm slit width, 0.25mm apart, and compare with theoretical
plt.figure()
plt.plot(angle_0_04mm_0_25mm_apart, int_0_04mm_0_25mm_apart, color='red', label='Measured Red 0.04 mm, 0.25 mm apart')
w_red_04 = 0.04e-3
s = 0.25e-3  # distance between slits
N = 2  # two slits
scale = np.max(int_0_04mm_0_25mm_apart)/(N*w_red_04)**2
theta_red = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta_red, scale*diffract(theta_red, w_red_04, s, N, RED_WAVELENGTH), color='red', linestyle='--', label='Theoretical Red 0.04 mm, 0.25 mm apart')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Measured vs Theoretical Diffraction Pattern for Red 0.04 mm, 0.25 mm apart')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()

# Plot red 0.04mm slit width, 0.50mm apart, and compare with theoretical
plt.figure()
plt.plot(angle_0_04mm_0_50mm_apart, int_0_04mm_0_50mm_apart, color='red', label='Measured Red 0.04 mm, 0.50 mm apart')
w_red_04 = 0.04e-3
s = 0.50e-3  # distance between slits
N = 2  # two slits
scale = np.max(int_0_04mm_0_50mm_apart)/(N*w_red_04)**2
theta_red = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta_red, scale*diffract(theta_red, w_red_04, s, N, RED_WAVELENGTH), color='red', linestyle='--', label='Theoretical Red 0.04 mm, 0.50 mm apart')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Measured vs Theoretical Diffraction Pattern for Red 0.04 mm, 0.50 mm apart')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()

# Plot red 0.08mm slit width, 0.25mm apart, and compare with theoretical
plt.figure()
plt.plot(angle_0_08mm_0_25mm_apart-0.0028, int_0_08mm_0_25mm_apart*.55, color='red', label='Measured Red 0.08 mm, 0.25 mm apart')
w_red_08 = 0.08e-3
s = 0.25e-3  # distance between slits
N = 2  # two slits
scale = np.max(int_0_08mm_0_25mm_apart)/(N*w_red_08)**2
theta_red = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta_red, scale*diffract(theta_red, w_red_08, s, N, RED_WAVELENGTH), color='red', linestyle='--', label='Theoretical Red 0.08 mm, 0.25 mm apart')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Measured vs Theoretical Diffraction Pattern for Red 0.08 mm, 0.25 mm apart')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()

# Plot red 0.08mm slit width, 0.50mm apart, and compare with theoretical
plt.figure()
plt.plot(angle_0_08mm_0_50mm_apart+0.00025, int_0_08mm_0_50mm_apart*.7, color='red', label='Measured Red 0.08 mm, 0.50 mm apart')
w_red_08 = 0.08e-3
s = 0.50e-3  # distance between slits
N = 2  # two slits
scale = np.max(int_0_08mm_0_50mm_apart)/(N*w_red_08)**2
theta_red = np.linspace(-0.02, 0.02, 1000)
plt.plot(theta_red, scale*diffract(theta_red, w_red_08, s, N, RED_WAVELENGTH), color='red', linestyle='--', label='Theoretical Red 0.08 mm, 0.50 mm apart')
plt.xlabel('Angle (radians)')
plt.ylabel('Intensity (arbitrary units)')
plt.title('Measured vs Theoretical Diffraction Pattern for Red 0.08 mm, 0.50 mm apart')
plt.xlim(-0.02, 0.02)
plt.legend()
plt.show()