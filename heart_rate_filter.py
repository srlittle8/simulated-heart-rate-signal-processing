# Filtering a Simulated Noisy EKG Signal
# Sydney Little
# 4/13/2026

# Import numerical computing library
import numpy as np

# Import plotting library to visualize signals
import matplotlib.pyplot as plt

#Import signal processing tools for filters
from scipy.signal import butter, filtfilt

#Import peak detection
from scipy.signal import find_peaks

# Create time axis
fs = 200 # samples per s
duration = 10 # s
t = np.linspace(0, duration, fs*duration) # create time axis

# Create Simulated EKG signal
heart_rate = 72 #bpm
beat_interval = 60 / heart_rate #seconds between beats
clean_signal = np.zeros_like(t) #t length array filled with 0s
beat_times = np.arange(0.5, duration, beat_interval) #spike at each heartbeat

for bt in beat_times:
    clean_signal += 1.2 * np.exp(-((t - bt)**2) / (2 * (0.02**2))) #main spike
    clean_signal += 0.2 * np.exp(-((t - (bt - 0.12)) ** 2) / (2 * (0.04 ** 2))) #pre bump
    clean_signal += 0.35 * np.exp(-((t - (bt + 0.18)) ** 2) / (2 * (0.06 ** 2))) #post bump

baseline_drift = 0.1 * np.sin(2* np.pi * 0.2 *t) # slow baseline drift
clean_signal = clean_signal + baseline_drift #combine

# Add noise
noise = 0.15 * np.random.randn(len(t)) # create noise
noisy_signal = clean_signal + noise #combine

# Filter noise
cutoff = 8
order = 4
nyquist = 0.5 * fs 
normal_cutoff = cutoff / nyquist
b, a = butter(order, normal_cutoff, btype='low') # coeff
filtered_signal = filtfilt(b, a, noisy_signal) #filter
peaks, _ = find_peaks(filtered_signal, distance=fs*0.5)
peak_times = t[peaks]
intervals = np.diff(peak_times)
bpm = 60 / intervals
bpm_time = peak_times[1:]

# Plot combined results
plt.figure(figsize=(10,4)) # create figure
plt.plot(t, noisy_signal, label='Noisy Signal', alpha=0.5) #noisy signal plot
plt.plot(t, filtered_signal, label="Filtered Signal") # filtered signal
plt.plot(t, clean_signal, label="Clean Signal", linestyle="dashed")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Filtering Simulated Noisy EKG Signal")
plt.legend()
plt.grid(True) # show grid
plt.savefig("Filtered_Signal_Plot.png")
plt.show() #show plot

# Plot cleaned signal
plt.figure(figsize=(10, 4))
plt.plot(bpm_time, bpm, marker='o', color='purple')
plt.xlabel("Time (s)")
plt.ylabel("Heart Rate (BPM)")
plt.title("Estimated BPM Over Time")
plt.grid(True)
plt.savefig("BPM_Over_Time_Plot.png") 
plt.show()

print("Successfully added and filtered noise.")

