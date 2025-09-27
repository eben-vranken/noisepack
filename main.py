import os
import time
import sounddevice as sd
import soundfile as sf
import numpy as np
import keyboard
import winsound
import librosa

"""
Noisepack
---------

Record audio-samples meant for machine-learning training data.
"""

# Config
SAMPLE_LENGTH=5
OUTPUT_DIR="dataset/raw/"
OUTPUT_DIR_AUGMENT="dataset/augmented/"
SR=44100
COOLDOWN=2

RECORDING_HOTKEY="right"
QUIT_RECORDING_HOTKEY="q"
#


def record_samples(class_name, file_name):
    os.makedirs(class_name, exist_ok=True)

    print("Waiting for input")
    while True:
        if keyboard.is_pressed(RECORDING_HOTKEY):
            # Sound queue
            for n in range(0, COOLDOWN + 1):
                print(n + 1)
                winsound.Beep(2500, 50)
                time.sleep(1)
            
            winsound.Beep(1000, 100)
            time.sleep(0.25)
            # Define next file name
            existing = [f for f in os.listdir(class_name) if f.startswith(file_name) and f.endswith(".wav")]
            nums = [int(f.split("_")[-1].split(".")[0]) for f in existing if f.split("_")[-1].split(".")[0].isdigit()]
            next_num = max(nums) + 1 if nums else 0
            full_path = os.path.join(class_name, f"{file_name}_{next_num}.wav")
            
            # Record
            print(f"Recording for {SAMPLE_LENGTH}s...")
            recording = sd.rec(int(SAMPLE_LENGTH * SR), samplerate=SR, channels=1)
            sd.wait()

            # Save
            sf.write(full_path, recording, SR)
            print(f"Saved {full_path}")
            
            # Finished recording sound
            winsound.Beep(1500, 50)
            print("Waiting for input")

        if keyboard.is_pressed(QUIT_RECORDING_HOTKEY):
            print("Exiting recording loop")
            break

def augment_samples(input_dir, output_dir, pitch_shift=True, timestretch=True, noise=True):
    os.makedirs(output_dir, exist_ok=True)

    for class_name in os.listdir(input_dir):
        class_path = os.path.join(input_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        out_class_path = os.path.join(output_dir, class_name)
        os.makedirs(out_class_path, exist_ok=True)

        for file in os.listdir(class_path):
            if not file.endswith(".wav"):
                continue
            file_path = os.path.join(class_path, file)
            y, sr = librosa.load(file_path, sr=None)

            aug_versions = []

            # Original
            aug_versions.append((y, "orig"))

            if pitch_shift:
                for n_steps in [-0.2, 0.2]:
                    y_ps = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)
                    aug_versions.append((y_ps, f"pitch{n_steps}"))

            if timestretch:
                for rate in [0.9, 1.1]:
                    y_ts = librosa.effects.time_stretch(y=y, rate=rate)
                    aug_versions.append((y_ts, f"ts{int(rate*100)}"))

            if noise:
                y_noisy = y + 0.005 * np.random.randn(len(y))
                aug_versions.append((y_noisy, "noise"))

            # Save all augmented versions
            for y_aug, suffix in aug_versions:
                base_name = os.path.splitext(file)[0]
                out_file = os.path.join(out_class_path, f"{base_name}_{suffix}.wav")
                sf.write(out_file, y_aug, sr)

    print("Augmentation completed.")

def main():
    print("Welcome to Noisepack.")

    answer = ""
    while answer != "0":
        print("1. Record samples")
        print("2. Augment samples")
        print("0. Exit")
        answer = input("What will you do: ")

        match(answer):
            case "1":
                class_name = input("What is the desired class name? ")
                file_name = input("What is the desired file name? ")

                record_samples(OUTPUT_DIR + class_name, file_name)
            case "2":
                yesorno = input("Pitch shift? (y/n): ")
                pitch_shift = True if yesorno == "y" else False

                yesorno = input("Time stretch? (y/n): ")
                timestretch = True if yesorno == "y" else False

                yesorno = input("Noise? (y/n): ")
                noise = True if yesorno == "y" else False                

                augment_samples(OUTPUT_DIR, OUTPUT_DIR_AUGMENT, pitch_shift, timestretch, noise)

    print("Goodbye")

if __name__ == "__main__":
    main()