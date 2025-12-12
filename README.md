## Digital Image Encryption with Steganography based on Chaos Theory

This project implements a hybrid chaos-based image encryption and steganography framework designed to securely transmit sensitive images while maintaining high visual quality. It combines chaotic maps, Discrete Wavelet Transform (DWT), and Discrete Cosine Transform (DCT) to achieve strong confidentiality, robustness, and imperceptibility.

## Key Features

Chaos-based encryption using Logistic and Henon maps for highly sensitive, unpredictable key generation.

Hybrid DWT–DCT steganography to embed encrypted data inside cover images with minimal distortion.

High imperceptibility — stego images preserve visual quality (PSNR ≈ 44 dB, SSIM ≈ 0.99).

Robust against attacks including noise, compression, scaling, and filtering.

Accurate secret recovery even after image distortions.

## How It Works
1. Encryption & Embedding

Apply DWT to cover and secret images.

Use DCT on selected subbands for embedding.

Encrypt the secret image using chaotic sequences generated from Logistic + Henon maps.

Embed encrypted data into mid-frequency components of the cover image.

2. Decryption & Extraction

Perform DWT on the stego image to extract modified subbands.

Reverse DCT and extraction operations.

Regenerate chaotic sequences to decrypt the recovered secret image.

Perform reconstruction using inverse DWT.

## Objective

To develop a secure, efficient system that:

Encrypts images using chaos theory for strong confidentiality.

Embeds encrypted data using DWT–DCT steganography with minimal distortion.

Ensures robustness against common image manipulation attacks.

## Technologies & Algorithms Used

Logistic Map & Henon Map (Chaotic Key Generation)

DWT (Discrete Wavelet Transform)

DCT (Discrete Cosine Transform)

Hybrid DWT–DCT Embedding

Adaptive Scaling, Quantization, XOR-based scrambling

## Applications

Secure image transmission

Medical image privacy

Digital watermarking

Copyright protection

Defense and secure communication systems

## Python Version

Python 3.9+

## How to Run
python <your_file_name>.py

## Project structure

You can keep the files like this:

├── your_file_name.py    # main script 
├── cover.png            # cover image (host)
├── secret.png           # secret image to hide
├── stego_image.png      # generated stego image (output)
└── README.md

## Create and activate a virtual environment (recommended)

Windows:

python -m venv venv
venv\Scripts\activate

## Then install:

pip install -r requirements.txt


## Input images

cover.png

Larger image (for example 2048 × 2048)

Acts as the container / host image

secret.png

Smaller image (for example 512 × 512)

This is the image you want to hide

## Image for references

Encryption Quality analysis for LL and Modified HL 
<img width="1492" height="1003" alt="LL" src="https://github.com/user-attachments/assets/3aed3fcb-229b-44de-9027-31243f42ad26" />

<img width="1493" height="1005" alt="HL" src="https://github.com/user-attachments/assets/6b93d102-c9eb-4934-a893-0ebd2e914f5d" />
##Note: Multiple times you get the analysis 

Output 
<img width="1919" height="909" alt="op" src="https://github.com/user-attachments/assets/4747efb0-c458-4a02-80ff-a9decc93255f" />
