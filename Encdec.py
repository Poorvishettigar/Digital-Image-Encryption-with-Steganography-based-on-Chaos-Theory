import cv2
import time
import numpy as np
import matplotlib.pyplot as plt
import hashlib
import pywt
import hmac
import os
from scipy.fftpack import dct, idct
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.measure import shannon_entropy

# === Chaos Parameter Generator ===
def generate_chaos_params(passphrase,salt):
    """
    Generates chaotic parameters by scaling, not using small modulos,
    to preserve more of the key's complexity.
    """
    # 1. Start with the same strong key derivation
    key = hashlib.pbkdf2_hmac('sha256', passphrase.encode(), salt, 100000, 32)
    key_hash = hashlib.sha256(key).hexdigest()

    # 2. Use larger chunks of the key (e.g., 8 bytes / 64 bits per parameter)
    # The max value for an 8-byte integer is 2**64 - 1
    max_val = float(0xFFFFFFFFFFFFFFFF)

    # 3. Scale the integer into the desired range [min, max]
    # Formula: min + (value_from_key / max_val) * (max - min)

    # For x0 (range 0.0 to 1.0)
    int_x0 = int(key_hash[0:16], 16)
    x0 = (int_x0 / max_val) * 1.0

    # For r (range 3.57 to 4.0, a span of 0.43)
    int_r = int(key_hash[16:32], 16)
    r = 3.57 + (int_r / max_val) * 0.43

    # For a (range 1.0 to 1.4, a span of 0.4)
    int_a = int(key_hash[32:48], 16)
    a = 1.0 + (int_a / max_val) * 0.4

    # For b (range 0.1 to 0.3, a span of 0.2)
    int_b = int(key_hash[48:64], 16)
    b = 0.1 + (int_b / max_val) * 0.2

    return x0, r, a, b

# === Henon Map === (diffusion, scrambler)
def henon_map(a, b, size):
    x = np.zeros(size)
    y = np.zeros(size)
    x[0], y[0] = 0.1, 0.1
    for i in range(1, size):
        x_sq = min(x[i - 1] ** 2, 1e6)
        x[i] = 1 - a * x_sq + y[i - 1]
        y[i] = b * x[i - 1]
    seq = np.nan_to_num(x + y, nan=0.0, posinf=0.0, neginf=0.0)
    seq = np.abs(seq) % 1
    return seq

# === Stronger Logistic Map for XOR === (confusion, pixel intensity)
def logistic_map(x0, r, size):
    x = np.zeros(size)
    x[0] = x0
    for i in range(1, size):
        x[i] = r * x[i - 1] * (1 - x[i - 1])
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.floor(np.mod(x * 1e6, 256)).astype(np.uint8)

# === Load grayscale image ===
def load_image_grayscale(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Image not found")
    if len(img.shape) == 2:
        return img
    elif len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Unsupported image format")

# === Adaptive scaling for embedding ===
def adaptive_scaling_embed(secret_subband, cover_subband, method='energy'):
    if method == 'statistical':
        secret_mean = np.mean(secret_subband)
        secret_std = np.std(secret_subband)
        cover_mean = np.mean(cover_subband)
        cover_std = np.std(cover_subband)
        if secret_std > 0:
            normalized = (secret_subband - secret_mean) / secret_std
            scaled = normalized * (cover_std * 0.15) + cover_mean
        else:
            scaled = np.full_like(secret_subband, cover_mean)
        scaling_params = {
            'secret_mean': secret_mean,
            'secret_std': secret_std,
            'cover_mean': cover_mean,
            'cover_std': cover_std,
            'strength': 0.15
        }
    elif method == 'range':
        secret_min, secret_max = np.min(secret_subband), np.max(secret_subband)
        cover_min, cover_max = np.min(cover_subband), np.max(cover_subband)
        if secret_max != secret_min:
            cover_range = cover_max - cover_min
            target_range = cover_range * 0.2
            normalized = (secret_subband - secret_min) / (secret_max - secret_min)
            scaled = normalized * target_range + cover_min
        else:
            scaled = np.full_like(secret_subband, cover_min)
        scaling_params = {
            'secret_min': secret_min,
            'secret_max': secret_max,
            'cover_min': cover_min,
            'target_range': target_range
        }
    elif method == 'energy':
        secret_energy = np.sum(secret_subband**2)
        cover_energy = np.sum(cover_subband**2)
        if secret_energy > 0:
            energy_ratio = np.sqrt(cover_energy * 0.05 / secret_energy)
            scaled = secret_subband * energy_ratio
        else:
            energy_ratio = 1.0
            scaled = secret_subband
        scaling_params = {
            'energy_ratio': energy_ratio
        }
    return scaled, scaling_params

def adaptive_scaling_extract(embedded_subband, scaling_params, method='energy'):
    if method == 'statistical':
        cover_mean = scaling_params['cover_mean']
        cover_std = scaling_params['cover_std']
        secret_mean = scaling_params['secret_mean']
        secret_std = scaling_params['secret_std']
        strength = scaling_params['strength']
        normalized = (embedded_subband - cover_mean) / (cover_std * strength)
        extracted = normalized * secret_std + secret_mean
    elif method == 'range':
        cover_min = scaling_params['cover_min']
        target_range = scaling_params['target_range']
        secret_min = scaling_params['secret_min']
        secret_max = scaling_params['secret_max']
        normalized = (embedded_subband - cover_min) / target_range
        extracted = normalized * (secret_max - secret_min) + secret_min
    elif method == 'energy':
        energy_ratio = scaling_params['energy_ratio']
        extracted = embedded_subband / energy_ratio
    return extracted

# === Encrypt image (scramble + XOR) ===
def encrypt_image(img, passphrase, salt):
    """
    Encrypts using both Henon map for scrambling and a hybrid keystream for XORing.
    Returns the encrypted image and the salt needed for decryption.
    """
    h, w = img.shape
    size = h * w

    # 1. Derive a strong key and salt
    key = hashlib.pbkdf2_hmac('sha256', passphrase.encode(), salt, 100000, 32)
    
    # 2. Generate CHAOTIC components
    x0, r, a, b = generate_chaos_params(passphrase,salt)
    henon_seq = henon_map(a, b, size)
    scramble_order = np.argsort(henon_seq)
    chaotic_key = logistic_map(x0, r, size)

    # 3. Generate a CRYPTOGRAPHICALLY SECURE keystream
    secure_keystream = bytearray()
    for i in range((size // 32) + 1):
        secure_keystream.extend(hmac.new(key, msg=i.to_bytes(4, 'big'), digestmod='sha256').digest())
    secure_key = np.frombuffer(secure_keystream[:size], dtype=np.uint8)

    # 4. Combine the keystreams
    final_xor_key = np.bitwise_xor(chaotic_key, secure_key)

    # 5. Encrypt: FIRST scramble, THEN XOR
    flat_img = img.flatten()
    scrambled_img = flat_img[scramble_order]
    encrypted_flat = np.bitwise_xor(scrambled_img, final_xor_key)
    
    return encrypted_flat.reshape(h, w)

# === Decrypt image ===
def decrypt_image(encrypted_img, passphrase, salt):
    """
    Decrypts an image by first undoing the XOR, then unscrambling the pixels.
    """
    # 1. Regenerate the scramble order and the final key
    scramble_order, final_xor_key = generate_scramble_xor(passphrase, salt, encrypted_img.shape)

    # 2. Flatten the encrypted image
    encrypted_flat = encrypted_img.flatten()
    
    # 3. Decrypt: FIRST undo the XOR
    de_xored = np.bitwise_xor(encrypted_flat, final_xor_key)
    
    # 4. THEN undo the scramble
    # To unscramble, we need to calculate the inverse of the scramble order
    inverse_order = np.argsort(scramble_order)
    original_flat = de_xored[inverse_order]
    
    return original_flat.reshape(encrypted_img.shape)

# ----------------- Helper: quantize/dequantize LL -----------------
def quantize_subband_to_uint8(subband_float):
    s_min = float(np.min(subband_float))
    s_max = float(np.max(subband_float))
    if s_max == s_min:
        u8 = np.zeros_like(subband_float, dtype=np.uint8)
    else:
        norm = (subband_float - s_min) / (s_max - s_min)  # [0,1]
        u8 = np.round(norm * 255.0).astype(np.uint8)
    return u8, s_min, s_max

def dequantize_uint8_to_subband(u8_subband, s_min, s_max):
    if s_max == s_min:
        return np.full_like(u8_subband, s_min, dtype=float)
    norm = u8_subband.astype(float) / 255.0
    return norm * (s_max - s_min) + s_min

# choose interpolation based on scaling direction
def smart_resize(img, target):
    h, w = img.shape[:2]
    th, tw = target[1], target[0]  # NOTE: cv2.resize uses (width, height)
    if (w, h) == (target[0], target[1]):
        return img
    interp = cv2.INTER_AREA if (w > target[0] or h > target[1]) else cv2.INTER_CUBIC
    return cv2.resize(img, (target[0], target[1]), interpolation=interp)

# --- DCT helpers (2D) ---
def dct2(block): return dct(dct(block.T, norm='ortho').T, norm='ortho')
def idct2(block): return idct(idct(block.T, norm='ortho').T, norm='ortho')

# regenerate scramble/xor deterministically (so we don't need to pass them around)
def generate_scramble_xor(passphrase, salt, shape):
    """
    Regenerates the exact same scramble_order and final_xor_key using
    the passphrase and salt.
    """
    h, w = shape
    size = h * w

    # 1. Re-derive the exact same key
    key = hashlib.pbkdf2_hmac('sha256', passphrase.encode(), salt, 100000, 32)
    
    # 2. Re-generate the exact same CHAOTIC components
    x0, r, a, b = generate_chaos_params(passphrase,salt)
    henon_seq = henon_map(a, b, size)
    scramble_order = np.argsort(henon_seq)
    chaotic_key = logistic_map(x0, r, size)

    # 3. Re-generate the exact same SECURE keystream
    secure_keystream = bytearray()
    for i in range((size // 32) + 1):
        secure_keystream.extend(hmac.new(key, msg=i.to_bytes(4, 'big'), digestmod='sha256').digest())
    secure_key = np.frombuffer(secure_keystream[:size], dtype=np.uint8)

    # 4. Re-combine the keystreams
    final_xor_key = np.bitwise_xor(chaotic_key, secure_key)

    return scramble_order, final_xor_key

def analyze_encryption_quality(original_subband, encrypted_array, title_prefix=""):
    """
    Performs and plots a security analysis of an encrypted image array.
    Includes Histogram, Pixel Correlation, and Entropy tests.
    """
    print(f"\n--- Encryption Quality Analysis: {title_prefix} ---")

    # 1. --- Shannon Entropy ---
    # Measures the randomness/unpredictability of the data. Max is 8.0 for uint8.
    entropy_original = shannon_entropy(original_subband)
    entropy_encrypted = shannon_entropy(encrypted_array)
    print(f"Shannon Entropy of Original:   {entropy_original:.4f} (out of 8.0)")
    print(f"Shannon Entropy of Encrypted:  {entropy_encrypted:.4f} (out of 8.0)")

    # 2. --- Setup Plots ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Encryption Quality Analysis for {title_prefix}', fontsize=16)

    # Plot Original and Encrypted images
    axes[0, 0].imshow(original_subband, cmap='gray')
    axes[0, 0].set_title('Original Sub-band')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(encrypted_array, cmap='gray')
    axes[0, 1].set_title('Encrypted Array')
    axes[0, 1].axis('off')

    # 3. --- Histogram Analysis ---
    axes[1, 0].hist(original_subband.flatten(), bins=256, range=(0, 256), color='blue', alpha=0.7, label='Original')
    axes[1, 0].hist(encrypted_array.flatten(), bins=256, range=(0, 256), color='red', alpha=0.7, label='Encrypted')
    axes[1, 0].set_title('Histogram Analysis')
    axes[1, 0].set_xlabel('Pixel Intensity')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)


    # 4. --- Adjacent Pixel Correlation ---
    # To avoid plotting millions of points, we take a random sample
    num_pixels_to_sample = 5000
    
    # Original correlation
    orig_flat = original_subband.flatten()
    if len(orig_flat) > num_pixels_to_sample:
        indices = np.random.choice(len(orig_flat) - 1, num_pixels_to_sample, replace=False)
        x_orig = orig_flat[indices]
        y_orig = orig_flat[indices + 1]
    else:
        x_orig = orig_flat[:-1]
        y_orig = orig_flat[1:]

    # Encrypted correlation
    enc_flat = encrypted_array.flatten()
    if len(enc_flat) > num_pixels_to_sample:
        indices = np.random.choice(len(enc_flat) - 1, num_pixels_to_sample, replace=False)
        x_enc = enc_flat[indices]
        y_enc = enc_flat[indices + 1]
    else:
        x_enc = enc_flat[:-1]
        y_enc = enc_flat[1:]
    
    axes[1, 1].scatter(x_enc, y_enc, s=1, color='red', alpha=0.5, label='Encrypted')
    axes[1, 1].scatter(x_orig, y_orig, s=1, color='blue', alpha=0.5, label='Original')
    axes[1, 1].set_title('Adjacent Pixel Correlation')
    axes[1, 1].set_xlabel('Pixel Value at (n)')
    axes[1, 1].set_ylabel('Pixel Value at (n+1)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Calculate and print correlation coefficients
    corr_orig = np.corrcoef(x_orig, y_orig)[0, 1]
    corr_enc = np.corrcoef(x_enc, y_enc)[0, 1]
    print(f"Pixel Correlation of Original:   {corr_orig:.4f} (Ideal is high, ~1.0)")
    print(f"Pixel Correlation of Encrypted:  {corr_enc:.4f} (Ideal is low, ~0.0)")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# ----------------- Modular functions -----------------
def embed_secret_into_cover(secret_img, cover_img, passphrase,
                            wavelet='haar', alpha_internal=0.05, scaling_method='statistical'):
    # 1) DWT on secret
    secret_float = secret_img.astype(float)
    secret_LL, (secret_LH, secret_HL, secret_HH) = pywt.dwt2(secret_float, wavelet)

    # Internal DCT embedding: LH,HH -> HL
    LH_dct = dct2(secret_LH)
    HL_dct = dct2(secret_HL)
    HH_dct = dct2(secret_HH)

    h, w = HL_dct.shape
    r1, r2 = int(h * 0.10), int(h * 0.30)
    c1, c2 = int(w * 0.10), int(w * 0.30)
    r3, r4 = int(h * 0.30), int(h * 0.50)
    c3, c4 = int(w * 0.30), int(w * 0.50)

    HL_dct[r1:r2, c1:c2] += alpha_internal * LH_dct[r1:r2, c1:c2]
    HL_dct[r3:r4, c3:c4] += alpha_internal * HH_dct[r3:r4, c3:c4]

    HL_s_mod = idct2(HL_dct)

    #salt genetration for encryption
    salt = os.urandom(16)

    # 2) Quantize & encrypt LL
    q_LL_u8, ll_min, ll_max = quantize_subband_to_uint8(secret_LL)
    enc_LL_u8 = encrypt_image(q_LL_u8, passphrase, salt)

    analyze_encryption_quality(q_LL_u8, enc_LL_u8, title_prefix="LL Sub-band")

    # 3) Quantize & encrypt HL (modified)
    q_HL_mod_u8, hl_mod_min, hl_mod_max = quantize_subband_to_uint8(HL_s_mod)
    enc_HL_mod_u8 = encrypt_image(q_HL_mod_u8, passphrase, salt)

    analyze_encryption_quality(q_HL_mod_u8, enc_HL_mod_u8, title_prefix="Modified HL Sub-band")

    # 4) Prepare cover DWT and embed encrypted LL/HL into cover (adaptive scaling)
    cover_float = cover_img.astype(float)
    cover_LL, (cover_LH, cover_HL, cover_HH) = pywt.dwt2(cover_float, wavelet)

    enc_LL_float = enc_LL_u8.astype(float)
    enc_HL_mod_float = enc_HL_mod_u8.astype(float)

    scaled_enc_LL, scaling_params_LL = adaptive_scaling_embed(enc_LL_float, cover_HH, scaling_method)
    scaled_enc_HL, scaling_params_HL = adaptive_scaling_embed(enc_HL_mod_float, cover_HL, scaling_method)

    # Calculate the tiling factor automatically
    tile_h = cover_HH.shape[0] // scaled_enc_LL.shape[0]
    tile_w = cover_HH.shape[1] // scaled_enc_LL.shape[1]

    # Embed by tiling the secret sub-bands to fill the cover sub-bands
    embedded_HH = np.tile(scaled_enc_LL, (tile_h, tile_w))
    embedded_HL = np.tile(scaled_enc_HL, (tile_h, tile_w))
    ### END OF SECTION ###

    embedded_LL = cover_LL.copy()
    embedded_LH = cover_LH.copy()

    embedded_coeffs = (embedded_LL, (embedded_LH, embedded_HL, embedded_HH))
    stego_img = pywt.idwt2(embedded_coeffs, wavelet)

    # pack params needed for extraction (no scramble/xor saved)
    params = {
        "r1": r1, "r2": r2, "c1": c1, "c2": c2,
        "r3": r3, "r4": r4, "c3": c3, "c4": c4,
        "alpha_internal": alpha_internal,
        "ll_min": ll_min, "ll_max": ll_max,
        "hl_mod_min": hl_mod_min, "hl_mod_max": hl_mod_max,
        "scaling_params_LL": scaling_params_LL,
        "scaling_params_HL": scaling_params_HL,
        "secret_shape": secret_img.shape,  # used for final resize/visualization
        "salt": salt.hex()
    }

    return stego_img, params

def extract_secret_from_stego(stego_img, passphrase, params, wavelet='haar', scaling_method='statistical'):
    # 5) Extraction (reverse pipeline)
    wm_LL, (wm_LH, wm_HL, wm_HH) = pywt.dwt2(stego_img, wavelet)

    #get salt value
    salt = bytes.fromhex(params["salt"])

    # Get the original secret's shape to calculate sub-band size
    sec_h, sec_w = params["secret_shape"]
    sub_h, sub_w = sec_h // 2, sec_w // 2

    # Calculate how many tiles there are
    num_tiles_h = wm_HH.shape[0] // sub_h
    num_tiles_w = wm_HH.shape[1] // sub_w

    # --- Process HH sub-band ---
    tiles_hh = []
    for i in range(num_tiles_h):
        for j in range(num_tiles_w):
            y_start, y_end = i * sub_h, (i + 1) * sub_h
            x_start, x_end = j * sub_w, (j + 1) * sub_w
            tiles_hh.append(wm_HH[y_start:y_end, x_start:x_end])
    # Average all the extracted tiles to get one robust version
    extracted_scaled_enc_LL = np.mean(np.array(tiles_hh), axis=0)

    # --- Process HL sub-band ---
    tiles_hl = []
    for i in range(num_tiles_h):
        for j in range(num_tiles_w):
            y_start, y_end = i * sub_h, (i + 1) * sub_h
            x_start, x_end = j * sub_w, (j + 1) * sub_w
            tiles_hl.append(wm_HL[y_start:y_end, x_start:x_end])
    extracted_scaled_enc_HL = np.mean(np.array(tiles_hl), axis=0)
    ### END OF SECTION ###

    # reverse adaptive scaling
    extracted_enc_float_LL = adaptive_scaling_extract(extracted_scaled_enc_LL, params["scaling_params_LL"], scaling_method)
    extracted_enc_float_HL  = adaptive_scaling_extract(extracted_scaled_enc_HL, params["scaling_params_HL"], scaling_method)

    # convert to uint8 for decryption
    extracted_enc_u8_LL = np.clip(np.round(extracted_enc_float_LL), 0, 255).astype(np.uint8)
    extracted_enc_u8_HL = np.clip(np.round(extracted_enc_float_HL), 0, 255).astype(np.uint8)

    # decrypt (use regenerated scramble/xor)
    decrypted_q_LL_u8 = decrypt_image(extracted_enc_u8_LL, passphrase, salt)
    decrypted_q_HL_mod_u8 = decrypt_image(extracted_enc_u8_HL,  passphrase, salt)

    # dequantize back to float subbands
    recovered_LL = dequantize_uint8_to_subband(decrypted_q_LL_u8, params["ll_min"], params["ll_max"])
    recovered_HL_mod = dequantize_uint8_to_subband(decrypted_q_HL_mod_u8, params["hl_mod_min"], params["hl_mod_max"])

    # 6) Recover LH and HH DCT patches from recovered_HL_mod
    HL_dct_rec = dct2(recovered_HL_mod)

    r1 = params["r1"]; r2 = params["r2"]; c1 = params["c1"]; c2 = params["c2"]
    r3 = params["r3"]; r4 = params["r4"]; c3 = params["c3"]; c4 = params["c4"]
    alpha_internal = params["alpha_internal"]

    LH_rec_dct = (HL_dct_rec[r1:r2, c1:c2] - HL_dct_rec[r1:r2, c1:c2]/(1+alpha_internal)) / alpha_internal
    HH_rec_dct = (HL_dct_rec[r3:r4, c3:c4] - HL_dct_rec[r3:r4, c3:c4]/(1+alpha_internal)) / alpha_internal

    LH_dct_rec = np.zeros_like(HL_dct_rec)
    HH_dct_rec = np.zeros_like(HL_dct_rec)
    LH_dct_rec[r1:r2, c1:c2] = LH_rec_dct
    HH_dct_rec[r3:r4, c3:c4] = HH_rec_dct

    # IDCT to obtain spatial LH and HH subbands
    recovered_LH = idct2(LH_dct_rec)
    recovered_HH = idct2(HH_dct_rec)

    # Reconstruct secret using recovered LL and recovered LH/HH (HL replaced by recovered_HL_mod)
    recovered_secret_coeffs = (recovered_LL, (recovered_LH, recovered_HL_mod, recovered_HH))
    recovered_secret = pywt.idwt2(recovered_secret_coeffs, wavelet)
    recovered_secret = np.clip(recovered_secret, 0, 255)

    # resize to original secret shape for display consistency
    sec_h, sec_w = params.get("secret_shape", recovered_secret.shape)
    recovered_secret = cv2.resize(recovered_secret, (sec_w, sec_h), interpolation=cv2.INTER_CUBIC)

    return recovered_secret

def compute_and_print_metrics(cover_img, stego_img, secret_img, recovered_secret):
    cover_u8  = np.clip(cover_img, 0, 255).astype(np.uint8)
    stego_u8  = np.clip(stego_img, 0, 255).astype(np.uint8)
    secret_u8 = np.clip(secret_img, 0, 255).astype(np.uint8)
    rec_u8    = np.clip(recovered_secret, 0, 255).astype(np.uint8)

    # --- Determine if images are color or grayscale ---
    is_color = len(cover_u8.shape) == 3

    # --- PSNR Calculation (works for both color and grayscale) ---
    psnr_cover = psnr(cover_u8, stego_u8, data_range=255)
    psnr_secret = psnr(secret_u8, rec_u8, data_range=255)

    # --- SSIM Calculation with Dynamic Window Size ---
    ssim_args = {'data_range': 255}
    if is_color:
        # Use the modern argument for color images
        ssim_args['channel_axis'] = -1
    
    # Calculate safe win_size for cover/stego comparison
    min_dim_cover = min(cover_u8.shape[:2])
    win_size_cover = min(7, min_dim_cover)
    if win_size_cover % 2 == 0:
        win_size_cover -= 1
    
    ssim_cover = ssim(cover_u8, stego_u8, win_size=win_size_cover, **ssim_args)

    # Calculate safe win_size for secret/recovered comparison
    min_dim_secret = min(secret_u8.shape[:2])
    win_size_secret = min(7, min_dim_secret)
    if win_size_secret % 2 == 0:
        win_size_secret -= 1

    ssim_secret = ssim(secret_u8, rec_u8, win_size=win_size_secret, **ssim_args)

    print("\n=== METRICS ===")
    print(f"Cover vs Stego:       PSNR = {psnr_cover:.2f} dB, SSIM = {ssim_cover:.4f}")
    print(f"Secret vs Recovered:  PSNR = {psnr_secret:.2f} dB, SSIM = {ssim_secret:.4f}")

    #plotting
    cmap = None
    if is_color:
        ### CORRECTED SECTION: Convert BGR to RGB for display ###
        display_cover = cv2.cvtColor(cover_u8, cv2.COLOR_BGR2RGB)
        display_secret = cv2.cvtColor(secret_u8, cv2.COLOR_BGR2RGB)
        display_stego = cv2.cvtColor(stego_u8, cv2.COLOR_BGR2RGB)
        display_rec = cv2.cvtColor(rec_u8, cv2.COLOR_BGR2RGB)
    else:
        # If grayscale, just use the images directly
        display_cover, display_secret, display_stego, display_rec = cover_u8, secret_u8, stego_u8, rec_u8
        cmap = 'gray'
    
    plt.figure(figsize=(16,6))
    plt.subplot(1,4,1); plt.imshow(display_cover, cmap=cmap); plt.title("Cover"); plt.axis('off')
    plt.subplot(1,4,2); plt.imshow(display_secret, cmap=cmap); plt.title("Secret"); plt.axis('off')
    plt.subplot(1,4,3); plt.imshow(display_stego, cmap=cmap); plt.title("Stego"); plt.axis('off')
    plt.subplot(1,4,4); plt.imshow(display_rec, cmap=cmap); plt.title("Recovered"); plt.axis('off')
    plt.tight_layout()
    plt.show()

# ----------------- Main -----------------
if __name__ == "__main__":
    passphrase = input("Enter passphrase: ").strip()

    secret_img = cv2.imread('fsecret.jpg', cv2.IMREAD_COLOR)
    cover_img  = cv2.imread('cover.png',  cv2.IMREAD_COLOR)
    if secret_img is None:
        raise ValueError("Secret image not found.")
    if cover_img is None:
        raise ValueError("Cover image not found.")

    # === Working size (fixed) ===
    cover_size = (2048, 2048)
    secret_size = (512, 512) # Or (64, 64), (32, 32), etc.

    # Resize images to their respective target sizes
    secret_img = smart_resize(secret_img, secret_size)
    cover_img  = smart_resize(cover_img,  cover_size)

    secret_channels = cv2.split(secret_img)
    cover_channels = cv2.split(cover_img)
    
    stego_channels = []
    master_params = {}
    channel_names = ['Blue', 'Green', 'Red']

    wavelet = 'haar'
    scaling_method = 'statistical'
    alpha_internal = 0.05

    # Loop through each channel (B, G, R) and run the steganography
    for i in range(3):
        print(f"Embedding secret's {channel_names[i]} channel into cover's {channel_names[i]} channel...")
        stego_channel, params_channel = embed_secret_into_cover(
            secret_channels[i], 
            cover_channels[i], 
            passphrase,
            wavelet=wavelet,
            scaling_method=scaling_method
        )
        stego_channels.append(stego_channel)
        master_params[channel_names[i]] = params_channel
    
    # Merge the processed channels back into a single color image
    stego_img = cv2.merge(stego_channels)
    print("\nEmbedding complete.")
    
    # --- EXTRACTION ---
    passphrase2 = input("Enter passphrase for extraction: ").strip()
    
    # Split the stego image to extract from each channel
    stego_channels_to_extract = cv2.split(stego_img)
    recovered_secret_channels = []

    for i in range(3):
        print(f"Extracting secret's {channel_names[i]} channel...")
        recovered_channel = extract_secret_from_stego(
            stego_channels_to_extract[i],
            passphrase2,
            master_params[channel_names[i]], # Use the correct params for each channel
            wavelet=wavelet,
            scaling_method=scaling_method
        )
        recovered_secret_channels.append(recovered_channel)
        
    # Merge the recovered channels to form the final color secret image
    recovered_secret = cv2.merge(recovered_secret_channels)
    print("\nExtraction complete.")

    # --- SAVE STEGO IMAGE ---
    cv2.imwrite("stego_image.png", stego_img)
    print("Stego image saved as 'stego_image.png'.")

    compute_and_print_metrics(cover_img, stego_img, secret_img, recovered_secret)
# uses chaotic map encryption, but the key is reworked to be better, so stronger encryption. and works on color images