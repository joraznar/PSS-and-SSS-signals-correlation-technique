import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1) GENERACIÓN DE SECUENCIAS 5G NR PSS / SSS
# ============================================================

def nr_pss(nid2: int) -> np.ndarray:
    """
    Genera la secuencia PSS de 5G NR.
    nid2 = N_ID^(2) ∈ {0,1,2}
    Salida: 127 símbolos BPSK: +1 / -1
    """
    if nid2 not in [0, 1, 2]:
        raise ValueError("nid2 debe ser 0, 1 o 2")

    x = np.zeros(127, dtype=int)

    # Condición inicial según NR PSS
    # [x(6) x(5) x(4) x(3) x(2) x(1) x(0)] = [1 1 1 0 1 1 0]
    # Por tanto:
    x[:7] = [0, 1, 1, 0, 1, 1, 1]

    for i in range(120):
        x[i + 7] = (x[i + 4] + x[i]) % 2

    n = np.arange(127)
    m = (n + 43 * nid2) % 127

    d = 1 - 2 * x[m]
    return d.astype(np.complex128)


def nr_sss(nid1: int, nid2: int) -> np.ndarray:
    """
    Genera la secuencia SSS de 5G NR.
    nid1 = N_ID^(1) ∈ {0,...,335}
    nid2 = N_ID^(2) ∈ {0,1,2}
    Salida: 127 símbolos BPSK: +1 / -1
    """
    if not (0 <= nid1 <= 335):
        raise ValueError("nid1 debe estar entre 0 y 335")
    if nid2 not in [0, 1, 2]:
        raise ValueError("nid2 debe ser 0, 1 o 2")

    x0 = np.zeros(127, dtype=int)
    x1 = np.zeros(127, dtype=int)

    x0[:7] = [1, 0, 0, 0, 0, 0, 0]
    x1[:7] = [1, 0, 0, 0, 0, 0, 0]

    for i in range(120):
        x0[i + 7] = (x0[i + 4] + x0[i]) % 2
        x1[i + 7] = (x1[i + 1] + x1[i]) % 2

    m0 = 15 * (nid1 // 112) + 5 * nid2
    m1 = nid1 % 112

    n = np.arange(127)

    s0 = 1 - 2 * x0[(n + m0) % 127]
    s1 = 1 - 2 * x1[(n + m1) % 127]

    d = s0 * s1
    return d.astype(np.complex128)


# ============================================================
# 2) OFDM BÁSICO PARA SIMULAR UN SSB SIMPLIFICADO
# ============================================================

def map_to_center(seq: np.ndarray, nfft: int) -> np.ndarray:
    """
    Mapea una secuencia de 127 símbolos al centro del espectro.
    La salida está en formato fftshift: frecuencias negativas, DC, positivas.
    """
    X = np.zeros(nfft, dtype=np.complex128)
    start = nfft // 2 - len(seq) // 2
    X[start:start + len(seq)] = seq
    return X


def ofdm_modulate_symbol(X_shifted: np.ndarray, nfft: int, cp_len: int) -> np.ndarray:
    """
    Modulación OFDM de un símbolo.
    X_shifted está centrado con fftshift.
    """
    x = np.fft.ifft(np.fft.ifftshift(X_shifted)) * np.sqrt(nfft)
    x_cp = np.concatenate([x[-cp_len:], x])
    return x_cp


def ofdm_demodulate_symbol(x_cp: np.ndarray, nfft: int, cp_len: int) -> np.ndarray:
    """
    Demodulación OFDM de un símbolo con CP.
    Devuelve el espectro centrado con fftshift.
    """
    x = x_cp[cp_len:cp_len + nfft]
    X_shifted = np.fft.fftshift(np.fft.fft(x) / np.sqrt(nfft))
    return X_shifted


def make_pss_ofdm_symbol(nid2: int, nfft: int, cp_len: int) -> np.ndarray:
    """
    Crea un símbolo OFDM que solo contiene PSS.
    """
    pss = nr_pss(nid2)
    X = map_to_center(pss, nfft)
    return ofdm_modulate_symbol(X, nfft, cp_len)


def make_ssb_simplified(ncellid: int, nfft: int, cp_len: int) -> np.ndarray:
    """
    Crea un SSB simplificado de 4 símbolos OFDM:
    símbolo 0: PSS
    símbolo 1: vacío
    símbolo 2: SSS
    símbolo 3: vacío

    En un sistema real también habría PBCH y PBCH-DMRS.
    """
    nid2 = ncellid % 3
    nid1 = ncellid // 3

    symbols_td = []

    for l in range(4):
        X = np.zeros(nfft, dtype=np.complex128)

        if l == 0:
            X = map_to_center(nr_pss(nid2), nfft)

        elif l == 2:
            X = map_to_center(nr_sss(nid1, nid2), nfft)

        symbols_td.append(ofdm_modulate_symbol(X, nfft, cp_len))

    return np.concatenate(symbols_td)


# ============================================================
# 3) CANAL: RETARDO + CFO + RUIDO
# ============================================================

def add_channel_impairments(
    tx: np.ndarray,
    fs: float,
    delay_samples: int,
    cfo_hz: float,
    snr_db: float,
) -> np.ndarray:
    """
    Simula:
    - retardo temporal
    - CFO, Carrier Frequency Offset
    - canal complejo plano
    - ruido AWGN
    """

    # Retardo temporal
    rx = np.concatenate([
        np.zeros(delay_samples, dtype=np.complex128),
        tx,
        np.zeros(2000, dtype=np.complex128)
    ])

    # Canal complejo plano
    h = 0.8 * np.exp(1j * 0.7)

    # CFO
    n = np.arange(len(rx))
    rx = h * rx * np.exp(1j * 2 * np.pi * cfo_hz * n / fs)

    # Ruido AWGN
    signal_power = np.mean(np.abs(h * tx) ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))

    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(len(rx)) + 1j * np.random.randn(len(rx))
    )

    return rx + noise


# ============================================================
# 4) CORRELACIÓN NORMALIZADA
# ============================================================

def normalized_correlation_valid(rx: np.ndarray, ref: np.ndarray):
    """
    Correlación normalizada:

        metric[k] = |sum rx[k+n] conj(ref[n])|^2 / (E_rx[k] E_ref)

    Esto evita que el detector dependa solo de la potencia recibida.
    """

    corr = np.correlate(rx, ref, mode="valid")

    ref_energy = np.sum(np.abs(ref) ** 2)

    rx_energy = np.convolve(
        np.abs(rx) ** 2,
        np.ones(len(ref)),
        mode="valid"
    )

    metric = np.abs(corr) ** 2 / (ref_energy * rx_energy + 1e-15)

    return corr, metric


# ============================================================
# 5) DETECCIÓN PSS: ESTIMA NID2 Y TIMING
# ============================================================

def detect_pss(rx: np.ndarray, nfft: int, cp_len: int):
    """
    Prueba los 3 posibles PSS.
    Devuelve:
    - nid2 detectado
    - muestra de inicio del símbolo OFDM con PSS
    - métrica de correlación
    """

    best = None
    all_metrics = {}

    for nid2 in [0, 1, 2]:
        ref = make_pss_ofdm_symbol(nid2, nfft, cp_len)

        corr, metric = normalized_correlation_valid(rx, ref)

        idx = int(np.argmax(metric))
        peak = float(metric[idx])

        all_metrics[nid2] = metric

        if best is None or peak > best["metric"]:
            best = {
                "nid2": nid2,
                "start_sample": idx,
                "metric": peak,
                "corr_peak": corr[idx],
            }

    return best, all_metrics


# ============================================================
# 6) ESTIMACIÓN DE CFO CON EL PREFIJO CÍCLICO
# ============================================================

def estimate_cfo_from_cp(
    rx: np.ndarray,
    symbol_start: int,
    nfft: int,
    cp_len: int,
    fs: float
) -> float:
    """
    Estima CFO usando la repetición CP-cola del símbolo OFDM.

    r[n + Nfft] ≈ r[n] * exp(j 2π CFO Nfft / Fs)

    CFO_hat = angle(sum conj(CP) * tail) * Fs / (2π Nfft)
    """

    sym = rx[symbol_start:symbol_start + cp_len + nfft]

    cp = sym[:cp_len]
    tail = sym[nfft:nfft + cp_len]

    phase = np.angle(np.vdot(cp, tail))

    cfo_hat = phase * fs / (2 * np.pi * nfft)

    return cfo_hat


def correct_cfo(rx: np.ndarray, fs: float, cfo_hat: float) -> np.ndarray:
    """
    Corrige CFO estimado.
    """
    n = np.arange(len(rx))
    return rx * np.exp(-1j * 2 * np.pi * cfo_hat * n / fs)


# ============================================================
# 7) DETECCIÓN SSS: ESTIMA NID1
# ============================================================

def detect_sss(
    rx: np.ndarray,
    ssb_start_sample: int,
    nid2: int,
    nfft: int,
    cp_len: int
):
    """
    Usa el timing del PSS para extraer el símbolo OFDM donde está el SSS.
    Después prueba las 336 posibles secuencias SSS.
    """

    symbol_len = nfft + cp_len

    # En nuestro SSB simplificado:
    # símbolo 0 -> PSS
    # símbolo 2 -> SSS
    sss_symbol_start = ssb_start_sample + 2 * symbol_len

    sss_td = rx[sss_symbol_start:sss_symbol_start + symbol_len]

    Y = ofdm_demodulate_symbol(sss_td, nfft, cp_len)

    k0 = nfft // 2 - 127 // 2
    y_sss = Y[k0:k0 + 127]

    y_energy = np.sum(np.abs(y_sss) ** 2)

    best = None
    metrics = np.zeros(336)

    for nid1 in range(336):
        ref = nr_sss(nid1, nid2)

        corr = np.vdot(ref, y_sss)

        metric = np.abs(corr) ** 2 / (
            np.sum(np.abs(ref) ** 2) * y_energy + 1e-15
        )

        metrics[nid1] = metric

        if best is None or metric > best["metric"]:
            best = {
                "nid1": nid1,
                "metric": float(metric),
                "corr_peak": corr,
            }

    return best, metrics


# ============================================================
# 8) MAIN: SIMULACIÓN COMPLETA
# ============================================================

if __name__ == "__main__":

    np.random.seed(7)

    # Parámetros OFDM tipo SSB FR1 de laboratorio
    nfft = 256
    scs = 30e3
    fs = nfft * scs
    cp_len = 18

    # Cell ID real que vamos a transmitir
    ncellid_tx = 517
    nid1_tx = ncellid_tx // 3
    nid2_tx = ncellid_tx % 3

    # Canal simulado
    delay_samples = 850
    cfo_hz = 3200
    snr_db = 5

    # Generamos SSB simplificado
    tx = make_ssb_simplified(ncellid_tx, nfft, cp_len)

    # Canal
    rx = add_channel_impairments(
        tx=tx,
        fs=fs,
        delay_samples=delay_samples,
        cfo_hz=cfo_hz,
        snr_db=snr_db
    )

    # --------------------------------------------------------
    # 1) Detectar PSS
    # --------------------------------------------------------
    pss_result, pss_metrics = detect_pss(rx, nfft, cp_len)

    nid2_hat = pss_result["nid2"]
    ssb_start_hat = pss_result["start_sample"]

    # --------------------------------------------------------
    # 2) Estimar CFO usando CP
    # --------------------------------------------------------
    cfo_hat = estimate_cfo_from_cp(
        rx=rx,
        symbol_start=ssb_start_hat,
        nfft=nfft,
        cp_len=cp_len,
        fs=fs
    )

    # Corregimos CFO
    rx_cfo_corrected = correct_cfo(rx, fs, cfo_hat)

    # --------------------------------------------------------
    # 3) Detectar SSS
    # --------------------------------------------------------
    sss_result, sss_metrics = detect_sss(
        rx=rx_cfo_corrected,
        ssb_start_sample=ssb_start_hat,
        nid2=nid2_hat,
        nfft=nfft,
        cp_len=cp_len
    )

    nid1_hat = sss_result["nid1"]
    ncellid_hat = 3 * nid1_hat + nid2_hat

    # --------------------------------------------------------
    # Resultados
    # --------------------------------------------------------
    print("\n========== RESULTADOS ==========")

    print(f"PCI transmitido:       {ncellid_tx}")
    print(f"NID1 transmitido:      {nid1_tx}")
    print(f"NID2 transmitido:      {nid2_tx}")

    print("\n--- Detección PSS ---")
    print(f"NID2 detectado:        {nid2_hat}")
    print(f"Timing real:           {delay_samples} muestras")
    print(f"Timing detectado:      {ssb_start_hat} muestras")
    print(f"Métrica PSS:           {pss_result['metric']:.4f}")

    print("\n--- CFO ---")
    print(f"CFO real:              {cfo_hz:.2f} Hz")
    print(f"CFO estimado:          {cfo_hat:.2f} Hz")

    print("\n--- Detección SSS ---")
    print(f"NID1 detectado:        {nid1_hat}")
    print(f"Métrica SSS:           {sss_result['metric']:.4f}")

    print("\n--- Cell ID final ---")
    print(f"PCI detectado:         {ncellid_hat}")

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    plt.figure()
    for nid2 in [0, 1, 2]:
        plt.plot(pss_metrics[nid2], label=f"PSS NID2={nid2}")

    plt.axvline(ssb_start_hat, linestyle="--", label="Timing detectado")
    plt.xlabel("Muestra")
    plt.ylabel("Correlación normalizada")
    plt.title("Detección PSS por correlación")
    plt.legend()
    plt.grid(True)

    plt.figure()
    plt.plot(sss_metrics)
    plt.axvline(nid1_hat, linestyle="--", label=f"NID1 detectado = {nid1_hat}")
    plt.xlabel("NID1 candidato")
    plt.ylabel("Correlación normalizada")
    plt.title("Detección SSS por correlación")
    plt.legend()
    plt.grid(True)

    plt.show()