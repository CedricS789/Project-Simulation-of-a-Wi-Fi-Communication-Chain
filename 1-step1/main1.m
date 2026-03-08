clear; close all; clc;

%% Parameters
B = 160e6;              % Bandwidth
Q = 2048;               % Number of Subcarriers
L_cp = 256;             % Cyclic Prefix
L_data = 30;           % Number of OFDM symbols
M = 16;                 % using 16-QAM
k = log2(M);
SNR_dB = -5:2:30;

% Transmitter
num_bits = Q * L_data * k;                                          % total number of bits
tx_bits = randi([0 1], num_bits, 1);
tx_ints = bit2int(tx_bits, k);                                      % groups bits into position in the QAM map, necessary to use the qammod function
tx_syms = qammod(tx_ints, M, 'gray', 'UnitAveragePower', true);     % transmitted symbols
I_F = reshape(tx_syms, Q, L_data);                                  % each row is a subcarrier, and each column is an OFDM symbol

% OFDM Modulation
I_time = ifft(I_F, Q) * sqrt(Q);                                    % convert to time domain, each column is one OFDM symbol
I_cp = [I_time(end-L_cp+1:end, :); I_time];                         % adding cycling prefix
I_n = I_cp(:);                                                      % converting to 1D            

% BER values initialization
ber_awgn = zeros(length(SNR_dB), 1);                                % ber using AWGN channel
ber_mp_no_eq = zeros(length(SNR_dB), 1);                            % ber using multipath channel without equalization
ber_mp_zf = zeros(length(SNR_dB), 1);                               % ber using multipath channel with zero-forcing equalization

n_realizations = 50; % Number of channel realizations to average
N_reflec = 1;

for i = 1:length(SNR_dB)
    snr = SNR_dB(i);
    fprintf('Simulating SNR: %d dB...\n', snr);
    
    num_errors_awgn = 0;
    num_errors_mp = 0;
    num_errors_mp_zf = 0;
    
    for r = 1:n_realizations
        % 1. Channel Generation
        taus = randperm(L_cp/2, N_reflec);                              % picks N_reflec random distincs delay between 0 and L_cp/2
        alphas = (randn(1, N_reflec) + 1i*randn(1, N_reflec)) * 0.5;    % picks N_reflec random complex amplitudes
        h = zeros(max(taus) + 1, 1);
        h(1) = 1;
        h(taus + 1) = alphas;
        h = h / norm(h);

        % 2. Apply Channel & Noise
        r_n_awgn = awgn(I_n, snr, 'measured');
        r_n_clean = filter(h, 1, I_n);
        r_n = awgn(r_n_clean, snr, 'measured');
        
        % 3. Receiver Processing
        
        % --- Case 1: AWGN ---
        r_matrix_awgn = reshape(r_n_awgn, Q + L_cp, L_data);
        r_F_awgn = fft(r_matrix_awgn(L_cp+1:end, :), Q) / sqrt(Q);
        
        % --- Case 2: Multipath with No EQ ---
        r_matrix_mp = reshape(r_n, Q + L_cp, L_data);
        r_F = fft(r_matrix_mp(L_cp+1:end, :), Q) / sqrt(Q);
        
        % --- Case 3: Multipath with ZF EQ ---
        h_F = fft(h, Q);
        I_hat_F = r_F ./ h_F;
        
        % 4. Detection & Error Counting
        
        % demodulation
        demod = @(x) int2bit(qamdemod(x(:), M, 'gray', 'UnitAveragePower', true), k);
        
        bits_awgn = demod(r_F_awgn);
        bits_mp   = demod(r_F);
        bits_zf   = demod(I_hat_F);
        
        num_errors_awgn  = num_errors_awgn  + biterr(tx_bits, bits_awgn);
        num_errors_mp    = num_errors_mp    + biterr(tx_bits, bits_mp);
        num_errors_mp_zf = num_errors_mp_zf + biterr(tx_bits, bits_zf);
        
        % Capture constellations for plotting (first realization of last SNR)
        if i == length(SNR_dB) && r == 1
            rx_const_awgn = r_F_awgn(:);
            rx_const_mp   = r_F(:);
            rx_const_eq   = I_hat_F(:);
        end
    end
    
    total_bits = num_bits * n_realizations;
    ber_awgn(i) = num_errors_awgn / total_bits;
    ber_mp_no_eq(i) = num_errors_mp / total_bits;
    ber_mp_zf(i) = num_errors_mp_zf / total_bits;

    fprintf('   -> BER (AWGN): %.2e | BER (MP): %.2e | BER (ZF): %.2e\n', ber_awgn(i), ber_mp_no_eq(i), ber_mp_zf(i));
end

%% Plotting Results

% Figure 1: BER Performance
EbNo_dB = SNR_dB - 10*log10(k);
ber_theo = berawgn(EbNo_dB, 'qam', M);

figure('Name', 'BER Comparison');
semilogy(SNR_dB, ber_theo, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Theoretical AWGN'); hold on;
semilogy(SNR_dB, ber_awgn, 'b-o', 'LineWidth', 1.5, 'DisplayName', 'Case 1: AWGN');
semilogy(SNR_dB, ber_mp_no_eq, 'r-^', 'LineWidth', 1.5, 'DisplayName', 'Case 2: Multipath (No EQ)');
semilogy(SNR_dB, ber_mp_zf, 'g-*', 'LineWidth', 1.5, 'DisplayName', 'Case 3: Multipath (ZF EQ)');
grid on; grid minor;
xlabel('SNR [dB]'); ylabel('BER');
title('Step 1: OFDMA BER Comparison');
legend('show', 'Location', 'southwest');
ylim([1e-5 1]);
saveas(gcf, 'step1_ber_comparison.png');

% Figure 2: Constellations at High SNR
figure('Name', 'Constellations at max SNR');
subplot(1,3,1); plot(rx_const_awgn, 'b.', 'MarkerSize', 1); title('Case 1: AWGN'); grid on; axis square; xlim([-2 2]); ylim([-2 2]);
subplot(1,3,2); plot(rx_const_mp, 'r.', 'MarkerSize', 1); title('Case 2: Multipath (No EQ)'); grid on; axis square; xlim([-2 2]); ylim([-2 2]);
subplot(1,3,3); plot(rx_const_eq, 'g.', 'MarkerSize', 1); title('Case 3: ZF EQ'); grid on; axis square; xlim([-2 2]); ylim([-2 2]);
saveas(gcf, 'step1_constellations.png');