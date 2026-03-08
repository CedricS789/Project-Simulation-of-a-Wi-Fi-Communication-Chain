clear; close all; clc;

%% Parameters
B = 160e6;              % Bandwidth
Q = 2048;               % Number of Subcarriers
L_cp = 256;             % Cyclic Prefix
L = L_cp;               % Channel Impulse Response Freq domain length. assumed fix and equal to L_cp. (L<<Lcp<<Q)
L_data = 100;           % Number of OFDM symbols
M = 16;                 % using 16-QAM
k = log2(M);
SNR_dB = -5:2:30;
n_realizations = 50; 
N_reflec = 1;

%% Preamble Generation
% Known preamble of 2 repeated OFDM symbols
M_preamble = 2; 
k_preamble = log2(M_preamble);
preamble_bits = randi([0 1], Q * k_preamble, 1);
p_F = qammod(bit2int(preamble_bits, k_preamble), M_preamble, 'gray', 'UnitAveragePower', true);     % preamble in frequency domain
p_t = ifft(p_F, Q) * sqrt(Q);                                                                       % preamble in time domain
p_cp = [p_t(end-2*L_cp+1:end); p_t; p_t];                                                           % adding cyclic prefix and concatenating the two symbols

%% Receiver Containers
ber_zf_td = zeros(length(SNR_dB), 1);
ber_zf_ls = zeros(length(SNR_dB), 1);
ber_zf_perfect = zeros(length(SNR_dB), 1);
mse_channel_ls = zeros(length(SNR_dB), 1);
mse_channel_td = zeros(length(SNR_dB), 1);

%% Simulation Loop
for i = 1:length(SNR_dB)
    snr = SNR_dB(i);
    fprintf('Simulating SNR: %d dB...\n', snr);
    
    num_errors_zf_td = 0;
    num_errors_zf_ls = 0;
    num_errors_zf_perfect = 0;
    cum_mse_h_ls = 0;
    cum_mse_h_td = 0;
    total_bits = 0;
    
    for r = 1:n_realizations
        
        %% 1. Transmitter
        num_bits_data = Q * L_data * k;
        tx_bits = randi([0 1], num_bits_data, 1);
        tx_syms = qammod(bit2int(tx_bits, k), M, 'gray', 'UnitAveragePower', true);
        
        % OFDM Modulation (Vectorized)
        I_F = reshape(tx_syms, Q, L_data);
        I_time = ifft(I_F, Q) * sqrt(Q);
        I_cp = [I_time(end-L_cp+1:end, :); I_time];
        I_n = I_cp(:);
        
        % Full Packet
        tx_signal = [p_cp; I_n];
        
        % 2. Channel & Noise
        taus = randperm(L_cp/2, N_reflec);                              % picks N_reflec random distincs delay between 0 and L_cp/2
        alphas = (randn(1, N_reflec) + 1i*randn(1, N_reflec)) * 0.5;    % picks N_reflec random complex amplitudes
        h = zeros(max(taus) + 1, 1);
        h(1) = 1;
        h(taus + 1) = alphas;
        h = h / norm(h); 
        
        rx_signal_clean = filter(h, 1, tx_signal);
        rx_signal = awgn(rx_signal_clean, snr, 'measured');
        
        %% 3. Receiver
        
        % Extract Preamble
        % We have [CP, P1, P2]
        r_p_cp = rx_signal(1:length(p_cp));
        
        % Remove CP
        r_preamble_signal = r_p_cp(2*L_cp+1:end);
        
        % Extract only the first symbol
        r_p1 = r_preamble_signal(1:Q);
        
        % FFT
        r_p_F = fft(r_p1, Q) / sqrt(Q);
        
        % Extract Data
        r_data_signal = rx_signal(length(p_cp)+1:end);
        r_data_mat_cp = reshape(r_data_signal, Q + L_cp, L_data);
        r_data_mat = r_data_mat_cp(L_cp+1:end, :);
        r_F = fft(r_data_mat, Q) / sqrt(Q);
        
        %% 4. Channel Estimation (LS)
        h_hat_F = r_p_F ./ p_F;
        
        % Time Domain Channel Estimation
        h_hat_time = ifft(h_hat_F, Q) * sqrt(Q);
        h_hat_time_clean = zeros(Q, 1);
        h_hat_time_clean(1:L_cp) = h_hat_time(1:L_cp);
        h_hat_F_TD = fft(h_hat_time_clean, Q) / sqrt(Q);
        
        % True Channel for MSE calculation
        h_F = fft(h, Q);
        
        % Calculate MSE for this realization
        cum_mse_h_ls = cum_mse_h_ls + mean(abs(h_hat_F - h_F).^2);
        cum_mse_h_td = cum_mse_h_td + mean(abs(h_hat_F_TD - h_F).^2);
        
        %% 5. Equalization
        
        % Zero Forcing with Time-Domain Estimated Channel
        h_est_mat_td = repmat(h_hat_F_TD, 1, L_data); 
        I_hat_ZF_TD = r_F ./ h_est_mat_td;

        % Zero Forcing with LS Estimated Channel
        h_est_mat_ls = repmat(h_hat_F, 1, L_data);
        I_hat_ZF_LS = r_F ./ h_est_mat_ls;

        % Zero Forcing with Perfect Channel
        h_perfect_mat = repmat(h_F, 1, L_data);
        I_hat_ZF_Perfect = r_F ./ h_perfect_mat;
        
        %% 6. Demodulation & Counting
        demod = @(x) int2bit(qamdemod(x(:), M, 'gray', 'UnitAveragePower', true), k);

        num_errors_zf_td      = num_errors_zf_td      + biterr(tx_bits, demod(I_hat_ZF_TD));
        num_errors_zf_ls      = num_errors_zf_ls      + biterr(tx_bits, demod(I_hat_ZF_LS));
        num_errors_zf_perfect = num_errors_zf_perfect + biterr(tx_bits, demod(I_hat_ZF_Perfect));
        
        total_bits = total_bits + num_bits_data;

        % Capture constellations for plotting (first realization of last SNR)
        if i == length(SNR_dB) && r == 1
            const_ls      = I_hat_ZF_LS(:);
            const_td      = I_hat_ZF_TD(:);
            const_perfect = I_hat_ZF_Perfect(:);
        end
        
    end
    
    ber_zf_td(i) = num_errors_zf_td / total_bits;
    ber_zf_ls(i) = num_errors_zf_ls / total_bits;
    ber_zf_perfect(i) = num_errors_zf_perfect / total_bits;
    mse_channel_ls(i) = cum_mse_h_ls / n_realizations;
    mse_channel_td(i) = cum_mse_h_td / n_realizations;

    fprintf('   -> BER (TD): %.2e | MSE (TD): %.2e\n', ber_zf_td(i), mse_channel_td(i));
end

%% Plotting Results

% Theoretical AWGN
EbNo_dB = SNR_dB - 10*log10(k);
ber_theo = berawgn(EbNo_dB, 'qam', M);

% Figure 1: BER Comparison
figure('Name', 'Step 2: Bit Error Rate (BER) Comparison');
semilogy(SNR_dB, ber_theo, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Theoretical AWGN (16-QAM)'); hold on;
semilogy(SNR_dB, ber_zf_ls, 'b-o', 'LineWidth', 1.5, 'DisplayName', 'ZF with LS Estimation');
semilogy(SNR_dB, ber_zf_td, 'r-s', 'LineWidth', 1.5, 'DisplayName', 'ZF with Time-Domain Estimation');
semilogy(SNR_dB, ber_zf_perfect, 'g-^', 'LineWidth', 1.5, 'DisplayName', 'ZF with Perfect Channel');
grid on; xlabel('SNR [dB]'); ylabel('Bit Error Rate (BER)');
title({'Step 2: BER Performance (Varied Channel Estimators)', ['16-QAM, CP=' num2str(L_cp) ', Bandwidth=' num2str(B/1e6) 'MHz']});
legend('Location', 'southwest'); ylim([1e-5 1]);
saveas(gcf, 'step2_ber_comparison.png');

% Figure 2: Channel Estimation MSE
% figure('Name', 'Step 2: Channel Estimation MSE (LS vs TD)');
% semilogy(SNR_dB, mse_channel_ls, 'b-o', 'LineWidth', 1.5, 'DisplayName', 'Least Squares (LS) Estimator'); hold on;
% semilogy(SNR_dB, mse_channel_td, 'r-s', 'LineWidth', 1.5, 'DisplayName', 'Time-Domain (TD) Denoising');
% grid on; xlabel('SNR [dB]'); ylabel('Mean Squared Error (MSE)');
% title({'Step 2: Channel Estimation Multi-Path MSE', 'Least Squares vs Time-Domain Smoothing'});
% legend('Location', 'southwest');
% saveas(gcf, 'step2_mse_comparison.png');

% Figure 3: Constellation Diagrams (High SNR)
figure('Name', 'Step 2: Constellation Diagrams');
subplot(1,3,1); 
plot(const_ls, 'b.', 'MarkerSize', 1); 
title('ZF (LS Est.)'); 
grid on; axis square; xlim([-2 2]); ylim([-2 2]); xlabel('I'); ylabel('Q');

subplot(1,3,2); 
plot(const_td, 'r.', 'MarkerSize', 1); 
title('ZF (TD Est.)'); 
grid on; axis square; xlim([-2 2]); ylim([-2 2]); xlabel('I'); ylabel('Q');

subplot(1,3,3); 
plot(const_perfect, 'g.', 'MarkerSize', 1); 
title('ZF (Perfect Channel)'); 
grid on; axis square; xlim([-2 2]); ylim([-2 2]); xlabel('I'); ylabel('Q');

sgtitle({'Step 2: Constellations (16-QAM)', ['SNR = ' num2str(SNR_dB(end)) ' dB']});
saveas(gcf, 'step2_constellations.png');