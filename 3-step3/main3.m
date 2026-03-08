clear; close all; clc;

%% Parameters
B = 160e6;              % Bandwidth
Q = 2048;               % Number of Subcarriers
L_cp = 256;             % Cyclic Prefix
L = L_cp;               % Channel Impulse Response length
L_data = 100;           % Number of OFDM symbols
M = 16;                 % using 16-QAM
k = log2(M);
SNR_dB = -5:2:30;
n_realizations =50;    % Reduced for speed, can be increased
N_reflec = 1;           % Number of reflections
MaxDelay = Q;

%% Preamble Generation
M_preamble = 2; 
k_preamble = log2(M_preamble);
preamble_bits = randi([0 1], Q * k_preamble, 1);
p_F = qammod(bit2int(preamble_bits, k_preamble), M_preamble, 'gray', 'UnitAveragePower', true);
p_t = ifft(p_F, Q) * sqrt(Q);
p_cp = [p_t(end-L_cp+1:end); p_t; p_t];

%% Receiver Containers
ber_zf_td = zeros(length(SNR_dB), 1);
ber_zf_ls = zeros(length(SNR_dB), 1);
ber_zf_perfect = zeros(length(SNR_dB), 1);
mse_channel_ls = zeros(length(SNR_dB), 1);
mse_channel_td = zeros(length(SNR_dB), 1);

saved_metric = [];
saved_delay = 0;
saved_n_hat = 0;

%% Simulation Loop
tic;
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
        
        % Transmitter
        num_bits_data = Q * L_data * k;
        tx_bits = randi([0 1], num_bits_data, 1);
        tx_syms = qammod(bit2int(tx_bits, k), M, 'gray', 'UnitAveragePower', true);
        
        I_F = reshape(tx_syms, Q, L_data);
        I_time = ifft(I_F, Q) * sqrt(Q);
        I_cp = [I_time(end-L_cp+1:end, :); I_time];
        I_n = I_cp(:);
        
        tx_signal = [p_cp; I_n];
        
        % Channel & Noise
        delay = randi([0, MaxDelay]); 
        
        taus = randperm(L_cp/2, N_reflec);
        alphas = (randn(1, N_reflec) + 1i*randn(1, N_reflec)) * 0.5;
        h_time = zeros(max(taus) + 1, 1);
        h_time(1) = 1;
        h_time(taus + 1) = alphas;
        h_time = h_time / norm(h_time); 
        
        rx_signal_clean = filter(h_time, 1, tx_signal);
        
        rx_delayed = [zeros(delay, 1); rx_signal_clean]; % Add delay
        r_n = awgn(rx_delayed, snr, 'measured');        % Add noise
        
        % Synchronization
        L_sync = Q;
        rx_len = length(r_n);
        
        correlation_term = conj(r_n(1:end-L_sync)) .* r_n(1+L_sync:end);
        energy_term = abs(r_n(1+L_sync:end)).^2;
        
        A_n = filter(ones(L_sync, 1), 1, correlation_term);
        R_moving = filter(ones(L_sync, 1), 1, energy_term);
        
        M_metric = (abs(A_n).^2) ./ (R_moving.^2);
        
        [~, max_idx] = max(M_metric);
        n_hat = max_idx - L_sync + 1; % Estimated delay
        
        if r == 1
            fprintf('   Estimated TOA (n_hat): %d | True Delay: %d\n', n_hat, delay);
        end
        
        if i == 1 && r == 1
            saved_metric = M_metric;    % Save the metric for the first realization
            saved_delay = delay;        % Save the delay for the first realization
            saved_n_hat = n_hat;        % Save the estimated delay for the first realization
        end
        
        start_pkt = n_hat - L_cp - 20; 
        if start_pkt < 1, start_pkt = 1; end
        
        rx_sync = r_n(start_pkt:end);
        
        expected_length = length(p_cp) + length(I_n);
        if length(rx_sync) < expected_length
             rx_sync = [rx_sync; zeros(expected_length - length(rx_sync), 1)];
        end
        rx_sync = rx_sync(1:expected_length);

        % Receiver Processing
        r_p_cp = rx_sync(1:length(p_cp));
        r_preamble_no_cp = r_p_cp(L_cp+1:end);
        r_p1 = r_preamble_no_cp(1:Q);
        
        r_p_F = fft(r_p1, Q) / sqrt(Q);
        
        r_data_signal = rx_sync(length(p_cp)+1:end);
        r_data_mat_cp = reshape(r_data_signal, Q + L_cp, L_data);
        r_data_mat = r_data_mat_cp(L_cp+1:end, :);
        r_F = fft(r_data_mat, Q) / sqrt(Q);
        
        % Channel Estimation
        h_hat_F = r_p_F ./ p_F;
        
        h_hat_time = ifft(h_hat_F, Q) * sqrt(Q);
        h_hat_time_clean = zeros(Q, 1);
        h_hat_time_clean(1:L_cp) = h_hat_time(1:L_cp);
        h_hat_F_TD = fft(h_hat_time_clean, Q) / sqrt(Q);
        
        % Perfect channel must account (phase rotate) for timing offset 
        offset = start_pkt - 1 - delay;
        h_F_perfect = fft(h_time, Q) .* exp(1j * 2*pi * (0:Q-1)' * offset / Q);

        cum_mse_h_ls = cum_mse_h_ls + mean(abs(h_hat_F - h_F_perfect).^2);
        cum_mse_h_td = cum_mse_h_td + mean(abs(h_hat_F_TD - h_F_perfect).^2);
        
        % Equalization
        h_est_mat_td = repmat(h_hat_F_TD, 1, L_data);
        I_hat_ZF_TD = r_F ./ h_est_mat_td;
        
        h_est_mat_ls = repmat(h_hat_F, 1, L_data);
        I_hat_ZF_LS = r_F ./ h_est_mat_ls;

        h_perfect_mat = repmat(h_F_perfect, 1, L_data);
        I_hat_ZF_Perfect = r_F ./ h_perfect_mat;
        
        % Demodulation
        demod = @(x) int2bit(qamdemod(x(:), M, 'gray', 'UnitAveragePower', true), k);
        
        num_errors_zf_td      = num_errors_zf_td      + biterr(tx_bits, demod(I_hat_ZF_TD));
        num_errors_zf_ls      = num_errors_zf_ls      + biterr(tx_bits, demod(I_hat_ZF_LS));
        num_errors_zf_perfect = num_errors_zf_perfect + biterr(tx_bits, demod(I_hat_ZF_Perfect));
        
        total_bits = total_bits + num_bits_data;
    end
    
    ber_zf_td(i) = num_errors_zf_td / total_bits;
    ber_zf_ls(i) = num_errors_zf_ls / total_bits;
    ber_zf_perfect(i) = num_errors_zf_perfect / total_bits;
    mse_channel_ls(i) = cum_mse_h_ls / n_realizations;
    mse_channel_td(i) = cum_mse_h_td / n_realizations;
    
    fprintf('   -> BER (TD): %.2e | MSE (TD): %.2e\n', ber_zf_td(i), mse_channel_td(i));
end
toc;

%% Plotting Results

% Theoretical AWGN
EbNo_dB = SNR_dB - 10*log10(k);
ber_theo = berawgn(EbNo_dB, 'qam', M);

% 1. Timing Metric Plot
figure('Name', 'Step 3: Timing Metric');
plot(saved_metric, 'b', 'LineWidth', 1.5); hold on;
xline(saved_n_hat + Q -1, 'r--', 'Estimated Peak');
xline(saved_delay + L_cp + 1, 'g', 'True Start of A');
grid on; 
title({'Step 3: Timing Metric (1 Realization)', ['True Delay = ' num2str(saved_delay) ' samples']}); 
xlabel('Sample Index'); ylabel('Magnitude M(d)');
legend('Metric M(d)', 'Estimated Peak (n\_hat)', 'True Start (Preamble)', 'Location', 'best');
saveas(gcf, 'step3_timing_metric.png');

% 2. BER Comparison
figure('Name', 'Step 3: BER Performance');
semilogy(SNR_dB, ber_theo, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Theoretical AWGN (16-QAM)'); hold on;
semilogy(SNR_dB, ber_zf_ls, 'b-o', 'LineWidth', 1.5, 'DisplayName', 'ZF (LS Est.) + Timing Sync');
semilogy(SNR_dB, ber_zf_td, 'r-s', 'LineWidth', 1.5, 'DisplayName', 'ZF (TD Est.) + Timing Sync');
semilogy(SNR_dB, ber_zf_perfect, 'g-^', 'LineWidth', 1.5, 'DisplayName', 'ZF (Perfect Chan & Timing)');
grid on; xlabel('SNR [dB]'); ylabel('Bit Error Rate (BER)');
title({'Step 3: BER Performance after Timing Sync', '16-QAM, Random Delay, Multipath Channel'});
legend('Location', 'southwest'); ylim([1e-5 1]);
saveas(gcf, 'step3_ber_comparison.png');

% 3. MSE Comparison
figure('Name', 'Step 3: MSE');
semilogy(SNR_dB, mse_channel_ls, 'b-o', 'LineWidth', 1.5, 'DisplayName', 'LS Estimator (with Sync Offset)'); hold on;
semilogy(SNR_dB, mse_channel_td, 'r-s', 'LineWidth', 1.5, 'DisplayName', 'TD Estimator (with Sync Offset)');
grid on; xlabel('SNR [dB]'); ylabel('Mean Squared Error (MSE)');
title({'Step 3: Channel Estimation MSE', 'Sensitivity to Remaining Timing Offsets'});
legend('Location', 'southwest');
saveas(gcf, 'step3_mse_comparison.png');