clear; close all; clc;

%% Parameters
B = 160e6;              % Bandwidth
Q = 2048;               % Number of Subcarriers
L_cp = 256;             % Cyclic Prefix
L_data = 50;            % Number of OFDM symbols
M = 16;                 % using 16-QAM
k = log2(M);
SNR_dB = -5:2:30;       % SNR range
n_realizations = 50;    % Realizations per SNR
N_reflec = 1;           % Number of multipath reflections
MaxDelay = 1;          % Random delay range
CFO_max = 100;            % Max CFO in Hz

% SIMO Configurations
Nr_list = [1, 2, 4];    % Number of Receive Antennas to test

%% Preamble Generation
M_preamble = 2; 
k_preamble = log2(M_preamble);
preamble_bits = randi([0 1], Q * k_preamble, 1);
p_F = qammod(bit2int(preamble_bits, k_preamble), M_preamble, 'gray', 'UnitAveragePower', true);
p_t = ifft(p_F, Q) * sqrt(Q);
p_cp = [p_t(end-L_cp+1:end); p_t; p_t];

%% Receiver Containers
ber_results = zeros(length(SNR_dB), length(Nr_list));

%% Simulation Loop
tic;
for i = 1:length(SNR_dB)
    snr = SNR_dB(i);
    fprintf('Simulating SNR: %d dB...\n', snr);
    
    num_errors = zeros(1, length(Nr_list));
    total_bits = 0;
    
    for r = 1:n_realizations
        
        % --- 1. Transmitter ---
        num_bits = Q * L_data * k;
        tx_bits = randi([0 1], num_bits, 1);
        tx_syms = qammod(bit2int(tx_bits, k), M, 'gray', 'UnitAveragePower', true);
        I_F = reshape(tx_syms, Q, L_data);
        
        % OFDM Mod
        I_time = ifft(I_F, Q) * sqrt(Q);
        I_cp = [I_time(end-L_cp+1:end, :); I_time];
        I_n = I_cp(:);
        
        tx_signal = [p_cp; I_n];
        
        % --- 2. Channel (MIMO Generation) ---
        % We generate the maximum number of antennas (4) and subset them later
        max_Nr = max(Nr_list);
        
        % Common distortions
        delay = randi([0, MaxDelay]);
        Delta_f = (rand() * 2 - 1) * CFO_max; 
        
        rx_antennas = zeros(length(tx_signal) + delay, max_Nr);
        
        for ant = 1:max_Nr
            % Independent Multipath for each antenna
            taus = randperm(L_cp/2, N_reflec);
            alphas = (randn(1, N_reflec) + 1i*randn(1, N_reflec)) * 0.5;
            h_time = zeros(max(taus) + 1, 1);
            h_time(1) = 1;
            h_time(taus + 1) = alphas;
            h_time = h_time / norm(h_time); 
            
            % Apply Channel
            rx_mp = filter(h_time, 1, tx_signal);
            
            % Apply Delay
            rx_delayed = [zeros(delay, 1); rx_mp];
            
            % Apply CFO
            t_vec = (0:length(rx_delayed)-1)' / B;
            cfo_rot = exp(1j * 2 * pi * Delta_f * t_vec);
            rx_cfo = rx_delayed .* cfo_rot;
            
            % AWGN with constant power
            sig_power = mean(abs(tx_signal).^2);
            noise_power = sig_power / (10^(snr/10));
            noise = sqrt(noise_power/2) * (randn(size(rx_cfo)) + 1j*randn(size(rx_cfo)));
            rx_antennas(:, ant) = rx_cfo + noise;
        end
        
        % --- 3. Processing for each SIMO case ---
        for idx_config = 1:length(Nr_list)
            Nr = Nr_list(idx_config);
            
            % Signal subset for this configuration
            r_n_set = rx_antennas(:, 1:Nr);
            
            % --- A. Independent Synchronization ---
            n_hats = zeros(Nr, 1);
            df_hats = zeros(Nr, 1);
            
            for ant = 1:Nr
                r_single = r_n_set(:, ant);
                [n_hat, df_hat] = sync(r_single, Q, L_cp, B);
                n_hats(ant) = n_hat;
                df_hats(ant) = df_hat;
            end
            
            % --- B. Averaging ---
            final_n_hat = round(mean(n_hats));
            final_df_hat = mean(df_hats);
            
            if r == 1
                fprintf('      [1x%d] Est TOA: %d (True: %d) | Est CFO: %.2f Hz (True: %.2f Hz)\n', ...
                    Nr, final_n_hat, delay, final_df_hat, Delta_f);
            end
            
            % Boundary check
            start_pkt = final_n_hat - L_cp;
            if start_pkt < 1, start_pkt = 1; end
            
            % --- C. Correction & Extraction ---
            % Containers for Frequency domain symbols and Channel Estimates
            R_k_set = zeros(Q, L_data, Nr);
            H_k_set = zeros(Q, L_data, Nr); % H_hat is repeated across symbols
            
            t_corr = (0:size(r_n_set, 1)-1)' / B;
            cfo_corr = exp(-1j * 2 * pi * final_df_hat * t_corr);
            
            for ant = 1:Nr
                % 1. CFO Correction
                r_corr = r_n_set(:, ant) .* cfo_corr;
                
                % 2. Frame Extraction & FFT
                [r_F_data, h_hat] = extract_frame(r_corr, start_pkt, L_cp, Q, L_data, length(p_cp), p_F);
                
                R_k_set(:, :, ant) = r_F_data;
                
                H_k_set(:, :, ant) = repmat(h_hat, 1, L_data);
            end
            
            % MRC
            num = sum(conj(H_k_set) .* R_k_set, 3);
            den = sum(abs(H_k_set).^2, 3);
            
            I_hat_mrc = num ./ den;
            
            % --- E. Detection ---
            bits_est = int2bit(qamdemod(I_hat_mrc(:), M, 'gray', 'UnitAveragePower', true), k);
            num_errors(idx_config) = num_errors(idx_config) + biterr(tx_bits, bits_est);
            
            % Capture constellations for plotting (first realization of last SNR)
            if i == length(SNR_dB) && r == 1
                const_data{idx_config} = I_hat_mrc(:);
            end
        end
        total_bits = total_bits + num_bits;
    end
    
    for idx_config = 1:length(Nr_list)
        ber_results(i, idx_config) = num_errors(idx_config) / total_bits;
    end
    
    fprintf('   -> BER 1x1: %.2e | BER 1x2: %.2e | BER 1x4: %.2e\n', ...
        ber_results(i, 1), ber_results(i, 2), ber_results(i, 3));
end
toc;

%% Plotting Results

% 1. BER Comparison
EbNo_dB = SNR_dB - 10*log10(k);
ber_theo = berawgn(EbNo_dB, 'qam', M);

figure('Name', 'Step 5: SIMO BER Comparison');
semilogy(SNR_dB, ber_theo, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Theoretical SISO'); hold on;
semilogy(SNR_dB, ber_results(:, 1), 'b-o', 'LineWidth', 1.5, 'DisplayName', '1x1 (SISO)');
semilogy(SNR_dB, ber_results(:, 2), 'm-^', 'LineWidth', 1.5, 'DisplayName', '1x2 MRC');
semilogy(SNR_dB, ber_results(:, 3), 'g-s', 'LineWidth', 1.5, 'DisplayName', '1x4 MRC');
grid on; xlabel('SNR [dB]'); ylabel('Bit Error Rate (BER)');
title({'Step 5: Diversity Gain with MRC', ...
       ['16-QAM, Rayleigh Multipath, Max CFO = ' num2str(CFO_max) ' Hz']});
legend('show', 'Location', 'southwest');
ylim([1e-6 1]);
saveas(gcf, 'step5_ber_simo.png');

% 2. Constellations
figure('Name', 'Step 5: Constellations');
subplot(1,3,1); plot(const_data{1}, 'b.', 'MarkerSize', 1); title('1x1 SISO'); axis square; grid on; xlim([-2 2]); ylim([-2 2]); xlabel('I'); ylabel('Q');
subplot(1,3,2); plot(const_data{2}, 'm.', 'MarkerSize', 1); title('1x2 MRC'); axis square; grid on; xlim([-2 2]); ylim([-2 2]); xlabel('I'); ylabel('Q');
subplot(1,3,3); plot(const_data{3}, 'g.', 'MarkerSize', 1); title('1x4 MRC'); axis square; grid on; xlim([-2 2]); ylim([-2 2]); xlabel('I'); ylabel('Q');
sgtitle({'Step 5: Constellation Diagrams (SIMO MRC)', ['SNR = ' num2str(SNR_dB(end)) ' dB, Max CFO = ' num2str(CFO_max) ' Hz']});
saveas(gcf, 'step5_constellations.png');


%% Local Functions

function [n_hat, df_hat] = sync(r_n, L_sync, L_cp, B)
    
    % Metric Calculation
    correlation_term = conj(r_n(1:end-L_sync)) .* r_n(1+L_sync:end);
    window = ones(L_sync, 1);
    A_n = filter(window, 1, correlation_term);
    
    energy_term = abs(r_n(1+L_sync:end)).^2;
    R_moving = filter(window, 1, energy_term);
    
    M_metric = (abs(A_n).^2) ./ (R_moving.^2);
    
    % Peak detection
    [~, max_idx] = max(M_metric);
    n_hat = max_idx - L_sync + 1;
    
    % Rough CFO Estimation
    P_value = A_n(max_idx);
    df_hat = angle(P_value) / (2 * pi * L_sync / B);
end

function [r_F_data, h_hat] = extract_frame(rx_sig, start_idx, L_cp, Q, L_data, p_len, p_F)
    
    expected_len = p_len + (Q+L_cp)*L_data;
    segment = rx_sig(start_idx : end);
    if length(segment) < expected_len
        segment = [segment; zeros(expected_len - length(segment), 1)];
    end
    segment = segment(1:expected_len);
    
    % Preamble
    p_rx = segment(1:p_len);
    r_P1 = p_rx(L_cp+1 : L_cp+Q);
    r_P1_F = fft(r_P1, Q) / sqrt(Q);
    
    % LS Channel Estimation
    h_hat = r_P1_F ./ p_F;
    
    % Data
    d_rx = segment(p_len+1 : end);
    d_mat = reshape(d_rx, Q+L_cp, L_data);
    d_mat_no_cp = d_mat(L_cp+1:end, :);
    
    r_F_data = fft(d_mat_no_cp, Q) / sqrt(Q);
end
