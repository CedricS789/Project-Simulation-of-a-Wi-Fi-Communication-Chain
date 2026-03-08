clear; close all; clc;

%% Parameters
B = 160e6;
L_data = 30; 
M = 16;
n_realizations = 50;

% Test Cases: N_sub, L_cp
test_cases = [
    2048, 256;
    2048, 16;
    64,   8;
    2048, 512;
];

num_cases = size(test_cases, 1);

%% Run Simulations
results = [];
for c = 1:num_cases
    N_sub = test_cases(c, 1);
    L_cp = test_cases(c, 2);
    
    label = sprintf('N=%d, CP=%d', N_sub, L_cp);
    fprintf('Running Case %d: %s...\n', c, label);
    
    [snr, b_awgn, b_mp, b_zf, c_awgn, c_mp, c_zf] = run_ofdma_simulation(B, N_sub, L_cp, L_data, M, n_realizations);
    fprintf('   -> Done (SNR range: %.1f to %.1f dB)\n', min(snr), max(snr));
    
    results(c).label = label;
    results(c).snr = snr;
    results(c).b_awgn = b_awgn;
    results(c).b_mp = b_mp;
    results(c).b_zf = b_zf;
    results(c).c_awgn = c_awgn;
    results(c).c_mp = c_mp;
    results(c).c_zf = c_zf;
end

%% Plotting - BER
fprintf('Generating BER Comparison Plot...\n');
figure('Name', 'Parameter Analysis - BER', 'Position', [100 100 1200 800]);
k = log2(M);

for c = 1:num_cases
    subplot(2, 2, c);
    
    EbNo_dB = results(c).snr - 10*log10(k);
    ber_theo = berawgn(EbNo_dB, 'qam', M);
    
    semilogy(results(c).snr, ber_theo, 'k--', 'LineWidth', 1.5); hold on;
    semilogy(results(c).snr, results(c).b_awgn, 'b-o', 'LineWidth', 1.5);
    semilogy(results(c).snr, results(c).b_mp, 'r-^', 'LineWidth', 1.5);
    semilogy(results(c).snr, results(c).b_zf, 'g-*', 'LineWidth', 1.5);
    
    grid on;
    title(['Case ' num2str(c) ': ' results(c).label]);
    xlabel('SNR [dB]'); ylabel('BER');
    ylim([1e-5 1]);
    if c == 1
        legend('Theory', 'AWGN', 'MP', 'MP (ZF)', 'Location', 'southwest');
    end
end
saveas(gcf, 'step1_parameter_ber_comparison.png');

%% Plotting - Constellations for AWGN
fprintf('Generating Constellation Plots...\n');
figure('Name', 'Parameter Analysis - Constellations (AWGN)', 'Position', [150 150 1000 800]);
for c = 1:num_cases
    subplot(2, 2, c);
    plot(results(c).c_awgn, 'b.', 'MarkerSize', 1);
    grid on; axis square; xlim([-2 2]); ylim([-2 2]);
    title(['Case ' num2str(c) ': ' results(c).label]);
end
saveas(gcf, 'step1_parameter_constellations_awgn.png');

%% Plotting - Constellations for MP No EQ
figure('Name', 'Parameter Analysis - Constellations (MP No EQ)', 'Position', [200 200 1000 800]);
for c = 1:num_cases
    subplot(2, 2, c);
    plot(results(c).c_mp, 'r.', 'MarkerSize', 1);
    grid on; axis square; xlim([-2 2]); ylim([-2 2]);
    title(['Case ' num2str(c) ': ' results(c).label]);
end
saveas(gcf, 'step1_parameter_constellations_mp_no_eq.png');

%% Plotting - Constellations for MP ZF
figure('Name', 'Parameter Analysis - Constellations (MP ZF)', 'Position', [250 250 1000 800]);
for c = 1:num_cases
    subplot(2, 2, c);
    plot(results(c).c_zf, 'g.', 'MarkerSize', 1);
    grid on; axis square; xlim([-2 2]); ylim([-2 2]);
    title(['Case ' num2str(c) ': ' results(c).label]);
end
saveas(gcf, 'step1_parameter_constellations_mp_zf.png');


%% Helper Function to run main1 pipeline
function [SNR_dB, ber_awgn, ber_mp_no_eq, ber_mp_zf, rx_const_awgn, rx_const_mp, rx_const_eq] = run_ofdma_simulation(B, N_sub, L_cp, L_data, M, n_realizations)

    k = log2(M);
    SNR_dB = -5:2:30;

    num_bits = N_sub * L_data * k;
    tx_bits = randi([0 1], num_bits, 1);
    tx_ints = bit2int(tx_bits, k);
    tx_syms = qammod(tx_ints, M, 'gray', 'UnitAveragePower', true);
    tx_matrix_freq = reshape(tx_syms, N_sub, L_data);

    tx_matrix_time = ifft(tx_matrix_freq, N_sub);
    tx_cp = [tx_matrix_time(end-L_cp+1:end, :); tx_matrix_time];
    tx_signal = tx_cp(:);

    ber_awgn = zeros(length(SNR_dB), 1);
    ber_mp_no_eq = zeros(length(SNR_dB), 1);
    ber_mp_zf = zeros(length(SNR_dB), 1);

    for i = 1:length(SNR_dB)
        snr = SNR_dB(i);
        fprintf('    [SNR %d dB] ', snr);
        if mod(i, 5) == 0, fprintf('\n'); end
        
        no_errors_awgn = 0;
        no_errors_mp = 0;
        no_errors_mp_zf = 0;

        for r = 1:n_realizations
            % Channel
            tau = randi([1, L_cp/2]);
            alpha = (randn + 1i*randn) * 0.5;
            h = zeros(tau + 1, 1); h(1) = 1; h(end) = alpha;
            h = h / norm(h);

            % Rx
            rx_awgn = awgn(tx_signal, snr, 'measured');
            rx_mp_clean = filter(h, 1, tx_signal);
            rx_mp = awgn(rx_mp_clean, snr, 'measured');

            % Demod Processing
            mat_awgn = reshape(rx_awgn, N_sub + L_cp, L_data);
            grid_awgn = fft(mat_awgn(L_cp+1:end, :), N_sub);
            
            mat_mp = reshape(rx_mp, N_sub + L_cp, L_data);
            grid_mp = fft(mat_mp(L_cp+1:end, :), N_sub);
            
            H_freq = fft(h, N_sub);
            grid_zf = grid_mp ./ H_freq;

            demod = @(x) qamdemod(x(:), M, 'gray', 'UnitAveragePower', true, 'OutputType', 'bit');

            bits_awgn = demod(grid_awgn);
            bits_mp   = demod(grid_mp);
            bits_zf   = demod(grid_zf);

            no_errors_awgn  = no_errors_awgn  + biterr(tx_bits, bits_awgn);
            no_errors_mp    = no_errors_mp    + biterr(tx_bits, bits_mp);
            no_errors_mp_zf = no_errors_mp_zf + biterr(tx_bits, bits_zf);

            if i == length(SNR_dB) && r == 1
                rx_const_awgn = grid_awgn(:);
                rx_const_mp   = grid_mp(:);
                rx_const_eq   = grid_zf(:);
            end
        end

        total_bits = num_bits * n_realizations;
        ber_awgn(i) = no_errors_awgn / total_bits;
        ber_mp_no_eq(i) = no_errors_mp / total_bits;
        ber_mp_zf(i) = no_errors_mp_zf / total_bits;
    end
end
