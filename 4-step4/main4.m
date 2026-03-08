%% STEP 4: Frequency Acquisition and Tracking
% Addresses CFO impact, rough/fine acquisition, and range analysis

%% Part A: CFO Impact vs Symbol Size
fprintf('=== PART A: CFO Impact vs OFDM Symbol Size ===\n');

B = 160e6;
Q_values = [512, 1024, 2048, 4096];
L_data = 100;
M = 16;
k = log2(M);
SNR_test = 20;
n_realizations = 50;
CFO_test = 10e3;

ber_vs_Q = zeros(length(Q_values), 1);

for q_idx = 1:length(Q_values)
    Q = Q_values(q_idx);
    L_cp = round(Q/8);

    fprintf('Testing Q = %d (Symbol duration = %.2f us)...\n', Q, Q/B*1e6);

    % Preamble
    M_preamble = 2;
    k_preamble = log2(M_preamble);
    preamble_bits = randi([0 1], Q * k_preamble, 1);
    p_F = qammod(bit2int(preamble_bits, k_preamble), M_preamble, 'gray', 'UnitAveragePower', true);
    p_t = ifft(p_F, Q) * sqrt(Q);
    p_cp = [p_t(end-L_cp+1:end); p_t; p_t];

    num_errors = 0;
    total_bits = 0;

    for r = 1:n_realizations
        % Transmitter
        tx_bits = randi([0 1], Q * L_data * k, 1);
        tx_syms = qammod(bit2int(tx_bits, k), M, 'gray', 'UnitAveragePower', true);
        I_F = reshape(tx_syms, Q, L_data);
        I_time = ifft(I_F, Q) * sqrt(Q);
        I_cp = [I_time(end-L_cp+1:end, :); I_time];
        I_n = I_cp(:);
        tx_signal = [p_cp; I_n];

        % Multipath Channel
        N_reflec = 2;
        taus = randperm(round(L_cp/2), N_reflec);
        alphas = (randn(1, N_reflec) + 1i*randn(1, N_reflec)) * 0.5;
        h_time = zeros(max(taus) + 1, 1);
        h_time(1) = 1;
        h_time(taus + 1) = alphas;
        h_time = h_time / norm(h_time);
        rx_mp = filter(h_time, 1, tx_signal);

        % CFO
        t_vec = (0:length(rx_mp)-1)' / B;
        cfo_rot = exp(1j * 2 * pi * CFO_test * t_vec);
        rx_cfo = rx_mp .* cfo_rot;

        % AWGN
        r_n = awgn(rx_cfo, SNR_test, 'measured');

        % Receiver (No Correction)
        preamble_len = length(p_cp);
        data_start = preamble_len + 1;
        d_rx = r_n(data_start:end);

        expected_samples = (Q + L_cp) * L_data;
        if length(d_rx) < expected_samples
            d_rx = [d_rx; zeros(expected_samples - length(d_rx), 1)];
        end
        d_rx = d_rx(1:expected_samples);

        d_mat = reshape(d_rx, Q+L_cp, L_data);
        d_mat_no_cp = d_mat(L_cp+1:end, :);
        r_F_data = fft(d_mat_no_cp, Q) / sqrt(Q);

        % Channel Estimation
        r_P1 = r_n(L_cp+1 : L_cp+Q);
        r_P1_F = fft(r_P1, Q) / sqrt(Q);
        h_hat = r_P1_F ./ p_F;

        % Equalization
        h_mat = repmat(h_hat, 1, L_data);
        I_hat = r_F_data ./ h_mat;

        % Demodulation
        rx_bits = int2bit(qamdemod(I_hat(:), M, 'gray', 'UnitAveragePower', true), k);
        num_errors = num_errors + biterr(tx_bits, rx_bits);
        total_bits = total_bits + length(tx_bits);
    end

    ber_vs_Q(q_idx) = num_errors / total_bits;
    fprintf('  -> BER = %.4e (Symbol duration increases, CFO rotation increases)\n', ber_vs_Q(q_idx));
end

% Plot: BER vs Symbol Size
figure('Name', 'Part A: CFO Impact vs Symbol Size');
T_symbol = Q_values / B * 1e6;
semilogy(T_symbol, ber_vs_Q, 'b-o', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
xlabel('OFDM Symbol Duration (\mus)');
ylabel('Bit Error Rate');
title({'CFO Impact vs Symbol Size', ...
       sprintf('Fixed CFO = %.1f kHz, SNR = %d dB', CFO_test/1e3, SNR_test)});
saveas(gcf, 'step4_cfo_vs_symbol_size.png');

%% Part B: Rough and Fine CFO Correction
fprintf('\n=== PART B: Rough and Fine CFO Correction ===\n');

Q = 2048;
L_cp = 256;
CFO_max = 5e3;

% Pilot Configuration
pilot_indices = round(linspace(10, Q-10, 8));
pilot_val = 1+1j;

% Preamble
M_preamble = 2;
k_preamble = log2(M_preamble);
preamble_bits = randi([0 1], Q * k_preamble, 1);
p_F = qammod(bit2int(preamble_bits, k_preamble), M_preamble, 'gray', 'UnitAveragePower', true);
p_t = ifft(p_F, Q) * sqrt(Q);
p_cp = [p_t(end-L_cp+1:end); p_t; p_t];

SNR_dB = -5:5:30;
n_realizations = 20;

% Containers
mean_mse_cfo = zeros(length(SNR_dB), 1);
ber_cfo_uncorrected = zeros(length(SNR_dB), 1);
ber_cfo_rough = zeros(length(SNR_dB), 1);
ber_cfo_fine = zeros(length(SNR_dB), 1);

rx_const_uncorrected = [];
rx_const_rough = [];
rx_const_fine = [];

tic;
for i = 1:length(SNR_dB)
    snr = SNR_dB(i);
    fprintf('Simulating SNR: %d dB...\n', snr);

    mse_accum = 0;
    num_errors_uncorrected = 0;
    num_errors_rough = 0;
    num_errors_fine = 0;
    total_data_bits = 0;

    for r = 1:n_realizations
        % Transmitter with pilots
        num_data_carriers = Q - length(pilot_indices);
        num_bits_data = num_data_carriers * L_data * k;
        tx_bits = randi([0 1], num_bits_data, 1);
        tx_data_syms = qammod(bit2int(tx_bits, k), M, 'gray', 'UnitAveragePower', true);

        full_grid = zeros(Q, L_data);
        is_pilot = false(Q, 1);
        is_pilot(pilot_indices) = true;
        full_grid(is_pilot, :) = pilot_val;
        full_grid(~is_pilot, :) = reshape(tx_data_syms, num_data_carriers, L_data);
        I_F = full_grid;

        I_time = ifft(I_F, Q) * sqrt(Q);
        I_cp = [I_time(end-L_cp+1:end, :); I_time];
        I_n = I_cp(:);
        tx_signal = [p_cp; I_n];

        % Channel
        N_reflec = 2;
        taus = randperm(L_cp/2, N_reflec);
        alphas = (randn(1, N_reflec) + 1i*randn(1, N_reflec)) * 0.5;
        h_time = zeros(max(taus) + 1, 1);
        h_time(1) = 1;
        h_time(taus + 1) = alphas;
        h_time = h_time / norm(h_time);
        rx_mp = filter(h_time, 1, tx_signal);

        % Random Delay
        MaxDelay = 100;
        delay = randi([0, MaxDelay]);
        rx_delayed = [zeros(delay, 1); rx_mp];

        % CFO
        Delta_f = (rand() * 2 - 1) * CFO_max;
        t_vec = (0:length(rx_delayed)-1)' / B;
        cfo_rot = exp(1j * 2 * pi * Delta_f * t_vec);
        rx_cfo = rx_delayed .* cfo_rot;

        % AWGN
        r_n = awgn(rx_cfo, snr, 'measured');

        % Time Sync
        L_sync = Q;
        correlation_term = conj(r_n(1:end-L_sync)) .* r_n(1+L_sync:end);
        window = ones(L_sync, 1);
        A_n = filter(window, 1, correlation_term);
        energy_term = abs(r_n(1+L_sync:end)).^2;
        R_moving = filter(window, 1, energy_term);
        M_metric = (abs(A_n).^2) ./ (R_moving.^2);
        [~, max_idx] = max(M_metric);
        n_hat = max_idx - L_sync + 1;
        start_pkt = max(1, n_hat - L_cp);

        % Rough CFO Estimation
        P_value = A_n(max_idx);
        est_Delta_f = angle(P_value) / (2 * pi * Q / B);
        mse_accum = mse_accum + (est_Delta_f - Delta_f)^2;

        % Rough Correction
        t_corr = (0:length(r_n)-1)' / B;
        correction_rough = exp(-1j * 2 * pi * est_Delta_f * t_corr);
        r_n_rough = r_n .* correction_rough;

        % Processing
        process_rx = @(sig, start_idx) extract_frame(sig, start_idx, L_cp, Q, L_data, length(p_cp), p_F);

        [r_F_unc, h_hat_unc] = process_rx(r_n, start_pkt);
        [r_F_rough, h_hat_rough] = process_rx(r_n_rough, start_pkt);

        % Fine Tracking
        r_F_fine = r_F_rough;
        rx_pilots = r_F_rough(is_pilot, :);
        phase_err_sym = angle(mean(conj(rx_pilots) .* pilot_val, 1));
        phase_corr_mat = exp(-1j * phase_err_sym);
        phase_corr_mat = repmat(phase_corr_mat, Q, 1);
        r_F_fine = r_F_rough .* phase_corr_mat;

        % Equalization
        I_hat_unc   = equalise_zf(r_F_unc, h_hat_unc, is_pilot);
        I_hat_rough = equalise_zf(r_F_rough, h_hat_rough, is_pilot);
        I_hat_fine  = equalise_zf(r_F_fine, h_hat_rough, is_pilot);

        % Demodulation
        demod = @(x) int2bit(qamdemod(x(:), M, 'gray', 'UnitAveragePower', true), k);
        bits_unc = demod(I_hat_unc);
        bits_rough = demod(I_hat_rough);
        bits_fine = demod(I_hat_fine);

        num_errors_uncorrected = num_errors_uncorrected + biterr(tx_bits, bits_unc);
        num_errors_rough = num_errors_rough + biterr(tx_bits, bits_rough);
        num_errors_fine  = num_errors_fine + biterr(tx_bits, bits_fine);
        total_data_bits = total_data_bits + num_bits_data;

        % Store constellations (highest SNR, first realization)
        if i == length(SNR_dB) && r == 1
            rx_const_uncorrected = I_hat_unc(:);
            rx_const_rough = I_hat_rough(:);
            rx_const_fine = I_hat_fine(:);
        end
    end

    mean_mse_cfo(i) = mse_accum / n_realizations;
    ber_cfo_uncorrected(i) = num_errors_uncorrected / total_data_bits;
    ber_cfo_rough(i) = num_errors_rough / total_data_bits;
    ber_cfo_fine(i) = num_errors_fine / total_data_bits;

    fprintf('   -> MSE(CFO): %.2e | BER(Rough): %.2e | BER(Fine): %.2e\n', ...
            mean_mse_cfo(i), ber_cfo_rough(i), ber_cfo_fine(i));
end
toc;

% Plot: CFO MSE
figure('Name', 'Part B: CFO Estimation MSE');
semilogy(SNR_dB, mean_mse_cfo, 'b-o', 'LineWidth', 1.5);
grid on; xlabel('SNR [dB]'); ylabel('MSE [Hz^2]');
title({'CFO Estimation Accuracy', ['Max CFO = ' num2str(CFO_max/1e3) ' kHz']});
saveas(gcf, 'step4_cfo_mse.png');

% Plot: BER Comparison
EbNo_dB = SNR_dB - 10*log10(k);
ber_theo = berawgn(EbNo_dB, 'qam', M);

figure('Name', 'Part B: BER Performance');
semilogy(SNR_dB, ber_theo, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Theoretical AWGN'); hold on;
semilogy(SNR_dB, ber_cfo_uncorrected, 'r-^', 'LineWidth', 1.5, 'DisplayName', 'Uncorrected CFO');
semilogy(SNR_dB, ber_cfo_rough, 'b-o', 'LineWidth', 1.5, 'DisplayName', 'Rough Correction');
semilogy(SNR_dB, ber_cfo_fine, 'g-s', 'LineWidth', 1.5, 'DisplayName', 'Fine Tracking');
grid on; xlabel('SNR [dB]'); ylabel('BER');
title('BER Performance with CFO Correction');
legend('show', 'Location', 'southwest');
ylim([1e-5 1]);
saveas(gcf, 'step4_ber_comparison.png');

% Plot: Constellations
figure('Name', 'Part B: Constellations');
subplot(1,3,1); plot(rx_const_uncorrected, 'r.', 'MarkerSize', 1);
title('Uncorrected CFO'); axis square; grid on; xlim([-2 2]); ylim([-2 2]);
xlabel('I'); ylabel('Q');

subplot(1,3,2); plot(rx_const_rough, 'b.', 'MarkerSize', 1);
title('Rough Correction'); axis square; grid on; xlim([-2 2]); ylim([-2 2]);
xlabel('I'); ylabel('Q');

subplot(1,3,3); plot(rx_const_fine, 'g.', 'MarkerSize', 1);
title('Fine Tracking'); axis square; grid on; xlim([-2 2]); ylim([-2 2]);
xlabel('I'); ylabel('Q');

sgtitle({'Constellation Diagrams', ...
         ['SNR = ' num2str(SNR_dB(end)) ' dB, Max CFO = ' num2str(CFO_max/1e3) ' kHz']});
saveas(gcf, 'step4_constellations.png');

%% Part C: Affordable CFO Range Analysis
fprintf('\n=== PART C: Affordable CFO Range Analysis ===\n');

CFO_max_range = [0.1e3, 0.5e3, 1e3, 5e3, 10e3, 20e3, 30e3, 40e3, 50e3];
SNR_fixed = 25;
n_realizations_cfo = 30;

ber_vs_cfo_rough = zeros(length(CFO_max_range), 1);
ber_vs_cfo_fine = zeros(length(CFO_max_range), 1);
mse_vs_cfo = zeros(length(CFO_max_range), 1);

% Theoretical Limits
subcarrier_spacing = B / Q;
theoretical_limit_SC = subcarrier_spacing / 2;

fprintf('Subcarrier spacing: %.2f kHz\n', subcarrier_spacing/1e3);
fprintf('Theoretical S&C limit: ±%.2f kHz\n', theoretical_limit_SC/1e3);

for cfo_idx = 1:length(CFO_max_range)
    CFO_max_test = CFO_max_range(cfo_idx);
    fprintf('Testing CFO_max = %.1f kHz...\n', CFO_max_test/1e3);

    mse_accum = 0;
    num_errors_rough = 0;
    num_errors_fine = 0;
    total_bits = 0;

    for r = 1:n_realizations_cfo
        % Transmitter with pilots
        num_data_carriers = Q - length(pilot_indices);
        num_bits_data = num_data_carriers * L_data * k;
        tx_bits = randi([0 1], num_bits_data, 1);
        tx_data_syms = qammod(bit2int(tx_bits, k), M, 'gray', 'UnitAveragePower', true);

        full_grid = zeros(Q, L_data);
        is_pilot = false(Q, 1);
        is_pilot(pilot_indices) = true;
        full_grid(is_pilot, :) = pilot_val;
        full_grid(~is_pilot, :) = reshape(tx_data_syms, num_data_carriers, L_data);
        I_F = full_grid;

        I_time = ifft(I_F, Q) * sqrt(Q);
        I_cp = [I_time(end-L_cp+1:end, :); I_time];
        I_n = I_cp(:);
        tx_signal = [p_cp; I_n];

        % Channel
        N_reflec = 2;
        taus = randperm(L_cp/2, N_reflec);
        alphas = (randn(1, N_reflec) + 1i*randn(1, N_reflec)) * 0.5;
        h_time = zeros(max(taus) + 1, 1);
        h_time(1) = 1;
        h_time(taus + 1) = alphas;
        h_time = h_time / norm(h_time);
        rx_mp = filter(h_time, 1, tx_signal);

        % CFO with variable range
        Delta_f = (rand() * 2 - 1) * CFO_max_test;
        t_vec = (0:length(rx_mp)-1)' / B;
        cfo_rot = exp(1j * 2 * pi * Delta_f * t_vec);
        rx_cfo = rx_mp .* cfo_rot;

        % AWGN
        r_n = awgn(rx_cfo, SNR_fixed, 'measured');

        % Time Sync
        L_sync = Q;
        correlation_term = conj(r_n(1:end-L_sync)) .* r_n(1+L_sync:end);
        window = ones(L_sync, 1);
        A_n = filter(window, 1, correlation_term);
        energy_term = abs(r_n(1+L_sync:end)).^2;
        R_moving = filter(window, 1, energy_term);
        M_metric = (abs(A_n).^2) ./ (R_moving.^2);
        [~, max_idx] = max(M_metric);
        n_hat = max_idx - L_sync + 1;
        start_pkt = max(1, n_hat - L_cp);

        % Rough CFO Estimation
        P_value = A_n(max_idx);
        est_Delta_f = angle(P_value) / (2 * pi * Q / B);
        mse_accum = mse_accum + (est_Delta_f - Delta_f)^2;

        % Rough Correction
        t_corr = (0:length(r_n)-1)' / B;
        correction_rough = exp(-1j * 2 * pi * est_Delta_f * t_corr);
        r_n_rough = r_n .* correction_rough;

        % Process
        [r_F_rough, h_hat_rough] = extract_frame(r_n_rough, start_pkt, L_cp, Q, L_data, length(p_cp), p_F);

        % Fine Tracking
        r_F_fine = r_F_rough;
        rx_pilots = r_F_rough(is_pilot, :);
        phase_err_sym = angle(mean(conj(rx_pilots) .* pilot_val, 1));
        phase_corr_mat = exp(-1j * phase_err_sym);
        phase_corr_mat = repmat(phase_corr_mat, Q, 1);
        r_F_fine = r_F_rough .* phase_corr_mat;

        % Equalization
        I_hat_rough = equalise_zf(r_F_rough, h_hat_rough, is_pilot);
        I_hat_fine  = equalise_zf(r_F_fine, h_hat_rough, is_pilot);

        % Demodulation
        demod = @(x) int2bit(qamdemod(x(:), M, 'gray', 'UnitAveragePower', true), k);
        bits_rough = demod(I_hat_rough);
        bits_fine = demod(I_hat_fine);

        num_errors_rough = num_errors_rough + biterr(tx_bits, bits_rough);
        num_errors_fine  = num_errors_fine + biterr(tx_bits, bits_fine);
        total_bits = total_bits + num_bits_data;
    end

    mse_vs_cfo(cfo_idx) = mse_accum / n_realizations_cfo;
    ber_vs_cfo_rough(cfo_idx) = num_errors_rough / total_bits;
    ber_vs_cfo_fine(cfo_idx) = num_errors_fine / total_bits;

    fprintf('   -> MSE: %.2e | BER(Rough): %.2e | BER(Fine): %.2e\n', ...
            mse_vs_cfo(cfo_idx), ber_vs_cfo_rough(cfo_idx), ber_vs_cfo_fine(cfo_idx));
end

% Plot: BER vs CFO Range
figure('Name', 'Part C: Affordable CFO Range');
semilogx(CFO_max_range/1e3, ber_vs_cfo_rough, 'b-o', 'LineWidth', 2, 'MarkerSize', 8, 'DisplayName', 'Rough Correction'); hold on;
semilogx(CFO_max_range/1e3, ber_vs_cfo_fine, 'g-s', 'LineWidth', 2, 'MarkerSize', 8, 'DisplayName', 'Fine Tracking');
xline(theoretical_limit_SC/1e3, 'r--', 'LineWidth', 2, 'DisplayName', 'S&C Limit (±0.5\Deltaf)');
grid on;
xlabel('Maximum CFO [kHz]');
ylabel('Bit Error Rate');
title({'Affordable CFO Range Analysis', sprintf('SNR = %d dB, Q = %d', SNR_fixed, Q)});
legend('show', 'Location', 'northwest');
ylim([1e-6 1]);
saveas(gcf, 'step4_cfo_range_analysis.png');

% Plot: MSE vs CFO Range
figure('Name', 'Part C: CFO Estimation Error vs Range');
loglog(CFO_max_range/1e3, mse_vs_cfo, 'b-o', 'LineWidth', 2, 'MarkerSize', 8); hold on;
xline(theoretical_limit_SC/1e3, 'r--', 'LineWidth', 2, 'DisplayName', 'S&C Limit');
grid on;
xlabel('Maximum CFO [kHz]');
ylabel('CFO Estimation MSE [Hz^2]');
title({'CFO Estimation Degradation vs Range', 'dl & Cox Limitations'});
legend('MSE', 'S&C Limit (±0.5\Deltaf)', 'Location', 'northwest');
saveas(gcf, 'step4_cfo_mse_vs_range.png');

fprintf('\n=== Step 4 Complete Simulation Finished ===\n');

%% Local Functions
function [r_F_data, h_hat] = extract_frame(rx_sig, start_idx, L_cp, Q, L_data, p_len, p_F)
    expected_len = p_len + (Q+L_cp)*L_data;
    segment = rx_sig(start_idx : end);
    if length(segment) < expected_len
        segment = [segment; zeros(expected_len - length(segment), 1)];
    end
    segment = segment(1:expected_len);

    p_rx = segment(1:p_len);
    r_P1 = p_rx(L_cp+1 : L_cp+Q);
    r_P1_F = fft(r_P1, Q) / sqrt(Q);
    h_hat = r_P1_F ./ p_F;

    d_rx = segment(p_len+1 : end);
    d_mat = reshape(d_rx, Q+L_cp, L_data);
    d_mat_no_cp = d_mat(L_cp+1:end, :);
    r_F_data = fft(d_mat_no_cp, Q) / sqrt(Q);
end

function I_hat = equalise_zf(r_F, h_hat, is_pilot)
    h_mat = repmat(h_hat, 1, size(r_F, 2));
    I_hat_full = r_F ./ h_mat;
    I_hat_data = I_hat_full(~is_pilot, :);
    I_hat = I_hat_data;
end
