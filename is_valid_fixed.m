function valid = is_valid_fixed(s_vec_l, x_hat_l, Sigma2, W_mean, Phi_all,l,SNR_th)

    inv_sigma2 = 1 / Sigma2;

    s_vec = reshape(s_vec_l,[],1);
    x_vec = reshape(x_hat_l,[],1);

    NP = length(s_vec);

    % ===== compute statistics =====
    sHs = inv_sigma2 * (s_vec' * s_vec) / NP;
    sHx = inv_sigma2 * (s_vec' * x_vec) / NP;

    % ===== estimated SNR =====
    SNR_est = abs(sHx)^2 / max(sHs,1e-20);

    % ===== component power =====
    gamma_l = abs(W_mean(l))^2 + Phi_all(l);

    % ===== trimming rule (paper form) =====
    cond1 = SNR_est > (SNR_th / gamma_l);

    % ===== additional weak component check =====
    cond2 = gamma_l > 1e-8;

    valid = cond1 && cond2;

end