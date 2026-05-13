function val = objective_function(theta, x_hat_l, Sigma2, tau, md, w_l, Phi_l,P,PRI)

    % ===== Inverse noise variance =====
    inv_sigma2 = 1 / Sigma2;

    % ===== Generate signal component s(theta_l) =====
    s_mat = signal_component(theta, tau, P, PRI, md);

    % Vectorize
    s_vec = reshape(s_mat, [], 1);
    x_vec = reshape(x_hat_l, [], 1);

    % ===== Inner products =====
    sHx = s_vec' * x_vec;
    sHs = s_vec' * s_vec;

    % =====================================================
    % 1) log prior term
    % =====================================================
    % Trong paper thường giả sử prior phẳng cho theta
    log_prior = 0;

    % =====================================================
    % 2) log likelihood term
    % =====================================================
    log_lik = inv_sigma2 * ...
        ( 2 * real(conj(w_l) * sHx) ...
        - (abs(w_l)^2) * sHs );

    % =====================================================
    % 3) Variational penalty term
    % =====================================================
    penalty = inv_sigma2 * Phi_l * sHs;

    % =====================================================
    % 4) Final objective
    % =====================================================
    val = log_prior + log_lik - penalty;

end