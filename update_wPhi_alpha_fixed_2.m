function [w_l, Phi_l, alpha_l] = update_wPhi_alpha_fixed_2( ...
    theta_all, l, x_hat_now, sigma2, tau_fast, P, PRI, md, alpha_prev)

% UPDATE_WPHI_ALPHA_FIXED_2
% Posterior update cho w_l, Phi_l, alpha_l
% Delay–Doppler radar model (fast-time × slow-time)

    % ===== alpha mặc định =====
    if nargin < 9 || isempty(alpha_prev)
        alpha_prev = 1e-6;
    end

    inv_sigma2 = 1 / sigma2;

    % =====================================================
    % Generate signal component
    % =====================================================
    s_mat_l = signal_component(theta_all(:,l), tau_fast, P, PRI, md);

    % vectorize
    s_vec = reshape(s_mat_l, [], 1);
    x_vec = reshape(x_hat_now, [], 1);

    NP = length(s_vec);

    % =====================================================
    % Compute statistics
    % =====================================================
    sHs = inv_sigma2 * (s_vec' * s_vec) / NP;
    sHx = inv_sigma2 * (s_vec' * x_vec) / NP;

    % =====================================================
    % Posterior variance
    % =====================================================
    Phi_l = 1 / (sHs + alpha_prev);

    % =====================================================
    % Posterior mean
    % =====================================================
    w_l = Phi_l * sHx;

    % =====================================================
    % Update alpha_l (Eq.14 paper)
    % =====================================================
    num = sHs^2;
    den = abs(sHx)^2 - sHs;

    if den <= 0
        alpha_l = alpha_prev;
    else
        alpha_l = num / den;

        if alpha_l <= 0 || isnan(alpha_l)
            alpha_l = alpha_prev;
        end
    end

end