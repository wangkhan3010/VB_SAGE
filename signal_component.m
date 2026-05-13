function s_theta = signal_component(theta_l, tau_fast, P, PRI, md)
    tau_l = theta_l(1);   % delay
    nu_l  = theta_l(2);   % Doppler

    % ================================
    % fast-time pulse (delay)
    % ================================
    ut = generate_normalized_pulse(md, tau_l, tau_fast, 3);  % 1 × N

    % ================================
    % slow-time Doppler phase
    % ================================
    p = 0:P-1;
    doppler = exp(1j * 2*pi * nu_l * PRI * p);  % 1 × P

    % ================================
    % outer product → N × P
    % ================================
    s_theta = ut(:) * doppler;

end